"""Measure the upward acceleration of jump_controller.py flights.

Usage:

    python scripts/analyze_jump.py runs/deploy_<stamp>        # a recorded real flight
    python scripts/analyze_jump.py --sim=True                 # simulate a jump, then analyse it

A real flight must be recorded with ``scripts/deploy.py --record=True`` (``--onboard_log=True``
adds the IMU, motor and battery estimates). See docs/jump_test.md.

For each jump the script reports:

- ``acc``: the main result, ``acc_imu`` if there is an onboard log, else ``acc_mocap``,
- ``acc_imu``: median of (acc.z - 1) g from the onboard accelerometer (level attitude) over the
  last ``plateau_s`` of the burn, after the motors have spun up (about 0.15 s),
- ``acc_mocap``: quadratic fit of the motion-capture height over the burn without the first
  ``skip_s``. The poses reach the host at only about 30 Hz, so this fit rests on 4-6 points and
  is a rough check only,
- ``acc_estimator``: linear fit of the estimator's vertical velocity over the same window,
- ``vpeak_imu`` / ``vpeak_mocap``: peak climb speed from the integrated accelerometer and from
  the mocap height; their agreement checks the accelerometer's scale independent of timing,
- motor PWM (after the firmware's battery compensation) and battery voltage in the burn and in
  the hover before it,
- ``acc_from_hover``: the acceleration that the firmware's linear thrust command predicts from the
  commanded hover PWM, g (65535 / hover command - 1). If the measurement falls short of it, full
  command does not deliver the firmware's promised thrust.

Results go to ``jump_analysis.json`` and ``jump_analysis.png`` in the run directory.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import fire
import numpy as np

logger = logging.getLogger("lsy_drone_racing.analyze_jump")
G = 9.81
PWM_MAX = 65535


def load_events(run_dir: Path) -> list[dict]:
    """Read complete lines of events.jsonl (a crashed run may end in a partial line)."""
    events = []
    with (run_dir / "events.jsonl").open() as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return events


def _phases(events: list[dict]) -> dict[int, tuple[str, int]]:
    """Control step -> (phase, jump index) from the controller's diagnostics."""
    return {e["step"]: (e["phase"], e["jump"]) for e in events if e["kind"] == "policy"}


def _step_times(events: list[dict]) -> dict[int, float]:
    """Control step -> time (s, host monotonic) the action was computed."""
    return {e["step"]: e["monotonic_ns"] * 1e-9 for e in events if e["kind"] == "action"}


def _height_series(events: list[dict]) -> tuple[np.ndarray, np.ndarray, str]:
    """Mocap height: all poses sent to the drone if recorded, else those of the policy steps."""
    sent = [
        (e["monotonic_ns"] * 1e-9, e["pos"][2]) for e in events if e["kind"] == "external_pose_sent"
    ]
    source = "external_pose_sent"
    if len(sent) < 10:
        sent = [
            (e["monotonic_ns"] * 1e-9, e["mocap"]["pos"][2])
            for e in events
            if e["kind"] == "observation" and e.get("mocap")
        ]
        source = "observation.mocap"
    t, z = np.array(sent).T if sent else (np.zeros(0), np.zeros(0))
    return t, z, source


def _windows(phases: dict[int, tuple[str, int]], times: dict[int, float]) -> list[dict]:
    """Per jump: burn start/end time and the hover window before it."""
    jumps: dict[int, dict] = {}
    for step in sorted(phases):
        phase, jump = phases[step]
        if step not in times:
            continue
        w = jumps.setdefault(jump, {"jump": jump})
        t = times[step]
        if phase == "hover":
            w.setdefault("hover", [t, t])[1] = t
        elif phase == "burn":
            w.setdefault("t_on", t)
            w["t_last_burn"] = t
        elif phase == "brake" and "t_on" in w:
            w.setdefault("t_off", t)
    result = []
    for w in jumps.values():
        if "t_on" in w and "t_off" in w:
            if "hover" in w:  # Second half of the hover, after the PID has settled.
                h0, h1 = w["hover"]
                w["hover"] = [h0 + 0.5 * (h1 - h0), h1]
            result.append(w)
    return result


def _fit_acc(t: np.ndarray, x: np.ndarray, t0: float, t1: float, order: int) -> dict:
    """Polynomial fit on [t0, t1]; returns the acceleration and fit quality."""
    m = (t >= t0) & (t <= t1)
    if m.sum() < order + 2:
        return {"acc": None, "n": int(m.sum())}
    tc = t[m] - t0
    coef = np.polyfit(tc, x[m], order)
    residual = x[m] - np.polyval(coef, tc)
    acc = 2 * coef[0] if order == 2 else coef[0]
    return {
        "acc": float(acc),
        "n": int(m.sum()),
        "rms_residual": float(np.sqrt(np.mean(residual**2))),
    }


def _onboard(run_dir: Path) -> dict[str, dict[str, np.ndarray]] | None:
    path = run_dir / "onboard.jsonl"
    if not path.exists():
        return None
    from lsy_drone_racing.utils.onboard_log import load_onboard_log

    _, columns = load_onboard_log(path)
    return {
        name: {"t": np.asarray(c["t_host_ns"]) * 1e-9, "v": np.asarray(c["value"], float)}
        for name, c in columns.items()
    }


def _median(onboard: dict, name: str, t0: float, t1: float) -> float | None:
    if onboard is None or name not in onboard:
        return None
    c = onboard[name]
    m = (c["t"] >= t0) & (c["t"] <= t1)
    return float(np.median(c["v"][m])) if m.any() else None


def _motors(onboard: dict, t0: float, t1: float) -> float | None:
    values = [_median(onboard, f"motor.m{i}", t0, t1) for i in range(1, 5)]
    return None if any(v is None for v in values) else float(np.mean(values))


def _commands(events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Host time and collective PWM of every attitude command sent (before compensation)."""
    rows = [
        (e["monotonic_ns"] * 1e-9, e["collective_pwm"])
        for e in events
        if e["kind"] == "attitude_command_sent"
    ]
    return np.array(rows).T if rows else (np.zeros(0), np.zeros(0))


def _vpeak_imu(onboard: dict | None, t_on: float, t_off: float) -> float | None:
    """Peak climb speed from integrating (acc.z - 1) g from just before the burn on."""
    if onboard is None or "acc.z" not in onboard:
        return None
    c = onboard["acc.z"]
    m = (c["t"] >= t_on - 0.05) & (c["t"] <= t_off + 0.3)
    if m.sum() < 3:
        return None
    t, a = c["t"][m], (c["v"][m] - 1.0) * G
    v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))])
    return float(v.max())


def _vpeak_mocap(t: np.ndarray, z: np.ndarray, t_on: float, t_off: float) -> float | None:
    m = (t >= t_on - 0.1) & (t <= t_off + 0.4)
    if m.sum() < 3:
        return None
    return float(np.gradient(z[m], t[m]).max())


def analyze(
    run_dir: str, skip_s: float = 0.12, plateau_s: float = 0.1, plot: bool = True
) -> list[dict]:
    """Analyse one recorded jump flight; returns one result dict per jump."""
    run = Path(run_dir)
    events = load_events(run)
    phases, times = _phases(events), _step_times(events)
    if not phases:
        raise ValueError(
            f"{run} has no 'policy' events: was it recorded with jump_controller.py and --record?"
        )
    t_z, z, z_source = _height_series(events)
    t_cmd, pwm_cmd = _commands(events)
    obs = [
        (e["monotonic_ns"] * 1e-9, e["obs"]["vel"][2]) for e in events if e["kind"] == "observation"
    ]
    t_v, vz = np.array(obs).T
    onboard = _onboard(run)
    reset = next((e for e in events if e["kind"] == "reset"), {})
    battery_rest = reset.get("battery_rest_v")
    mass = None
    if reset.get("drone_parameters"):
        mass = float(np.asarray(reset["drone_parameters"]["mass"]).ravel()[0])
    meta = {}
    if (run / "sim_truth.json").exists():
        meta = json.loads((run / "sim_truth.json").read_text())

    results = []
    for w in _windows(phases, times):
        t0, t1 = w["t_on"] + skip_s, w["t_off"]
        p0 = max(w["t_off"] - plateau_s, w["t_on"])
        r = {
            "jump": w["jump"],
            "burn_s": w["t_off"] - w["t_on"],
            "fit_window_s": t1 - t0,
            "battery_rest_v": battery_rest,
            "height_source": z_source,
            "pose_rate_hz": float(1 / np.median(np.diff(t_z))) if len(t_z) > 1 else None,
        }
        mocap = _fit_acc(t_z, z, t0, t1, order=2)
        est = _fit_acc(t_v, vz, t0, t1, order=1)
        r["acc_mocap"], r["acc_mocap_n"] = mocap["acc"], mocap["n"]
        r["acc_mocap_rms_m"] = mocap.get("rms_residual")
        r["acc_estimator"] = est["acc"]
        acc_z = _median(onboard, "acc.z", p0, w["t_off"])
        r["acc_imu"] = None if acc_z is None else (acc_z - 1.0) * G
        r["acc"] = r["acc_imu"] if r["acc_imu"] is not None else r["acc_mocap"]
        r["acc_source"] = "imu" if r["acc_imu"] is not None else "mocap"
        r["vpeak_imu"] = _vpeak_imu(onboard, w["t_on"], w["t_off"])
        r["vpeak_mocap"] = _vpeak_mocap(t_z, z, w["t_on"], w["t_off"])
        r["burn_pwm"] = _motors(onboard, p0, w["t_off"])
        vbat = _median(onboard, "pm.vbatMV", p0, w["t_off"])
        r["burn_vbat_v"] = None if vbat is None else vbat / 1000
        if "hover" in w:
            h0, h1 = w["hover"]
            r["hover_pwm"] = _motors(onboard, h0, h1)
            m = (t_cmd >= h0) & (t_cmd <= h1)
            r["hover_cmd_pwm"] = float(np.median(pwm_cmd[m])) if m.any() else None
            vbat = _median(onboard, "pm.vbatMV", h0, h1)
            r["hover_vbat_v"] = None if vbat is None else vbat / 1000
            r["hover_acc_imu"] = None
            if (acc := _median(onboard, "acc.z", h0, h1)) is not None:
                r["hover_acc_imu"] = (acc - 1.0) * G  # accelerometer bias check, ~0 expected
        if r.get("hover_cmd_pwm"):
            r["acc_from_hover"] = G * (PWM_MAX / r["hover_cmd_pwm"] - 1.0)
        r["thrust_to_weight"] = None if r["acc"] is None else (r["acc"] + G) / G
        if r["thrust_to_weight"] and r.get("acc_from_hover") is not None:
            # Measured thrust-to-weight over the firmware-linear prediction 65535 / hover command.
            r["full_vs_hover_prediction"] = r["thrust_to_weight"] * r["hover_cmd_pwm"] / PWM_MAX
        if mass:
            r["acc_nominal_model"] = 0.8 / mass - G  # cf21B_500: 4 x 0.2 N
        if meta:
            r["sim_truth"] = meta
        results.append(r)
        _print(r)

    (run / "jump_analysis.json").write_text(json.dumps(results, indent=2) + "\n")
    if plot:
        _plot(run, t_z, z, t_v, vz, onboard, results, _windows(phases, times))
    return results


def _print(r: dict) -> None:
    def f(key: str, unit: str = "", fmt: str = ".2f") -> str:
        v = r.get(key)
        return "n/a" if v is None else f"{v:{fmt}}{unit}"

    print(
        f"jump {r['jump']}: burn {r['burn_s']:.2f} s\n"
        f"  ACC {f('acc', ' m/s^2')} ({r['acc_source']})  T/W {f('thrust_to_weight')}  "
        f"= {f('full_vs_hover_prediction')} x hover prediction {f('acc_from_hover', ' m/s^2')}\n"
        f"  checks: IMU {f('acc_imu', ' m/s^2')}  mocap {f('acc_mocap', ' m/s^2')} "
        f"({r['acc_mocap_n']} poses at {f('pose_rate_hz', ' Hz', '.0f')})  "
        f"estimator {f('acc_estimator', ' m/s^2')}  "
        f"peak speed IMU {f('vpeak_imu', ' m/s')} / mocap {f('vpeak_mocap', ' m/s')}\n"
        f"  hover command PWM {f('hover_cmd_pwm', '', '.0f')}, motor PWM hover "
        f"{f('hover_pwm', '', '.0f')} burn {f('burn_pwm', '', '.0f')}  battery rest "
        f"{f('battery_rest_v', ' V')} hover {f('hover_vbat_v', ' V')} burn {f('burn_vbat_v', ' V')}"
        f"  nominal model {f('acc_nominal_model', ' m/s^2')}"
    )
    if r["acc_source"] == "mocap" and r["acc_mocap_n"] < 8:
        print(f"  warning: only {r['acc_mocap_n']} poses in the fit; use --onboard_log=True")


def _plot(
    run: Path,
    t_z: np.ndarray,
    z: np.ndarray,
    t_v: np.ndarray,
    vz: np.ndarray,
    onboard: dict | None,
    results: list[dict],
    windows: list[dict],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not windows:
        return
    t_ref = windows[0]["t_on"]
    n = 4 if onboard else 2
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * n), sharex=True)
    axes[0].plot(t_z - t_ref, z, ".", ms=2)
    axes[0].set_ylabel("z mocap [m]")
    axes[1].plot(t_v - t_ref, vz)
    axes[1].set_ylabel("vz estimator [m/s]")
    if onboard:
        if "acc.z" in onboard:
            axes[2].plot(onboard["acc.z"]["t"] - t_ref, (onboard["acc.z"]["v"] - 1) * G)
        axes[2].set_ylabel("(acc.z-1) g [m/s^2]")
        for i in range(1, 5):
            if (name := f"motor.m{i}") in onboard:
                axes[3].plot(onboard[name]["t"] - t_ref, onboard[name]["v"], label=name)
        axes[3].set_ylabel("motor PWM")
        axes[3].legend(fontsize=7)
    for w in windows:
        for ax in axes:
            ax.axvspan(w["t_on"] - t_ref, w["t_off"] - t_ref, color="tab:red", alpha=0.15)
    start = min(w.get("hover", [w["t_on"]])[0] for w in windows) - t_ref
    end = max(w["t_off"] for w in windows) - t_ref + 1.5
    axes[-1].set_xlim(start, end)
    axes[-1].set_xlabel("time from first burn [s]")
    title = ", ".join(f"jump {r['jump']}: {r['acc']:.1f} m/s^2" for r in results if r["acc"])
    fig.suptitle(f"{run.name}  {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "jump_analysis.png", dpi=120)
    plt.close(fig)


def simulate(
    config: str = "jump_test.toml",
    output_dir: str = "runs/jump_sim",
    seed: int = 0,
    clean: bool = False,
) -> Path:
    """Fly jump_controller.py in the simulator and write a recording that ``analyze`` can read.

    Only the policy-rate (50 Hz) state is recorded; there is no onboard log. ``clean`` removes the
    config's disturbances (a random force of up to 0.1 N) and randomizations (mass +-5 g), so the
    result can be checked against the nominal 0.8 N / 43.4 g.
    """
    import gymnasium
    from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

    from lsy_drone_racing.utils import load_config, load_controller

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / config)
    cfg.sim.render = False
    env = JaxToNumpy(
        gymnasium.make(
            cfg.env.id,
            freq=cfg.env.freq,
            sim_config=cfg.sim,
            sensor_range=cfg.env.sensor_range,
            control_mode=cfg.env.control_mode,
            track=cfg.env.track,
            disturbances=None if clean else cfg.env.get("disturbances"),
            randomizations=None if clean else cfg.env.get("randomizations"),
            seed=seed,
        )
    )
    obs, info = env.reset()
    controller = load_controller(root / "lsy_drone_racing/control" / cfg.controller.file)(
        obs, info, cfg
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dt_ns = int(1e9 / cfg.env.freq)
    mass = float(np.asarray(env.unwrapped.sim.data.params.mass).ravel()[0])
    lines = [{"kind": "reset", "monotonic_ns": 0, "battery_rest_v": None}]
    step = 0
    while True:
        t_ns = step * dt_ns
        lines.append(
            {
                "kind": "observation",
                "monotonic_ns": t_ns,
                "step": step,
                "obs": {"pos": obs["pos"].tolist(), "vel": obs["vel"].tolist()},
                "mocap": {"pos": obs["pos"].tolist()},
            }
        )
        action = controller.compute_control(obs, info)
        lines.append(
            {"kind": "action", "monotonic_ns": t_ns, "step": step, "action": action.tolist()}
        )
        lines.append(
            {
                "kind": "policy",
                "monotonic_ns": t_ns,
                "step": step,
                **controller.deployment_diagnostics(),
            }
        )
        obs, _, terminated, truncated, info = env.step(action)
        finished = controller.step_callback(action, obs, 0.0, terminated, truncated, info)
        step += 1
        if terminated or truncated or finished:
            break
    env.close()
    with (out / "events.jsonl").open("w") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)
    truth = {"nominal_mass_kg": mass, "clean": clean, "controller": controller.results}
    if clean:
        truth["acc_full_thrust"] = 0.8 / mass - G
    (out / "sim_truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(
        f"Simulated {step} steps into {out}"
        + (
            f"; ideal full-thrust acceleration 0.8 N / {mass * 1000:.1f} g - g = "
            f"{truth['acc_full_thrust']:.2f} m/s^2"
            if clean
            else " (with disturbances, no ground truth)"
        )
    )
    return out


def main(
    run_dir: str | None = None,
    sim: bool = False,
    clean: bool = False,
    skip_s: float = 0.12,
    plateau_s: float = 0.1,
    plot: bool = True,
    config: str = "jump_test.toml",
    seed: int = 0,
):
    """Analyse a recorded run directory, or simulate one first with ``--sim=True``."""
    if sim:
        run_dir = str(simulate(config, run_dir or "runs/jump_sim", seed, clean))
    if run_dir is None:
        raise ValueError("Pass a run directory or --sim=True")
    analyze(run_dir, skip_s=skip_s, plateau_s=plateau_s, plot=plot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    fire.Fire(main)
