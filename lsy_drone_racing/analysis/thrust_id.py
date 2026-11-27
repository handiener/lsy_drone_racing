"""Identify how much thrust the real drone delivers, given the firmware's motor model.

The firmware chain from command to motor PWM is known exactly (see
[firmware][lsy_drone_racing.analysis.firmware]) and is validated here against the logged
motor PWM. Behind it, the firmware *assumes* motor ``i`` produces
``T_fw,i = T(u_i * V)`` (its cubic model at motor voltage = PWM ratio x battery voltage).
This module fits what the real drone delivers relative to that assumption:

    a_z = gain_pack * sum_i lag_tau[T_fw,i] / (m_sim g) + d * v_bz + e * v_h

in g, with ``a_z`` the onboard accelerometer (specific thrust along body z), ``v_bz`` the
velocity along body z (inflow) and ``v_h`` the speed perpendicular to it (translational lift).
The thrust is linear in the firmware model (a free exponent fitted 0.96 once flights are
grouped by battery pack, so it is fixed to 1). ``gain_pack`` is fitted per battery pack: it
mixes real mass (packs differ in weight) and propeller efficiency, which the logs cannot
separate; the policy only feels their ratio. Lag and the two aerodynamic terms are shared.

Battery packs are detected from the rest voltage (first onboard sample, motors idle): a new
pack starts when it rises by more than ``PACK_JUMP_V`` over the previous flight.

Below saturation ``T_fw,i = cmd_i / 65535 * 0.2 N`` (that is what the compensation is for), so
in command space ``a_z = gain_pack * 1.88 g * cmd / 65535`` for the sim's nominal mass.

Usage:
    SCIPY_ARRAY_API=1 python -m lsy_drone_racing.analysis.thrust_id \
        --runs_dir=../lsy_flight_logs/runs --out_dir=lsy_drone_racing/analysis/results/thrust_id
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.analysis import firmware as fw
from lsy_drone_racing.analysis.flight_log import MOTORS, Flight, load_flight

if TYPE_CHECKING:
    from numpy.typing import NDArray

G = 9.81
SIM_MASS = 0.0434  # kg, cf21B_500 in crazyflow first_principles params
SIM_THRUST_MAX = 0.8  # N total
SIM_AZ_MAX = SIM_THRUST_MAX / (SIM_MASS * G)
SIM_HOVER_CMD = 65535 * SIM_MASS * G / SIM_THRUST_MAX
PACK_JUMP_V = 0.08  # rest-voltage rise that marks a battery swap (resting recovers ~0.05 V)


@dataclass
class Samples:
    """Onboard samples of one flight; ``keep`` marks those used in the fit."""

    run_id: str
    t: NDArray  # s
    u: NDArray  # (M, 4) logged motor PWM / 65535 (after compensation and cap)
    volt: NDArray  # V, raw battery voltage
    cmd: NDArray  # (M, 4) controller output thrust, roll, pitch, yaw
    v_bz: NDArray  # m/s, velocity along body z
    v_h: NDArray  # m/s, speed perpendicular to body z
    az: NDArray  # g, measured specific thrust (acc.z)
    gyro: NDArray  # deg/s, norm of the body rates
    t_race_end: float  # s, end of the policy loop (host recording)
    keep: NDArray  # bool, in air, no contact; the lag filter runs over the full series
    pack: str = ""  # battery pack, set by assign_packs

    @property
    def thrust_fw(self) -> NDArray:
        """(M, 4) per-motor thrust the firmware's model assigns to the logged PWM, in N."""
        return fw.motor_thrust(self.u * self.volt[:, None])


def first_order_lag(x: NDArray, t: NDArray, tau: float) -> NDArray:
    """Discrete first-order lag along axis 0 (exact for piecewise-constant input)."""
    if tau <= 0:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    alpha = 1.0 - np.exp(-np.diff(t, prepend=t[0]) / tau)
    for k in range(1, len(x)):
        y[k] = y[k - 1] + alpha[k] * (x[k] - y[k - 1])
    return y


def extract(flight: Flight, min_height: float = 0.15) -> Samples | None:
    """Pick in-air, contact-free onboard samples of a flight."""
    if flight.onboard is None:
        return None
    ob, t = flight.onboard, flight.t_onboard
    z = np.interp(t, flight.t_host, flight.pos[:, 2], left=0.0, right=0.0)
    vel = np.stack([np.interp(t, flight.t_host, flight.vel[:, i]) for i in range(3)], 1)
    # Body z-axis from the onboard attitude; the logged pitch has the opposite sign
    # (checked against mocap: 2.4 deg median error with the flip, 49 deg without).
    rpy = np.deg2rad(
        np.stack([ob["stabilizer.roll"], -ob["stabilizer.pitch"], ob["stabilizer.yaw"]], 1)
    )
    z_body = R.from_euler("xyz", rpy).as_matrix()[:, :, 2]
    u = np.stack([ob[m] for m in MOTORS], 1) / fw.PWM_MAX
    lateral = np.hypot(ob["acc.x"], ob["acc.y"])
    in_air = (z > min_height) & (t > 0) & (t < flight.t_host[-1])
    keep = in_air & (lateral < 1.0) & (u.min(1) > 0.15)  # no contact spikes or idling motors
    if keep.sum() < 50:
        return None
    v_bz = np.einsum("ij,ij->i", vel, z_body)
    return Samples(
        run_id=flight.run_id,
        t=t,
        u=u,
        volt=ob["pm.vbatMV"] / 1000.0,
        cmd=np.stack([ob[f"ctrlMel.cmd_{k}"] for k in ("thrust", "roll", "pitch", "yaw")], 1),
        v_bz=v_bz,
        v_h=np.sqrt(np.maximum((vel**2).sum(1) - v_bz**2, 0.0)),
        az=ob["acc.z"],
        gyro=np.linalg.norm(np.stack([ob[f"gyro.{a}"] for a in "xyz"], 1), axis=1),
        t_race_end=float(flight.t_host[-1]),
        keep=keep,
    )


def firmware_check(s: Samples) -> tuple[NDArray, NDArray]:
    """Relative error of the replayed firmware chain vs logged PWM, and cap activity.

    Uses the firmware's own filtered supply voltage. Only samples with motors running and a
    collective command above 15000 are returned.
    """
    motors = s.u * fw.PWM_MAX
    on = motors.min(1) >= fw.IDLE_THRUST - 1
    v_filtered = fw.filter_supply(s.volt, s.t, on)
    thrust, roll, pitch, yaw = s.cmd.T
    predicted = fw.motor_pwm(thrust, roll, pitch, yaw, v_filtered)
    uncapped = fw.compensate(fw.legacy_mix(thrust, roll, pitch, yaw), v_filtered[:, None])
    sel = on & (thrust > 15000)
    return (predicted[sel] - motors[sel]) / motors[sel], (uncapped.max(1) > fw.PWM_MAX)[sel]


def assign_packs(samples: list[Samples], jump: float = PACK_JUMP_V) -> list[str]:
    """Label each flight with its battery pack (in time order); returns the pack names."""
    names: list[str] = []
    previous = None
    for s in sorted(samples, key=lambda x: x.run_id):
        rest = float(s.volt[0])
        if previous is None or rest - previous > jump:
            names.append(f"pack{len(names) + 1}")
        s.pack = names[-1]
        previous = rest
    return names


def predict(gain: float, d: float, e: float, s: Samples, tau: float) -> NDArray:
    """Model specific thrust (g) for all samples of one flight."""
    lagged = first_order_lag(s.thrust_fw, s.t, tau).sum(1)
    return gain * lagged / (SIM_MASS * G) + d * s.v_bz + e * s.v_h


def fit(samples: list[Samples], tau: float) -> tuple[dict[str, float], float, float, float]:
    """Least squares for one gain per pack plus shared (d, e) at a fixed lag.

    Returns the gains by pack, d, e and the RMS error (g).
    """
    packs = sorted({s.pack for s in samples})
    index = {name: i for i, name in enumerate(packs)}

    def residuals(q: NDArray) -> NDArray:
        d, e = q[-2:]
        return np.concatenate(
            [(predict(q[index[s.pack]], d, e, s, tau) - s.az)[s.keep] for s in samples]
        )

    x0 = [0.9] * len(packs) + [-0.05, 0.03]
    bounds = ([0.3] * len(packs) + [-1, -1], [2.0] * len(packs) + [1, 1])
    res = least_squares(residuals, x0=x0, bounds=bounds)
    gains = {name: float(res.x[index[name]]) for name in packs}
    return gains, float(res.x[-2]), float(res.x[-1]), float(np.sqrt(np.mean(res.fun**2)))


def hover_cmd(gain: float) -> float:
    """Collective command for a_z = 1 g at rest, below saturation."""
    return float(fw.PWM_MAX * SIM_MASS * G / (4 * fw.THRUST_MAX * gain))


def measured_hover_cmd(s: Samples) -> tuple[float, int]:
    """Median collective command while hovering after the race, and the sample count.

    During the race a_z ~ 1 g only occurs at speed, so the hover before landing is used:
    motors running, a_z within 0.03 g of 1 and body rates below 30 deg/s.
    """
    hover = (
        (s.t > s.t_race_end + 0.5)
        & (s.u.min(1) > 0.15)
        & (np.abs(s.az - 1.0) < 0.03)
        & (s.gyro < 30)
    )
    return (float(np.median(s.cmd[hover, 0])) if hover.sum() else np.nan), int(hover.sum())


def battery_sag(s: Samples) -> tuple[float, float]:
    """Per-flight rest voltage and sag at full load, from V = V_rest - sag * load."""
    load = first_order_lag((s.u**1.5).mean(1), s.t, 0.05)[s.keep]
    a = np.stack([np.ones_like(load), load], 1)
    (v_rest, slope), *_ = np.linalg.lstsq(a, s.volt[s.keep], rcond=None)
    return float(v_rest), float(-slope)


def main(
    runs_dir: str = "../lsy_flight_logs/runs",
    out_dir: str = "lsy_drone_racing/analysis/results/thrust_id",
    taus_ms: tuple[int, ...] = (20, 40, 60, 80),
) -> None:
    """Validate the firmware chain, fit the real-vs-model thrust and write the report data."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for run in sorted(Path(runs_dir).glob("*/deploy_*")):
        try:
            s = extract(load_flight(run))
        except (ValueError, KeyError):
            continue
        if s is not None:
            samples.append(s)
    print(f"{len(samples)} flights with usable onboard data")

    # 1) Firmware chain replay.
    checks = [firmware_check(s) for s in samples]
    err = np.abs(np.concatenate([c[0].ravel() for c in checks]))
    capped = np.concatenate([c[1] for c in checks])
    firmware = {
        "abs_rel_error_p50": float(np.median(err)),
        "abs_rel_error_p90": float(np.percentile(err, 90)),
        "abs_rel_error_p99": float(np.percentile(err, 99)),
        "cap_active_fraction": float(capped.mean()),
    }

    # 2) Real thrust relative to the firmware model: one gain per battery pack.
    pack_names = assign_packs(samples)
    scans = {tau: fit(samples, tau / 1000) for tau in taus_ms}
    tau_ms = min(scans, key=lambda k: scans[k][3])
    tau = tau_ms / 1000
    gains, d, e, rms = scans[tau_ms]
    # Hold-out: fit on even flights, evaluate odd ones (every pack appears in both halves).
    train, test = samples[::2], samples[1::2]
    g_train, d_train, e_train, _ = fit(train, tau)
    test_rms = float(np.sqrt(np.mean(np.concatenate(
        [((predict(g_train[s.pack], d_train, e_train, s, tau) - s.az)[s.keep]) ** 2
         for s in test if s.pack in g_train]
    ))))  # fmt: skip

    packs = {}
    for name in pack_names:
        sub = sorted((s for s in samples if s.pack == name), key=lambda x: x.run_id)
        hovers = [measured_hover_cmd(s) for s in sub]
        cmds = np.array([h for h, n in hovers if n >= 20])
        measured = float(np.median(cmds)) if len(cmds) else None
        packs[name] = {
            "first_run": sub[0].run_id,
            "last_run": sub[-1].run_id,
            "n_flights": len(sub),
            "rest_V": [float(sub[0].volt[0]), float(sub[-1].volt[0])],
            "gain": gains[name],
            "hover_cmd_model": hover_cmd(gains[name]),
            "hover_cmd_measured": measured,
            "n_hover_flights": int(len(cmds)),
            "hover_cmd_error": None if measured is None else hover_cmd(gains[name]) / measured - 1,
            "az_full_cmd_unsaturated_g": gains[name] * SIM_AZ_MAX,
        }

    sags = np.array([battery_sag(s) for s in samples])
    result = {
        "model": (
            "a_z[g] = gain_pack * sum_i lag_tau[T_fw,i]/(m_sim g) + d*v_bz + e*v_h, "
            "T_fw,i = firmware cubic at u_i*V"
        ),
        "pack_jump_V": PACK_JUMP_V,
        "firmware_chain": firmware,
        "tau_s": tau,
        "lag_scan_rms_g": {str(k): v[3] for k, v in scans.items()},
        "d_per_mps": d,
        "e_per_mps": e,
        "rms_g": rms,
        "holdout_rms_g": test_rms,
        "gain_range": [min(gains.values()), max(gains.values())],
        "packs": packs,
        "battery": {
            "sag_full_load_V": {"median": float(np.median(sags[:, 1])),
                                "p10": float(np.percentile(sags[:, 1], 10)),
                                "p90": float(np.percentile(sags[:, 1], 90))},
            "rest_V_range": [float(sags[:, 0].min()), float(sags[:, 0].max())],
            "motor_limit_N_at_supply_V": {f"{v:.1f}": float(min(fw.motor_thrust(v), 0.2))
                                          for v in (3.4, 3.2, 3.1, 3.0, 2.9, 2.8)},
        },
        "sim": {"mass": SIM_MASS, "az_max_g": SIM_AZ_MAX, "hover_cmd": SIM_HOVER_CMD},
    }  # fmt: skip
    (out / "thrust_curve.json").write_text(json.dumps(result, indent=2))
    _plots(samples, gains, d, e, tau, checks, out)
    print(json.dumps(result, indent=2))


def _plots(
    samples: list[Samples],
    gains: dict[str, float],
    d: float,
    e: float,
    tau: float,
    checks: list,
    out: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # 1) Firmware chain replay: error distribution.
    ax = axes[0]
    err = np.concatenate([c[0].ravel() for c in checks]) * 100
    ax.hist(np.clip(err, -15, 15), bins=120, color="0.3")
    ax.set(xlabel="replayed - logged motor PWM [%]", ylabel="samples", yscale="log",
           title="Firmware chain vs logs")  # fmt: skip
    # 2) Measured a_z vs what the sim would give for the same motor PWM (firmware model).
    ax = axes[1]
    sim_az = np.concatenate([s.thrust_fw.sum(1)[s.keep] / (SIM_MASS * G) for s in samples])
    meas = np.concatenate([s.az[s.keep] for s in samples])
    volt = np.concatenate([s.volt[s.keep] for s in samples])
    sc = ax.scatter(sim_az, meas, c=volt, s=2, cmap="viridis", alpha=0.4)
    fig.colorbar(sc, ax=ax, label="battery [V]")
    x = np.linspace(0.3, 2.0, 50)
    ax.plot(x, x, "r-", label="sim (gain 1)")
    for name, gain in gains.items():
        ax.plot(x, gain * x, lw=1, label=f"{name}: gain {gain:.2f}")
    ax.set(xlabel="sim specific thrust for logged PWM [g]", ylabel="measured a_z [g]",
           title="Real vs firmware/sim thrust")  # fmt: skip
    ax.legend(fontsize=8)
    # 3) Typical flight (median fit error).
    errors = [
        np.sqrt(np.mean((predict(gains[s.pack], d, e, s, tau) - s.az)[s.keep] ** 2))
        for s in samples
    ]
    s = samples[int(np.argsort(errors)[len(errors) // 2])]
    ax = axes[2]
    ax.plot(s.t, s.az, lw=0.8, label="measured acc.z")
    ax.plot(s.t, np.where(s.keep, predict(gains[s.pack], d, e, s, tau), np.nan), lw=0.8,
            label="model")  # fmt: skip
    ax.set(xlabel="t [s]", ylabel="a_z [g]", title=s.run_id[7:30])
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "thrust_curve.png", dpi=130)


if __name__ == "__main__":
    fire.Fire(main)
