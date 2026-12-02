"""Load one recorded flight into pandas tables on a common time axis.

    from flightlog import load_run
    run = load_run("runs/2026-12-01/fixed_gain/deploy_20261201T103607.979340Z_success")
    run.steps      # one row per control step (50 Hz host loop)
    run.onboard    # one row per onboard sample (100 Hz firmware log), empty without onboard.jsonl
    run.events     # gate passes, exceptions, race end, e-stop, ...

Time column `t` is in seconds since the first control step, on the host monotonic clock.
Onboard samples carry the firmware clock (`t_onboard_ms`) and the host receive time; they are
mapped to the host clock with a linear clock model (offset + rate, see `fit_clock`) through the
fastest-arriving samples, so neither the radio latency jitter nor the ~0.8 ms/s rate difference
between the two clocks ends up in the plots.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GATE_INNER = 0.2  # half width of the gate opening [m] (lsy_drone_racing envs/assets/gate.xml)
GATE_OUTER = 0.35  # half width of the gate frame [m]
OBSTACLE_HEIGHT = 1.6  # pole length below the obstacle position [m] (envs/assets/obstacle.xml)
PWM_MAX = 65535


@dataclass
class Run:
    """One recorded flight."""

    path: Path
    meta: dict
    summary: dict
    index: dict  # the run's row in runs.csv (empty if the index is not built)
    steps: pd.DataFrame
    onboard: pd.DataFrame
    events: pd.DataFrame
    track: dict = field(default_factory=dict)  # gates, gate_sequence, obstacles, safety box
    clock: dict = field(default_factory=dict)  # onboard-to-host mapping diagnostics

    @property
    def name(self) -> str:
        return self.path.name


def quat_to_rpy_deg(q: np.ndarray) -> np.ndarray:
    """Roll, pitch, yaw [deg] (extrinsic xyz, as scipy 'xyz') from quaternions in xyzw order."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees(np.stack([roll, pitch, yaw], axis=1))


def read_jsonl(path: Path) -> list[dict]:
    """All records of a JSON-lines file; a truncated last line of an aborted run is skipped."""
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def index_row(path: Path) -> dict:
    """The run's row in runs.csv; computed like build_index.py if runs.csv is missing it or stale.

    Stale means labels.csv changed after runs.csv was built. runs.csv itself is never written here.
    """
    index, labels = ROOT / "runs.csv", ROOT / "labels.csv"
    fresh = index.exists() and (not labels.exists() or index.stat().st_mtime >= labels.stat().st_mtime)
    if fresh:
        rel = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else ""
        with index.open() as f:
            for row in csv.DictReader(f):
                if row["path"] == rel or row["run_id"] == path.name:
                    return row
    return live_index_row(path)


def live_index_row(path: Path) -> dict:
    """The runs.csv row of one run, computed from its files and labels.csv (as build_index.py)."""
    import sys

    tools = str(Path(__file__).resolve().parent)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import build_index as bi

    path = path.resolve()
    labels = {}
    if (ROOT / "labels.csv").exists():
        with (ROOT / "labels.csv").open() as f:
            labels = {row["run_id"]: row for row in csv.DictReader(f)}
    label = labels.get(path.name) or labels.get(bi.stamp_key(path.name), {})
    try:
        rel = path.relative_to(ROOT / "runs")
        row = {"date": rel.parts[0], "group": "/".join(rel.parts[1:-1]), "path": path.relative_to(ROOT).as_posix()}
    except ValueError:
        row = {"date": "", "group": "", "path": str(path)}
    row["run_id"] = path.name
    row |= {k: label.get(k, "") for k in ("policy", "model", "action_thrust_max", "notes")}
    row["notes"] = row["notes"] or bi.run_name(path)
    row |= bi.host_stats(path) | bi.battery(path)
    return {k: "" if v is None else str(v) for k, v in row.items()}


def _host_tables(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict, int | None]:
    """Control steps, events and the track layout from events.jsonl."""
    by_step: dict[int, dict] = {}
    other = []
    track: dict = {}
    for r in records:
        kind = r["kind"]
        step = r.get("step")
        if kind == "transition":
            o = r["next_obs"]
            if not track:
                track = {
                    "gates_pos": np.array(o["gates_pos"]),
                    "gates_quat": np.array(o["gates_quat"]),
                    "gate_sequence": o.get("gate_sequence", list(range(len(o["gates_pos"])))),
                    "gate_direction": o.get("gate_sequence_direction", [1] * len(o["gates_pos"])),
                    "obstacles_pos": np.array(o["obstacles_pos"]),
                }
            row = by_step.setdefault(step, {"step": step})
            row.update(
                t_ns=r["step_start_ns"],
                t_end_ns=r["step_end_ns"],
                n_gates_passed=o["n_gates_passed"],
                terminated=r["terminated"],
                truncated=r["truncated"],
                reward=r.get("reward"),
            )
            for key in ("pos", "vel", "ang_vel", "quat"):
                for i, v in enumerate(o[key]):
                    row[f"{key}_{'xyzw'[i]}"] = v
        elif kind == "observation":
            by_step.setdefault(step, {"step": step})["obs_ns"] = r["monotonic_ns"]
        elif kind == "action":
            row = by_step.setdefault(step, {"step": step})
            # The controller's output as the env takes it, not the normalized policy output:
            # attitude mode is [roll, pitch, yaw] in rad plus collective thrust in N.
            for i, v in enumerate(r["action"]):
                row[f"action_{i}"] = v
            row["inference_ms"] = (r["inference_end_ns"] - r["inference_start_ns"]) / 1e6
        elif kind == "attitude_command_sent":
            row = by_step.setdefault(_last_step(by_step), {})
            row.update(
                cmd_roll_deg=r["roll_deg"],
                cmd_pitch_deg=r["pitch_deg"],
                # Logged as yaw_rate_deg_s (cflib's argument name), but the firmware runs yaw in
                # angle mode (flightmode.stabModeYaw = 1), so this is an absolute yaw setpoint.
                cmd_yaw_deg=r["yaw_rate_deg_s"],
                cmd_collective_pwm=r["collective_pwm"],
            )
        elif kind == "loop":
            row = by_step.setdefault(step, {"step": step})
            row.update(loop_ms=r["elapsed_s"] * 1e3, deadline_ms=r["deadline_s"] * 1e3)
        elif kind == "policy":  # scripted controllers (jump test) log their phase
            row = by_step.setdefault(step, {"step": step})
            row.update({f"policy_{k}": v for k, v in r.items() if k not in ("kind", "step", "monotonic_ns", "target")})
        elif kind not in ("external_pose_sent", "reset"):
            other.append(r)
    steps = pd.DataFrame([by_step[k] for k in sorted(by_step)])
    t0 = None
    if "t_ns" in steps:
        steps = steps.dropna(subset=["t_ns"]).reset_index(drop=True)
        t0 = int(steps["t_ns"].iloc[0])
        steps["t"] = (steps["t_ns"] - t0) / 1e9
        steps["period_ms"] = steps["t_ns"].diff() / 1e6
        rpy = quat_to_rpy_deg(steps[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy())
        steps["roll_deg"], steps["pitch_deg"], steps["yaw_deg"] = rpy.T
        vel = steps[["vel_x", "vel_y", "vel_z"]].to_numpy()
        steps["speed"] = np.linalg.norm(vel, axis=1)
        for axis in "xyz":
            steps[f"ang_vel_{axis}_deg_s"] = np.degrees(steps[f"ang_vel_{axis}"])
    events = _events(steps, other, track, t0)
    return steps, events, track, t0


def _last_step(by_step: dict) -> int:
    return max(by_step) if by_step else 0


def _events(steps: pd.DataFrame, other: list[dict], track: dict, t0: int | None) -> pd.DataFrame:
    """Gate passes (from n_gates_passed increments) plus the logged discrete events."""
    rows = []
    if t0 is not None and "n_gates_passed" in steps:
        passed = steps["n_gates_passed"].to_numpy()
        seq, direction = track["gate_sequence"], track["gate_direction"]
        prev = 0
        for i, n in enumerate(passed):
            for k in range(prev, int(n)):
                gate = seq[k] if k < len(seq) else -1
                rev = direction[k] < 0 if k < len(direction) else False
                rows.append({
                    "t": steps["t"].iloc[i], "kind": "gate", "step": int(steps["step"].iloc[i]),
                    "label": f"#{k + 1}: gate {gate}{' rev' if rev else ''}",
                    "x": steps["pos_x"].iloc[i], "y": steps["pos_y"].iloc[i], "z": steps["pos_z"].iloc[i],
                })  # fmt: skip
            prev = max(prev, int(n))
    for r in other:
        if t0 is None or "monotonic_ns" not in r:
            continue
        detail = {k: v for k, v in r.items() if k not in ("kind", "monotonic_ns")}
        label = r["kind"]
        if r["kind"] in ("exception", "cleanup_exception"):
            label = f"{r['kind']}: {r.get('type')} {r.get('message') or ''}".strip()
        elif r["kind"] == "battery_rest":
            label = f"battery at rest {r.get('volt')} V"
        elif r["kind"] == "race_end":
            label = f"race_end (finished={r.get('finished_track')}, {r.get('flight_time_s', 0):.2f} s)"
        rows.append({"t": (r["monotonic_ns"] - t0) / 1e9, "kind": r["kind"], "label": label, "detail": json.dumps(detail)[:300]})
    if t0 is not None and len(steps) and steps["terminated"].iloc[-1]:
        last = steps.iloc[-1]
        rows.append({"t": last["t"], "kind": "terminated", "label": "terminated", "x": last["pos_x"], "y": last["pos_y"], "z": last["pos_z"]})
    return pd.DataFrame(rows, columns=["t", "kind", "label", "step", "x", "y", "z", "detail"]).sort_values("t", ignore_index=True)


CLOCK_WINDOW_MS = 2000  # window for the fastest-packet envelope of the clock fit
CLOCK_MIN_WINDOWS = 3  # fewer windows: constant offset only


def fit_clock(t_onboard_ms: np.ndarray, t_host_ns: np.ndarray) -> tuple[float, float, float, dict]:
    """Linear map from the firmware clock to the host clock: host_ns = onboard_ms * 1e6 + a + b * (onboard_ms - ref).

    Each sample arrives some radio/queue latency after it was taken, so host receive time minus
    onboard time is the clock offset plus a latency >= 0. The fastest packet (1st percentile) of every
    CLOCK_WINDOW_MS window traces the offset; a line through those points also takes out the clock
    rate difference (on 1 Dec ~0.8 ms per second of flight, linear to 0.1 ms). Windows whose
    fastest packet sits more than 2 ms above the line (a congested stretch) are dropped and the line
    refitted. Short logs, and logs whose firmware counter jumps back (reboot), get a constant offset.
    Returns (a [ns], b [ns per ms = ppm], ref [ms], stats).
    """
    t = np.asarray(t_onboard_ms, float)
    lag = np.asarray(t_host_ns, float) - t * 1e6
    ref = float(t.min())
    const = (float(np.percentile(lag, 1)), 0.0, ref)
    restart = bool((np.diff(t) < -1000).any())
    edges = np.arange(t.min(), t.max() + CLOCK_WINDOW_MS, CLOCK_WINDOW_MS)
    windows = [m for lo, hi in zip(edges[:-1], edges[1:]) if (m := (t >= lo) & (t < hi)).sum() >= 20]
    centres = np.array([np.median(t[m]) for m in windows])
    if restart or len(windows) < CLOCK_MIN_WINDOWS:
        a, b, ref = const
        model, resid = ("constant (counter restart)" if restart else "constant (short log)"), np.array([0.0])
    else:
        # Two passes: the drift within a window (1.6 ms per 2 s on 1 Dec) would pull its fastest
        # packet towards one end; the second pass takes the percentiles on the detrended lag.
        b = 0.0
        for _ in range(2):
            detrended = lag - b * (t - ref)
            lows = np.array([np.percentile(detrended[m], 1) for m in windows])
            keep = np.ones(len(windows), bool)
            for _ in range(3):  # drop congested windows (fastest packet > 2 ms above the line)
                b1, a = np.polyfit(centres[keep] - ref, lows[keep], 1)
                resid = lows - (a + b1 * (centres - ref))
                new = resid < 2e6
                if (new == keep).all() or new.sum() < CLOCK_MIN_WINDOWS:
                    break
                keep = new
            b += b1
        resid = resid[keep]
        model = "linear"
    latency_ms = (lag - (a + b * (t - ref))) / 1e6
    stats = {
        "model": model,
        "rate_ppm": float(b),
        "rate_drift_ms": float(b * (t.max() - t.min()) / 1e6),  # corrected by the linear model
        "fit_residual_ms": float(np.abs(resid).max() / 1e6),
        "windows": int(len(windows)),
        "radio_latency_ms_median": float(np.median(latency_ms)),
        "radio_latency_ms_p99": float(np.percentile(latency_ms, 99)),
    }
    return float(a), float(b), ref, stats


def _onboard_table(path: Path, t0: int | None) -> tuple[pd.DataFrame, dict]:
    """Firmware log blocks merged into one table on the firmware clock, mapped to host time."""
    if not path.exists():
        return pd.DataFrame(), {}
    samples = [r for r in read_jsonl(path) if "values" in r]
    if not samples:
        return pd.DataFrame(), {}
    raw = pd.DataFrame(
        [{"t_onboard_ms": r["t_onboard_ms"], "t_host_ns": r["t_host_ns"], **r["values"]} for r in samples]
    )
    # Blocks arrive as separate packets; collapse them onto their firmware time stamps.
    table = raw.groupby("t_onboard_ms", sort=True).agg("first").reset_index()
    a, b, ref, clock = fit_clock(raw["t_onboard_ms"].to_numpy(), raw["t_host_ns"].to_numpy())
    t_on = table["t_onboard_ms"].to_numpy(float)
    host_ns = pd.Series(t_on * 1e6 + a + b * (t_on - ref), index=table.index)
    base = t0 if t0 is not None else host_ns.iloc[0]
    table.insert(0, "t", (host_ns - base) / 1e9)
    table = table.drop(columns=["t_host_ns"])
    # stabilizer.pitch uses the legacy Crazyflie sign (nose up positive); flip it to match the
    # mocap / command convention. Checked on 1 Dec runs: corr(mocap, -stabilizer.pitch) = 0.998.
    if "stabilizer.roll" in table:
        table["stab_roll_deg"] = table["stabilizer.roll"]
    if "stabilizer.pitch" in table:
        table["stab_pitch_deg"] = -table["stabilizer.pitch"]
    if "stabilizer.yaw" in table:  # same sign as mocap yaw
        table["stab_yaw_deg"] = table["stabilizer.yaw"]
    if "pm.vbatMV" in table:
        table["vbat_v"] = table["pm.vbatMV"] / 1000
    acc = [c for c in ("acc.x", "acc.y", "acc.z") if c in table]
    if len(acc) == 3:
        table["acc_norm_g"] = np.linalg.norm(table[acc].to_numpy(dtype=float), axis=1)
    return table, clock


def load_run(path: str | Path) -> Run:
    """Load a run folder (a deploy_* directory) into a Run."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    meta = json.loads((path / "metadata.json").read_text())
    summary_path = path / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    steps, events, track, t0 = _host_tables(read_jsonl(path / "events.jsonl"))
    cfg_track = meta["config"]["env"]["track"]
    if not track:  # no control step recorded: take the nominal layout from the config
        track = {
            "gates_pos": np.array([g["pos"] for g in cfg_track["gates"]]),
            "gates_quat": None,
            "gates_rpy": np.array([g["rpy"] for g in cfg_track["gates"]]),
            "gate_sequence": [],
            "gate_direction": [],
            "obstacles_pos": np.array([o["pos"] for o in cfg_track.get("obstacles", [])]),
        }
    track["safety_low"] = cfg_track["safety_limits"]["pos_limit_low"]
    track["safety_high"] = cfg_track["safety_limits"]["pos_limit_high"]
    onboard, clock = _onboard_table(path / "onboard.jsonl", t0)
    return Run(path, meta, summary, index_row(path), steps, onboard, events, track, clock)


def gate_yaws(track: dict) -> np.ndarray:
    """Yaw of each gate [rad]."""
    if track.get("gates_quat") is not None:
        return np.radians(quat_to_rpy_deg(track["gates_quat"])[:, 2])
    return track["gates_rpy"][:, 2]


def find_runs(*targets: str | Path) -> list[Path]:
    """Run folders (deploy_*) in or below the given paths, sorted by time stamp."""
    runs = []
    for target in targets:
        target = Path(target)
        if not target.is_absolute() and not target.exists():
            target = ROOT / target
        if target.name.startswith("deploy_") and (target / "events.jsonl").exists():
            runs.append(target)
        else:
            runs += [p for p in target.rglob("deploy_*") if (p / "events.jsonl").exists()]
    return sorted(set(runs), key=lambda p: p.name)
