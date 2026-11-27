"""Load one deploy.py recording into time-aligned arrays.

A run folder (see the ``flight-logs`` branch) holds ``events.jsonl`` (host recording, 50 Hz
observations from mocap) and optionally ``onboard.jsonl`` (firmware telemetry, log blocks
arriving at different times). This module puts both on one time axis, in host seconds since
the first policy observation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.utils.onboard_log import load_onboard_log

if TYPE_CHECKING:
    from numpy.typing import NDArray

MOTORS = ("motor.m1", "motor.m2", "motor.m3", "motor.m4")


@dataclass
class Flight:
    """Host (mocap) and onboard signals of one run.

    Host arrays are sampled at the policy rate; onboard arrays share the time axis of the
    ``acc.z`` samples (block 0), with variables of other blocks linearly interpolated onto it.
    """

    run_id: str
    t_host: NDArray  # (N,) s, observation times
    pos: NDArray  # (N, 3) m
    quat: NDArray  # (N, 4) xyzw
    vel: NDArray  # (N, 3) m/s, from the estimator
    collective_pwm: NDArray  # (N,) PWM commanded for the step after this observation
    t_onboard: NDArray | None = None  # (M,) s, onboard samples mapped to host time
    onboard: dict[str, NDArray] | None = None  # name -> (M,)
    firmware: dict | None = None


def _onboard_to_host_offset(t_onboard_ms: NDArray, t_host_ns: NDArray) -> float:
    """Host-minus-onboard clock offset in ns, from the fastest-arriving packets.

    Radio latency only delays packets, so the smallest difference is the best estimate of the
    true offset. A low percentile is used to be robust against a single bad timestamp.
    """
    return float(np.percentile(t_host_ns - t_onboard_ms * 1e6, 1))


def load_flight(run_dir: str | Path) -> Flight:
    """Load one run folder (``events.jsonl`` and, if present, ``onboard.jsonl``)."""
    run_dir = Path(run_dir)
    observations, commands = [], []
    for line in (run_dir / "events.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:  # truncated last line of an aborted recording
            continue
        if event["kind"] == "observation":
            observations.append(event)
        elif event["kind"] == "attitude_command_sent":
            commands.append(event)
    if not observations:
        raise ValueError(f"{run_dir.name}: no observations recorded")
    t0 = observations[0]["monotonic_ns"]
    t_cmd = np.array([c["monotonic_ns"] for c in commands], dtype=float)
    t_obs = np.array([o["monotonic_ns"] for o in observations], dtype=float)
    pwm = np.array([c["collective_pwm"] for c in commands], dtype=float)
    # Command sent right after each observation (same step); NaN if none was sent.
    idx = np.searchsorted(t_cmd, t_obs)
    has_cmd = idx < len(t_cmd)
    collective = np.full(len(t_obs), np.nan)
    collective[has_cmd] = pwm[idx[has_cmd]]
    flight = Flight(
        run_id=run_dir.name,
        t_host=(t_obs - t0) / 1e9,
        pos=np.array([o["obs"]["pos"] for o in observations]),
        quat=np.array([o["obs"]["quat"] for o in observations]),
        vel=np.array([o["obs"]["vel"] for o in observations]),
        collective_pwm=collective,
    )
    onboard_path = run_dir / "onboard.jsonl"
    if onboard_path.exists():
        meta, data = load_onboard_log(onboard_path)
        ref = data["acc.z"]
        offset = _onboard_to_host_offset(ref["t_onboard_ms"], ref["t_host_ns"])
        t_ref = ref["t_onboard_ms"].astype(float)
        flight.t_onboard = (t_ref * 1e6 + offset - t0) / 1e9
        flight.onboard = {}
        for name, column in data.items():
            t = column["t_onboard_ms"].astype(float)
            order = np.argsort(t, kind="stable")
            flight.onboard[name] = np.interp(t_ref, t[order], column["value"][order])
        flight.firmware = meta.get("firmware")
    return flight
