"""The jump analysis recovers a known acceleration from a synthetic recording."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import analyze_jump


def _write_run(
    tmp_path: Path, acc: float, burn_s: float = 0.3, freq: int = 50, pose_hz: int = 200
) -> Path:
    """Hover at 0.5 m, then accelerate upwards at ``acc`` from the first burn step on."""
    t_on = 3.0
    lines = [{"kind": "reset", "monotonic_ns": 0, "battery_rest_v": 4.1}]

    def height(t: float) -> float:
        return 0.5 + 0.5 * acc * max(t - t_on, 0.0) ** 2

    n_steps = int((t_on + burn_s + 0.5) * freq)
    n_burn = round(burn_s * freq)
    for step in range(n_steps):
        t = step / freq
        if t < t_on - 1e-9:
            phase = "hover"
        elif step < round(t_on * freq) + n_burn:
            phase = "burn"
        else:
            phase = "brake"
        ns = int(t * 1e9)
        vz = acc * max(t - t_on, 0.0)
        lines.append(
            {
                "kind": "observation",
                "monotonic_ns": ns,
                "step": step,
                "obs": {"pos": [0, 0, height(t)], "vel": [0, 0, vz]},
                "mocap": {"pos": [0, 0, height(t)]},
            }
        )
        lines.append({"kind": "action", "monotonic_ns": ns, "step": step})
        lines.append(
            {"kind": "policy", "monotonic_ns": ns, "step": step, "phase": phase, "jump": 0}
        )
    for t in np.arange(0, n_steps / freq, 1 / pose_hz):
        lines.append(
            {"kind": "external_pose_sent", "monotonic_ns": int(t * 1e9), "pos": [0, 0, height(t)]}
        )
    lines.sort(key=lambda e: e["monotonic_ns"])
    with (tmp_path / "events.jsonl").open("w") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)
    return tmp_path


@pytest.mark.unit
def test_recovers_constant_acceleration(tmp_path: Path):
    run = _write_run(tmp_path, acc=7.0)
    (result,) = analyze_jump.analyze(str(run), plot=False)
    assert result["burn_s"] == pytest.approx(0.3, abs=1e-6)
    assert result["acc_mocap"] == pytest.approx(7.0, rel=1e-3)
    assert result["acc_estimator"] == pytest.approx(7.0, rel=1e-3)
    assert result["height_source"] == "external_pose_sent"
    assert result["battery_rest_v"] == 4.1
    assert (run / "jump_analysis.json").exists()


@pytest.mark.unit
def test_requires_controller_diagnostics(tmp_path: Path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"kind": "reset", "monotonic_ns": 0}) + "\n")
    with pytest.raises(ValueError, match="policy"):
        analyze_jump.analyze(str(tmp_path), plot=False)
