"""The sys-id schedule is built as configured and the sequence finishes on a point-mass drone."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.sysid_controller import SysIdController
from lsy_drone_racing.utils import load_config

CONFIG = Path(__file__).parents[3] / "config/sysid.toml"
START = np.array([0.5, -1.0, 0.05])


def _obs(pos, vel, quat=(0.0, 0.0, 0.0, 1.0)) -> dict:
    return {"pos": np.asarray(pos, float), "vel": np.asarray(vel, float), "quat": np.asarray(quat, float)}


def _controller(**overrides) -> SysIdController:
    config = load_config(CONFIG)
    for k, v in overrides.items():
        config.sysid[k] = v
    return SysIdController(_obs(START, np.zeros(3)), {}, config)


@pytest.mark.unit
def test_schedule_covers_every_level_per_cycle():
    ctrl = _controller()
    p = ctrl.p
    steps = [m for m in ctrl.maneuvers if m.kind == "staircase"]
    assert len(steps) == p["n_cycles"] * len(p["step_levels"])
    for cycle in range(p["n_cycles"]):
        levels = sorted(m.params["thrust"] for m in steps if m.label.startswith(f"c{cycle} "))
        assert levels == sorted(p["step_levels"])
    hover_z = START[2] + p["hover_height"]
    for m in steps:  # climbing burns start low, sinking burns high
        expected = hover_z - p["step_offset_z"] if m.params["up"] else hover_z + p["step_offset_z"]
        assert m.start[2] == pytest.approx(expected)
        assert m.params["up"] == (m.params["thrust"] > ctrl.mass * ctrl.g)


@pytest.mark.unit
def test_unknown_parameter_and_maneuver_are_rejected():
    with pytest.raises(ValueError, match="Unknown \\[sysid\\]"):
        _controller(burn_s=0.3)
    with pytest.raises(ValueError, match="Unknown maneuvers"):
        _controller(sequence=["staircase", "flip"])


@pytest.mark.unit
def test_dash_line_is_split_into_alternating_trapezoids():
    ctrl = _controller(sequence=["dash"], n_cycles=1, dash_speeds=[1.0, 10.0])
    slow, fast = ctrl.maneuvers
    assert np.allclose(slow.start[:2], ctrl.p["dash_a"]) and np.allclose(fast.start[:2], ctrl.p["dash_b"])
    dist = np.linalg.norm(np.subtract(ctrl.p["dash_b"], ctrl.p["dash_a"]))
    assert fast.params["v"] == pytest.approx(np.sqrt(dist * ctrl.p["dash_accel"]))  # line too short for 10 m/s


@pytest.mark.unit
def test_sequence_finishes_on_point_mass():
    """Instant attitude, thrust along body z, gravity: every phase is reached and the drone stays in the box."""
    ctrl = _controller()
    dt, pos, vel, quat = 1 / 50, START.copy(), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    phases, z = set(), []
    for _ in range(50 * 400):
        action = ctrl.compute_control(_obs(pos, vel, quat))
        phases.add(ctrl.deployment_diagnostics()["phase"])
        rot = R.from_euler("xyz", action[:3])
        quat = rot.as_quat()
        acc = rot.as_matrix()[:, 2] * action[3] / ctrl.mass - [0, 0, ctrl.g]
        vel = vel + acc * dt
        pos = pos + vel * dt
        if ctrl._phase not in ("takeoff", "drift"):
            z.append(pos[2])
        if ctrl.step_callback(action, _obs(pos, vel, quat), 0.0, False, False, {}):
            break
    else:
        pytest.fail("sequence did not finish")
    assert {"takeoff", "hover", "settle", "maneuver", "catch", "drift"} <= phases
    assert ctrl.p["min_z"] - 0.1 < min(z) and max(z) < ctrl.p["max_z"] + 0.1
