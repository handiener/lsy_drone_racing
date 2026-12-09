"""Current course selection must survive old checkpoints and cached path references."""

import importlib
import json
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).resolve().parents[3]
ORDER = [3, 2, -1, -3, -4, 1, -2, 4, 3, 2, -1, -3, -4, 1, -2, 4, 3, 2, -1, -3, -4, 1, -2]


@pytest.mark.parametrize("stack", ["rl_race", "rl_race_multi"])
def test_updated_dynamic_route_extends_cache_and_joins_the_new_finish(stack: str):
    path = importlib.import_module(f"lsy_drone_racing.control.{stack}.env_wrapper.path")
    cfg = load_config(ROOT / "config/level2.toml")
    asset = json.loads(Path(path.__file__).with_name("dynamic_reference.json").read_text())
    count = len(ORDER)
    order = jnp.array(cfg.env.track.gate_order)
    args = (
        jnp.broadcast_to(jnp.array(asset["gates_pos"]), (count, 4, 3)),
        jnp.broadcast_to(jnp.array(asset["gates_quat"]), (count, 4, 4)),
        jnp.abs(order) - 1,
        jnp.sign(order),
        jnp.arange(count),
        jnp.array(asset["start_pos"]),
    )
    points, cumulative = jax.jit(path.build_dynamic_polyline(cfg.env.track))(*args)
    assert points.shape == (23, 33, 3)
    assert np.isfinite(points).all() and (np.diff(cumulative, axis=1) > 0).all()
    # Keep the original guide exactly; the new finish reuses known directed legs.
    np.testing.assert_allclose(points[:20], asset["points"], atol=1e-6)
    np.testing.assert_allclose(points[20:, 0], points[19:-1, -1], atol=1e-6)
    # The final reverse crossing is through physical gate 2's plane.
    assert float(points[-1, -1, 0]) == pytest.approx(2, abs=1e-6)
    assert float(points[-1, -1, 2]) == pytest.approx(1.4, abs=0.2)


def test_current_level2_entry_configs_use_the_same_geometry_and_hardware():
    # multi_level2.toml remains the original default course used by generic env tests.
    names = ("level2.toml", "level2_LSTM_solo.toml", "multi_level2_RL.toml")
    configs = [tomllib.loads((ROOT / "config" / name).read_text()) for name in names]
    tracks = [c["env"]["track"] for c in configs]
    assert all(t["gate_order"] == ORDER for t in tracks)
    assert all(t["gates"] == tracks[0]["gates"] for t in tracks)
    assert all(t["obstacles"] == tracks[0]["obstacles"] for t in tracks)
    assert [g["pos"] for g in tracks[0]["gates"]] == [
        [2, 0, 0.67],
        [2, 0, 1.4],
        [-1, 1, 0.67],
        [-1, -1, 1.2],
    ]
    assert [o["pos"] for o in tracks[0]["obstacles"]] == [
        [0.05, 1.3, 1.55],
        [-1.36, -0.06, 1.55],
        [1, 0.45, 1.55],
        [0, -1.41, 1.55],
    ]
    for cfg in configs:
        assert [(d["id"], d["channel"]) for d in cfg["deploy"]["drones"]] == [(10, 100), (20, 100)][
            : len(cfg["deploy"]["drones"])
        ]
