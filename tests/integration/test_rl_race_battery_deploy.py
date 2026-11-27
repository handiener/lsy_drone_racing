"""The deploy controller builds the battery observation exactly as the training env does."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization
from ml_collections import ConfigDict

from lsy_drone_racing.control.rl_race.controller import RaceController, policy_mean_action
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ACTION_ORDER
from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig, RaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, squeeze_drone_axis
from lsy_drone_racing.control.rl_race.env_wrapper.thrust_curve import ThrustCurveConfig
from lsy_drone_racing.envs.race_core import obs as race_obs

OBS = ObsConfig(battery=True)


def _random_export(directory: Path) -> dict:
    """Write a random policy in the export format (format v2) with the battery layout."""
    rng = np.random.default_rng(0)
    sizes = [OBS.size, 32, 32, 8]
    arrays = {
        "mean": rng.normal(size=OBS.size).astype(np.float32),
        "std": rng.uniform(0.5, 2.0, OBS.size).astype(np.float32),
        "layers": [
            {
                "kernel": rng.normal(scale=0.3, size=(a, b)).astype(np.float32),
                "bias": rng.normal(scale=0.1, size=b).astype(np.float32),
            }
            for a, b in zip(sizes[:-1], sizes[1:])
        ],
    }
    bundle = {
        "format_version": 2,
        "action_order": list(ACTION_ORDER),
        "action_dim": 4,
        "observation_dim": OBS.size,
        "obs": {"n_gates": OBS.n_gates, "n_obstacles": OBS.n_obstacles, "battery": True},
        "action": {
            "roll_limit_deg": 70,
            "pitch_limit_deg": 70,
            "yaw_limit_deg": 70,
            "thrust_min": 0.0855,
            "thrust_max": 0.8,
        },
        "network": {"activation": "swish"},
        "freq": 50,
    }
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(bundle))
    (directory / "policy.msgpack").write_bytes(serialization.msgpack_serialize(arrays))
    return arrays


def _config(model_dir: Path, battery_rest_v: float | None = None) -> ConfigDict:
    controller = {"model_dir": str(model_dir)}
    if battery_rest_v is not None:
        controller["battery_rest_v"] = battery_rest_v
    return ConfigDict({"env": {"control_mode": "attitude", "freq": 50}, "controller": controller})


@pytest.mark.integration
def test_deploy_features_and_action_match_training(tmp_path: Path):
    arrays = _random_export(tmp_path / "model")
    cfg = EnvConfig(thrust_curve=ThrustCurveConfig(enabled=True), obs=OBS)
    env = RaceEnv(4, cfg, config_path="real_track.toml", device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(3), 4))
    raw = squeeze_drone_axis(race_obs(state.pipeline_state))
    world = 2
    obs = {key: np.asarray(value[world]) for key, value in raw.items()}
    volt = float(state.info["thrust_curve"]["v_measured"][world])  # what the drone would report

    controller = RaceController(obs, {"battery_rest_v": volt}, _config(tmp_path / "model"))
    action, _ = controller._predict(obs, jnp.zeros(4, jnp.float32))

    policy = jax.tree.map(jnp.asarray, arrays)
    expected = policy_mean_action(policy, state.obs[world][None], "swish")[0]
    np.testing.assert_allclose(np.asarray(action), np.asarray(expected), rtol=1e-5, atol=1e-6)


@pytest.mark.integration
def test_battery_policy_refuses_to_start_without_a_voltage(tmp_path: Path):
    _random_export(tmp_path / "model")
    env = RaceEnv(
        2,
        EnvConfig(thrust_curve=ThrustCurveConfig(enabled=True), obs=OBS),
        config_path="real_track.toml",
        device="cpu",
    )
    raw = squeeze_drone_axis(
        race_obs(env.reset(jax.random.split(jax.random.PRNGKey(0), 2)).pipeline_state)
    )
    obs = {key: np.asarray(value[0]) for key, value in raw.items()}
    with pytest.raises(RuntimeError, match="battery voltage at rest"):
        RaceController(obs, {"battery_rest_v": None}, _config(tmp_path / "model"))
    with pytest.raises(RuntimeError, match="Implausible"):
        RaceController(obs, {"battery_rest_v": 0.0}, _config(tmp_path / "model"))
    # Simulation: explicit config value instead of the drone's reading.
    controller = RaceController(obs, {}, _config(tmp_path / "model", battery_rest_v=3.95))
    assert controller.battery_rest_v == pytest.approx(3.95)
