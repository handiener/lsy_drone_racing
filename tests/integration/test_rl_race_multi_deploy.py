"""The deploy controller flies its own drone in multi-drone races, as the training env assumes."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import serialization
from ml_collections import ConfigDict

from lsy_drone_racing.control.rl_race.controller import RaceController, policy_mean_action
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ACTION_ORDER
from lsy_drone_racing.control.rl_race.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, select_drone
from lsy_drone_racing.envs.race_core import obs as race_obs

OBS = ObsConfig(opponent=True)
BASELINE = (
    Path(__file__).resolve().parents[2]
    / "lsy_drone_racing/control/rl_race/models/baseline_bw5aml2f"
)


def _random_export(directory: Path) -> Path:
    """Write a random policy with the opponent layout in the export format (v2)."""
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
        "obs": {"n_gates": 2, "n_obstacles": 4, "battery": False, "opponent": True},
        "action": {
            "roll_limit_deg": 80,
            "pitch_limit_deg": 80,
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
    return directory


def _multi_config(model_dir: Path) -> ConfigDict:
    """A two-drone config as scripts/multi_sim.py passes it (per-rank settings in env.kwargs)."""
    kwargs = {"freq": 50, "sensor_range": 0.7, "control_mode": "attitude"}
    return ConfigDict(
        {
            "env": {"kwargs": [kwargs, kwargs]},
            "controller": [{"model_dir": str(model_dir)}, {"model_dir": str(model_dir)}],
        }
    )


def _official_obs(env: MultiRaceEnv, seed: int = 0) -> tuple:
    """A reset state and the official observation of its first world (drone axis first)."""
    state = env.reset(jax.random.split(jax.random.PRNGKey(seed), env.n_envs))
    raw = race_obs(state.pipeline_state)
    return state, {k: np.asarray(v[0]) for k, v in raw.items()}


@pytest.mark.integration
def test_controller_matches_the_env_for_learner_and_opponent(tmp_path: Path):
    model = _random_export(tmp_path / "policy")
    env = MultiRaceEnv(2, [model], config_path="real_track_multi.toml", device="cpu")
    state, obs = _official_obs(env)
    config = _multi_config(model)
    learner = RaceController(obs, {"rank": 0}, config)
    opponent = RaceController(obs, {"rank": 1}, config)
    # Drone 0 sees exactly the learner features of the training env.
    policy = env.opponents.opponents[0]
    expected = policy_mean_action(policy.policy, state.obs[:1], policy.activation)
    np.testing.assert_allclose(learner._predict(obs, learner._previous)[0], expected[0], atol=1e-5)
    # Drone 1 acts exactly as the env's frozen opponent.
    raw = race_obs(state.pipeline_state)
    present = np.ones(env.n_envs, bool)
    _, command, _ = env.opponents.act(
        state.info["opponent_index"],
        select_drone(raw, 1),
        select_drone(raw, 0),
        present,
        state.info["opponent_previous_action"],
        None,
    )
    np.testing.assert_allclose(opponent.compute_control(obs), command[0], atol=1e-5)


@pytest.mark.integration
def test_solo_policy_flies_its_own_drone_in_a_multi_race(tmp_path: Path):
    env = MultiRaceEnv(1, [BASELINE], config_path="real_track_multi.toml", device="cpu")
    _, obs = _official_obs(env, seed=2)
    config = _multi_config(BASELINE)
    for rank in (0, 1):
        multi = RaceController(obs, {"rank": rank}, config)
        own = {k: v[rank] for k, v in obs.items()}
        solo = RaceController(
            own,
            {},
            ConfigDict(
                {
                    **config.to_dict(),
                    "controller": {"model_dir": str(BASELINE)},
                    "env": {"freq": 50, "control_mode": "attitude"},
                }
            ),
        )
        np.testing.assert_allclose(multi.compute_control(obs), solo.compute_control(own), atol=1e-6)


@pytest.mark.integration
def test_multi_observation_without_rank_is_refused(tmp_path: Path):
    env = MultiRaceEnv(1, [BASELINE], config_path="real_track_multi.toml", device="cpu")
    _, obs = _official_obs(env)
    with pytest.raises(RuntimeError, match="rank"):
        RaceController(obs, {}, _multi_config(BASELINE))


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["pid", "mpc"])
def test_scripted_opponent_matches_its_controller_and_draws_speeds_per_world(kind: str):
    from lsy_drone_racing.control.mpc_race_controller import MPCRaceController
    from lsy_drone_racing.control.pid_race_controller import PIDRaceController

    env = MultiRaceEnv(8, [f"{kind}:1.6-2.0"], config_path="real_track_multi.toml", device="cpu")
    state, obs = _official_obs(env)
    speed = np.asarray(state.info["opponent_state"][kind]["speed"])
    assert np.all((speed >= 1.6) & (speed <= 2.0)) and np.ptp(speed) > 0.05
    raw = race_obs(state.pipeline_state)
    _, command, new = env.opponents.act(
        state.info["opponent_index"],
        select_drone(raw, 1),
        select_drone(raw, 0),
        np.ones(env.n_envs, bool),
        state.info["opponent_previous_action"],
        None,
        state.info["opponent_state"],
    )
    config = _multi_config(BASELINE)
    config.controller[1] = {"speed": float(speed[0])}
    config.sim = {"dynamics": "first_principles", "drone": "cf21B_500"}
    controller_class = {"pid": PIDRaceController, "mpc": MPCRaceController}[kind]
    controller = controller_class(obs, {"rank": 1}, config)
    np.testing.assert_allclose(controller.compute_control(obs), command[0], atol=1e-4)
    np.testing.assert_array_equal(np.asarray(new[kind]["speed"]), speed)  # kept in the episode
