"""The solo aggressiveness knob of the recurrent policy in the real environment (CPU)."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.env_wrapper.actions import ActionConfig, to_command
from lsy_drone_racing.control.rl_race_multi.env_wrapper.aggressiveness import AggressivenessConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import LEVEL_METRICS, EnvConfig, RaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.observations import (
    ObsConfig,
    encode,
    knob_features,
)
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import rules
from lsy_drone_racing.control.rl_race_multi.export import export
from lsy_drone_racing.control.rl_race_multi.network import network_from_metadata, zeros
from lsy_drone_racing.control.rl_race_multi.train import RL_DIR, train
from lsy_drone_racing.envs.race_core import obs as race_obs
from lsy_drone_racing.utils import load_config, load_controller


def make(n: int, steps: int, knob: AggressivenessConfig) -> RaceEnv:
    cfg = EnvConfig(max_episode_steps=steps, obs=ObsConfig(knob_frequencies=3), aggressiveness=knob)
    return RaceEnv(n, cfg, device="cpu", seed=0)


def tilt_deg(state) -> np.ndarray:
    cos_tilt = state.pipeline_state.sim_data.plugins[rules.PLUGIN].cos_tilt
    return np.rad2deg(np.arccos(np.asarray(cos_tilt)))[:, 0]


@pytest.mark.integration
@pytest.mark.parametrize("redraw_prob", [0.0, 1.0])
def test_knob_is_observed_and_redrawn_only_as_configured(redraw_prob):
    n = 16
    env = make(n, 4, AggressivenessConfig(redraw_prob=redraw_prob))
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
        step = jax.jit(env.step)
        resets, running_changed = 0, False
        for _ in range(10):
            a = np.asarray(state.info["aggressiveness"])
            np.testing.assert_allclose(
                state.obs[:, 57:], knob_features(jnp.asarray(a), env.cfg.obs), atol=1e-6
            )
            np.testing.assert_allclose(tilt_deg(state), 70 + 20 * a, atol=1e-3)
            state = step(state, jnp.zeros((n, 4)))
            done = np.asarray(state.done, bool)
            new_a = np.asarray(state.info["aggressiveness"])
            # The terminal observation keeps the finished episode's knob.
            np.testing.assert_allclose(
                state.info["terminal_obs"][:, 57:],
                knob_features(jnp.asarray(a), env.cfg.obs),
                atol=1e-6,
            )
            resets += done.sum()
            running_changed |= bool((new_a != a)[~done].any())
        assert resets > 0
        assert running_changed == (redraw_prob > 0)
    finally:
        env.close()


@pytest.mark.integration
def test_eval_levels_scale_rules_and_rewards_and_split_metrics():
    knob = AggressivenessConfig(eval_levels=(0.0, 1.0), time_scale=(0.0, 1.0))
    env = make(4, 50, knob)
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
        np.testing.assert_array_equal(state.info["aggressiveness"], [0, 1, 0, 1])
        np.testing.assert_allclose(tilt_deg(state), [70, 90, 70, 90], atol=1e-3)
        metrics = jax.jit(env.step)(state, jnp.zeros((4, 4))).metrics
        # a = 0 pays no time penalty, a = 1 the full one.
        np.testing.assert_allclose(metrics["r_time"], [0, -0.05, 0, -0.05], atol=1e-7)
        for j, owner in enumerate(([1, 0, 1, 0], [0, 1, 0, 1])):
            assert all(f"a{j}_{name}" in metrics for name in LEVEL_METRICS)
            np.testing.assert_array_equal(metrics[f"a{j}_steps"], owner)
    finally:
        env.close()


@pytest.mark.integration
def test_knob_stays_solo_and_layout_must_match(tmp_path):
    with pytest.raises(ValueError, match="set together"):
        EnvConfig(aggressiveness=AggressivenessConfig())
    cfg = EnvConfig(obs=ObsConfig(knob_frequencies=3), aggressiveness=AggressivenessConfig())
    with pytest.raises(ValueError, match="solo-only"):
        MultiRaceEnv(2, cfg, None, None, device="cpu")
    with pytest.raises(ValueError, match="solo-only"):
        train(knob="film", end_stage="multi", output_root=str(tmp_path), device="cpu")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["append", "film", "append_film"])
def test_knob_smoke_train_evaluates_levels_and_deploys(tmp_path, mode):
    run = Path(
        train(
            config_file=str(RL_DIR / "configs/smoke.yaml"),
            output_root=str(tmp_path),
            device="cpu",
            end_stage="race",
            knob=mode,
            aggr_eval_levels=(0.0, 1.0),
        )
    )
    report = json.loads((run / "final_evaluation.json").read_text())
    assert report["levels"] == [0.0, 1.0] and set(report["per_level"]) == {"0.0", "1.0"}
    model = checkpoint.load(run / "checkpoints/race_final.pkl")
    assert model["network"]["knob"] == mode and model["network"]["observation_dim"] == 64
    destination = Path(export(str(run), stage="race"))
    cfg = load_config(run / "solo_track.toml")
    cfg.controller = dict(model_dir=str(destination), aggressiveness=0.7)
    env = RaceEnv(1, EnvConfig(), str(run / "solo_track.toml"), device="cpu")
    try:
        state = env.reset(jax.random.split(jax.random.PRNGKey(1), 1))
        raw = {k: np.asarray(v[0, 0]) for k, v in race_obs(state.pipeline_state).items()}
    finally:
        env.close()
    controller = load_controller(
        Path(__file__).parents[2] / "lsy_drone_racing/control/rl_race_multi_controller.py"
    )(raw, {}, cfg)
    command = controller.compute_control(raw, {})
    ego = {k: jnp.asarray(v)[None] for k, v in raw.items()}
    obs_cfg = ObsConfig(**model["env"]["obs"])
    features = encode(ego, jnp.zeros((1, 4)), obs_cfg, aggressiveness=jnp.array([0.7]))
    nets = network_from_metadata(model["network"]).factory()(64, 4)
    effective = checkpoint.inference_params(model)
    _, logits = nets.policy_network.apply(effective[0], effective[1], features, zeros((1,), 8))
    expected = to_command(jnp.tanh(logits[..., :4]), ActionConfig(**model["env"]["action"]))
    np.testing.assert_allclose(command, expected[0], atol=1e-6)
