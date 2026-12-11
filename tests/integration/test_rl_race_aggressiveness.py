"""The aggressiveness knob inside the real environment (CPU, a few worlds)."""

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.rl_race.env_wrapper import rules
from lsy_drone_racing.control.rl_race.env_wrapper.aggressiveness import AggressivenessConfig
from lsy_drone_racing.control.rl_race.env_wrapper.env import LEVEL_METRICS, RaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.observations import knob_features
from lsy_drone_racing.control.rl_race.train import env_config


def make(n: int, steps: int, knob: AggressivenessConfig | None = None) -> RaceEnv:
    cfg = env_config("race", 80, 80, 70, 1.0, steps, aggressiveness=knob)
    return RaceEnv(n, cfg, device="cpu", seed=0)


def test_knob_is_observed_and_fixed_until_the_episode_ends():
    n = 16
    env = make(n, steps=4)
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
        step = jax.jit(env.step)
        resets, changed = 0, False
        for _ in range(10):
            a = np.asarray(state.info["aggressiveness"])
            np.testing.assert_allclose(
                state.obs[:, -env.cfg.obs.knob_size :],
                knob_features(jnp.asarray(a), env.cfg.obs),
                atol=1e-6,
            )
            state = step(state, jnp.zeros((n, 4)))
            done = np.asarray(state.done, bool)
            new_a = np.asarray(state.info["aggressiveness"])
            np.testing.assert_array_equal(new_a[~done], a[~done])
            resets += done.sum()
            changed |= bool((new_a != a)[done].any())
        # Short episodes end often; finished worlds draw a new knob.
        assert resets > 0 and changed
    finally:
        env._core.close()


def test_eval_levels_scale_rules_and_rewards_and_split_metrics():
    knob = AggressivenessConfig(eval_levels=(0.0, 1.0), time_scale=(0.0, 1.0))
    env = make(4, steps=50, knob=knob)
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
        np.testing.assert_array_equal(state.info["aggressiveness"], [0, 1, 0, 1])
        cos_tilt = np.asarray(state.pipeline_state.sim_data.plugins[rules.PLUGIN].cos_tilt)
        np.testing.assert_allclose(np.rad2deg(np.arccos(cos_tilt)).ravel(), [70, 90, 70, 90], 1e-4)
        metrics = jax.jit(env.step)(state, jnp.zeros((4, 4))).metrics
        # a = 0 pays no time penalty, a = 1 the full one.
        np.testing.assert_allclose(metrics["r_time"], [0, -0.05, 0, -0.05], atol=1e-7)
        for j, owner in enumerate(([1, 0, 1, 0], [0, 1, 0, 1])):
            assert all(f"a{j}_{name}" in metrics for name in LEVEL_METRICS)
            np.testing.assert_array_equal(metrics[f"a{j}_steps"], owner)
    finally:
        env._core.close()
