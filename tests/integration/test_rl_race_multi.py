"""The two-drone env: official crash rules, collision attribution, episode ends and starts."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.envs.base import State

from lsy_drone_racing.control.rl_race.env_wrapper.multi import MultiEnvConfig, MultiRaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.thrust_curve import ThrustCurveConfig

MODEL = (
    Path(__file__).resolve().parents[2]
    / "lsy_drone_racing/control/rl_race/models/baseline_bw5aml2f"
)
FREE_A, FREE_B = (0.0, 0.0, 1.0), (0.0, -0.6, 1.0)  # in the air, away from gates and obstacles
OBSTACLE = "obstacle"  # inside the pole of obstacle 0 (randomized per world), 1 m up


@pytest.fixture(scope="module")
def env() -> MultiRaceEnv:
    return MultiRaceEnv(
        4, [MODEL], MultiEnvConfig(), config_path="real_track_multi.toml", device="cpu"
    )


def _step_from(
    env: MultiRaceEnv, learner: tuple | str, opponent: tuple | str
) -> tuple[State, State]:
    """Place both drones (at rest) in every world, take one step; return (before, after)."""
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), env.n_envs))
    data = state.pipeline_state
    data = data.replace(steps=jnp.full_like(data.steps, 100))  # well after takeoff
    sim = data.sim_data
    pole = data.obstacles_pos[:, 0].at[:, 2].set(1.0)

    def where(spot: tuple | str) -> jax.Array:
        return pole if spot == OBSTACLE else jnp.broadcast_to(jnp.asarray(spot), pole.shape)

    pos = jnp.stack([where(learner), where(opponent)], axis=1).astype(jnp.float32)
    sim = sim.replace(states=sim.states.replace(pos=pos, vel=jnp.zeros_like(sim.states.vel)))
    state = state.replace(pipeline_state=data.replace(sim_data=sim))
    action = jnp.zeros((env.n_envs, 4))  # level attitude, mid thrust
    return state, env.step(state, action)


@pytest.mark.integration
def test_touching_drones_both_crash_and_the_learner_pays_the_collision(env: MultiRaceEnv):
    _, after = _step_from(env, FREE_A, (FREE_A[0] + 0.03, FREE_A[1], FREE_A[2]))
    m = after.metrics
    for name in ("collision", "crashed", "opponent_crashed", "official_done"):
        np.testing.assert_array_equal(m[name], 1.0, err_msg=name)
    np.testing.assert_allclose(m["r_collision"], -env.cfg.multi_reward.collision)
    np.testing.assert_allclose(m["r_crash"], -env.cfg.reward.crash)


@pytest.mark.integration
def test_an_obstacle_crash_is_not_a_collision(env: MultiRaceEnv):
    _, after = _step_from(env, OBSTACLE, FREE_B)
    m = after.metrics
    np.testing.assert_array_equal(m["crashed"], 1.0)
    np.testing.assert_array_equal(m["collision"], 0.0)
    np.testing.assert_array_equal(m["opponent_crashed"], 0.0)
    np.testing.assert_array_equal(m["r_collision"], 0.0)


@pytest.mark.integration
def test_the_opponent_crashing_does_not_end_the_learner_episode(env: MultiRaceEnv):
    before, after = _step_from(env, FREE_A, OBSTACLE)
    np.testing.assert_array_equal(after.metrics["opponent_crashed"], 1.0)
    np.testing.assert_array_equal(after.done, 0.0)
    np.testing.assert_array_equal(after.metrics["crashed"], 0.0)
    solo = env.cfg.obs.size - 8
    assert np.all(np.asarray(before.obs[:, -1]) == 1.0)  # opponent present before
    assert np.all(np.asarray(after.obs[:, solo:]) == 0.0)  # all opponent features gone
    later = env.step(after, jnp.zeros((env.n_envs, 4)))  # no second crash or collision
    np.testing.assert_array_equal(later.metrics["opponent_crashed"], 0.0)
    np.testing.assert_array_equal(later.metrics["collision"], 0.0)


@pytest.mark.integration
def test_starts_are_separated_and_both_drones_are_on_the_platform():
    env = MultiRaceEnv(
        64, [MODEL], MultiEnvConfig(), config_path="real_track_multi.toml", device="cpu"
    )
    state = env.reset(jax.random.split(jax.random.PRNGKey(3), env.n_envs))
    pos = np.asarray(state.pipeline_state.sim_data.states.pos)
    distance = np.linalg.norm(pos[:, 0, :2] - pos[:, 1, :2], axis=-1)
    assert distance.min() >= env.cfg.min_start_distance
    np.testing.assert_allclose(
        pos[..., :2], np.broadcast_to([0.5, -1.0], pos[..., :2].shape), atol=0.13
    )
    takeoff = np.asarray(state.pipeline_state.takeoff_pos)
    np.testing.assert_allclose(takeoff, pos)  # takeoff spots follow the (swapped) starts


@pytest.mark.integration
def test_thrust_curve_gives_each_drone_its_own_pack():
    cfg = MultiEnvConfig(thrust_curve=ThrustCurveConfig(enabled=True))
    env = MultiRaceEnv(4, [MODEL], cfg, config_path="real_track_multi.toml", device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(1), env.n_envs))
    state = env.step(state, jnp.zeros((env.n_envs, 4)))
    gain = np.asarray(state.pipeline_state.sim_data.controls.attitude.params["tc_gain"])
    assert gain.shape == (4, 2)
    assert not np.allclose(gain[:, 0], gain[:, 1])
    np.testing.assert_allclose(gain, state.info["thrust_curve"]["tc_gain"])
