"""The rl_race env trains on a chosen track config and can use its real arena bounds."""

import jax
import jax.numpy as jnp
import pytest

from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig, RaceEnv


def _crash_after_one_step_at(
    env: RaceEnv, pos: tuple[float, float, float], steps: int | None = None
) -> float:
    """Place every world's drone at ``pos`` (at rest), take one step, return the crash flag.

    ``steps`` sets how long the episode has already run (default: just reset).
    """
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), env.n_envs))
    data = state.pipeline_state
    if steps is not None:
        data = data.replace(steps=jnp.full_like(data.steps, steps))
    sim = data.sim_data
    moved = jnp.broadcast_to(jnp.asarray(pos, jnp.float32), sim.states.pos.shape)
    still = jnp.zeros_like(sim.states.vel)
    sim = sim.replace(states=sim.states.replace(pos=moved, vel=still))
    state = state.replace(pipeline_state=data.replace(sim_data=sim))
    action = jnp.zeros((env.n_envs, 4))  # level attitude, mid thrust
    return float(env.step(state, action).metrics["crashed"].max())


@pytest.mark.integration
def test_track_bounds_end_episodes_at_the_real_arena_limit():
    """A drone at y = 1.8 m is outside the real arena (1.75 m) but inside the sim box (3 m)."""
    real = RaceEnv(2, EnvConfig(track_bounds=True), config_path="real_track.toml", device="cpu")
    sim_box = RaceEnv(2, EnvConfig(), config_path="real_track.toml", device="cpu")
    assert real.config_path.name == "real_track.toml"
    assert _crash_after_one_step_at(real, (0.0, 1.8, 1.0)) == 1.0
    assert _crash_after_one_step_at(sim_box, (0.0, 1.8, 1.0)) == 0.0
    assert _crash_after_one_step_at(real, (0.0, 1.6, 1.0)) == 0.0  # inside both


@pytest.mark.integration
def test_floor_and_margin_count_as_crashes_with_track_bounds():
    """real_track.toml has z_low = -0.001, where the sim parks drones on the floor: that must
    still crash, and so must coming within the 5 cm margin of a wall, the ceiling or the floor."""
    env = RaceEnv(2, EnvConfig(track_bounds=True), config_path="real_track.toml", device="cpu")
    airborne = 100  # 2 s into the episode
    assert _crash_after_one_step_at(env, (0.0, 0.0, 1.0), airborne) == 0.0
    assert _crash_after_one_step_at(env, (0.0, 0.0, -0.001), airborne) == 1.0  # on the floor
    assert _crash_after_one_step_at(env, (0.0, 0.0, 0.04), airborne) == 1.0  # floor margin
    assert _crash_after_one_step_at(env, (0.0, 0.0, 0.07), airborne) == 0.0
    assert _crash_after_one_step_at(env, (2.46, 0.0, 1.0), airborne) == 1.0  # x wall 2.5 m
    assert _crash_after_one_step_at(env, (2.40, 0.0, 1.0), airborne) == 0.0
    assert _crash_after_one_step_at(env, (0.0, -1.71, 1.0), airborne) == 1.0  # y wall 1.75 m
    assert _crash_after_one_step_at(env, (0.0, 0.0, 1.96), airborne) == 1.0  # ceiling 2.0 m


@pytest.mark.integration
def test_official_takeoff_is_not_a_floor_crash():
    """Right after reset the drone sits on its takeoff spot below the floor margin."""
    env = RaceEnv(2, EnvConfig(track_bounds=True), config_path="real_track.toml", device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 2))
    takeoff = state.pipeline_state.sim_data.states.pos[0, 0]
    assert float(takeoff[2]) < env.cfg.bounds_margin
    assert _crash_after_one_step_at(env, tuple(float(v) for v in takeoff)) == 0.0
