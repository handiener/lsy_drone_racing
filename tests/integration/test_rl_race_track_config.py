"""The rl_race env trains on a chosen track config and can use its real arena bounds."""

import jax
import jax.numpy as jnp
import pytest

from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig, RaceEnv


def _crash_after_one_step_at(env: RaceEnv, pos: tuple[float, float, float]) -> float:
    """Place every world's drone at ``pos`` (at rest), take one step, return the crash flag."""
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), env.n_envs))
    data = state.pipeline_state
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
