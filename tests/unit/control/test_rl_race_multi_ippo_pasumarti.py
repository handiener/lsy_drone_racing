"""IPPO with the reward of Pasumarti et al.: laps in the lead pay, crashes cost little."""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti import checkpoint
from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti import export as exporter
from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.env_wrapper import rewards
from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.env_wrapper.env import (
    EnvConfig,
    IPPORaceEnv,
)
from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.ippo import (
    PPOConfig,
    agent_params,
    build_iteration,
    init_learner,
    init_memory,
)
from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.network import NetworkConfig

NETWORK = NetworkConfig((16,), (16,), hidden_size=8, knob="append_film")


def step_reward(**changes: object) -> dict:
    """Components of one step in one world, both drones flying after 2 of 23 passes."""
    ones, zero = jnp.ones((1, 2)), jnp.zeros((1, 2))
    values = dict(
        active=ones > 0,
        before=jnp.full((1, 2), 2),
        passed=jnp.full((1, 2), 2),
        crashed=zero > 0,
        collided=jnp.zeros((1, 1), bool),
        timeout=zero > 0,
        finish_times=jnp.full((1, 2), jnp.inf),
        n_seq=23,
        ang_vel=zero,
        speed=ones,
        previous_distance=ones,
        distance=ones,
        next_distance=ones,
        separation=ones,
        motor_cost=zero,
        knob=dict(motor_penalty=zero, time_scale=ones, proximity_scale=ones, collision_scale=ones),
    )
    compute = functools.partial(rewards.compute, rewards.RewardConfig())
    return compute(**{**values, **changes})[1]


@pytest.mark.unit
def test_laps_in_the_lead_pay_and_crashes_cost_little() -> None:
    """Gates pay 5 + 5 first, a lap 50 only in the lead, a crash 2, waiting nothing."""
    parts = step_reward()
    assert all(not v.any() for v in parts.values())  # No time cost.
    parts = step_reward(before=jnp.array([[7, 6]]), passed=jnp.array([[8, 6]]))
    assert parts["gate"].tolist() == [[5, 0]] and parts["lead"].tolist() == [[5, 0]]
    assert parts["lap"].tolist() == [[50, 0]]
    parts = step_reward(before=jnp.array([[7, 9]]), passed=jnp.array([[8, 9]]))
    assert parts["lap"].tolist() == [[0, 0]]
    crashed = jnp.array([[False, True]])
    parts = step_reward(before=jnp.array([[7, 9]]), passed=jnp.array([[8, 9]]), crashed=crashed)
    assert parts["lap"].tolist() == [[50, 0]] and parts["crash"].tolist() == [[0, -2]]
    parts = step_reward(
        before=jnp.array([[22, 20]]),
        passed=jnp.array([[23, 20]]),
        finish_times=jnp.array([[15.0, jnp.inf]]),
    )
    assert parts["lap"].tolist() == [[50, 0]] and not parts["win"].any()
    parts = step_reward(crashed=jnp.ones((1, 2), bool), collided=jnp.ones((1, 1), bool))
    assert parts["collision"].tolist() == [[-2, -2]]


@pytest.mark.unit
def test_trains_and_exports(tmp_path: Path) -> None:
    """One iteration from scratch changes both agents; export copies both into the pool."""
    cfg = EnvConfig(max_episode_steps=12, hidden_size=8)
    env = IPPORaceEnv(8, cfg, device="cpu")
    ppo = PPOConfig(unroll_length=8, num_minibatches=2, num_updates=1, critic_only_iterations=0)
    nets, opts, iteration = build_iteration(env, NETWORK, ppo, 1)
    start = jax.device_get(
        init_learner(nets, NETWORK.observation_dim, opts, jax.random.PRNGKey(0), None)
    )
    learner, *_, metrics, _ = iteration(
        jax.tree.map(jnp.array, start),
        env.reset(jax.random.PRNGKey(1)),
        init_memory(8, 8),
        jax.random.PRNGKey(2),
    )
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(metrics))
    run = tmp_path / "run"
    for agent in (0, 1):
        before, after = agent_params(start, agent), agent_params(jax.device_get(learner), agent)
        assert any(
            not np.array_equal(x, y)
            for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after))
        )
        checkpoint.save(
            after,
            run / "checkpoints" / f"agent{agent}_final.pkl",
            network=NETWORK.metadata(),
            env=env.env_record(),
            stage="multi",
            steps=0,
        )
    env.close()
    assert exporter.POOL.parts[-4:] == ("league_pool_pasumarti", "weights", "lstm", "ippo")
    assert len(exporter.export(str(run), destination=str(tmp_path / "pool"))) == 2
