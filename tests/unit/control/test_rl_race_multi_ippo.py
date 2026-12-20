"""IPPO: per-drone episodes, masked learning, symmetric reward and league export."""

import functools
import json
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("brax")

from lsy_drone_racing.control.rl_race_multi import league as multi_league
from lsy_drone_racing.control.rl_race_multi_ippo import checkpoint
from lsy_drone_racing.control.rl_race_multi_ippo import export as exporter
from lsy_drone_racing.control.rl_race_multi_ippo.env_wrapper import rewards
from lsy_drone_racing.control.rl_race_multi_ippo.env_wrapper.env import (
    EnvConfig,
    IPPORaceEnv,
    config_from_record,
)
from lsy_drone_racing.control.rl_race_multi_ippo.ippo import (
    PPOConfig,
    Rollout,
    act,
    advantages,
    agent_params,
    build_iteration,
    init_learner,
    init_memory,
)
from lsy_drone_racing.control.rl_race_multi_ippo.network import NetworkConfig
from lsy_drone_racing.control.rl_race_multi_ippo.rl_race_boomer import rewards as boomer_rewards
from lsy_drone_racing.control.rl_race_multi_ippo.rl_race_boomer.env import BoomerRaceEnv

NETWORK = NetworkConfig((16,), (16,), hidden_size=8, knob="append_film")


def step_reward(compute: object = None, **changes: object) -> tuple:
    """One world, both drones flying towards gate 3 of 23, nothing happening."""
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
    compute = compute or functools.partial(rewards.compute, rewards.RewardConfig())
    return compute(**{**values, **changes})


@pytest.mark.unit
def test_reward_is_competitive_and_stops_with_the_episode() -> None:
    """A gate pays more to the first drone; a waiting drone gets nothing; both pay a collision."""
    _, parts = step_reward(passed=jnp.array([[3, 2]]))
    assert parts["gate"].tolist() == [[5, 0]] and parts["lead"].tolist() == [[5, 0]]
    _, parts = step_reward(passed=jnp.array([[3, 4]]), before=jnp.array([[2, 4]]))
    assert parts["gate"].tolist() == [[5, 0]] and parts["lead"].tolist() == [[0, 0]]
    reward, _ = step_reward(active=jnp.array([[True, False]]))
    assert reward[0, 0] < 0 and reward[0, 1] == 0
    _, parts = step_reward(crashed=jnp.ones((1, 2), bool), collided=jnp.ones((1, 1), bool))
    assert parts["collision"].tolist() == [[-40, -40]] and not parts["crash"].any()
    _, parts = step_reward(
        before=jnp.full((1, 2), 22),
        passed=jnp.array([[23, 22]]),
        finish_times=jnp.array([[15.0, jnp.inf]]),
    )
    assert parts["win"].tolist() == [[50, 0]]


@pytest.mark.unit
def test_boomer_hunts_only_from_behind() -> None:
    """Ramming pays the trailing boomer by its knob; a leading boomer races and pays for contact."""
    cfg = boomer_rewards.BoomerConfig(ram=40.0, chase=2.0, strength=(0.5, 1.0), hunt_after_s=2.0)

    def step(before: list, a: float = 1.0, seconds: float = 5.0, **changes: object) -> dict:
        hunt = functools.partial(
            boomer_rewards.compute,
            cfg,
            rewards.RewardConfig(),
            seconds=jnp.array([seconds]),
            a=jnp.array([a]),
            previous_separation=jnp.array([1.5]),
        )
        before = jnp.array([before])
        changes.setdefault("passed", before)
        return step_reward(hunt, before=before, **changes)[1]

    contact = dict(crashed=jnp.ones((1, 2), bool), collided=jnp.ones((1, 1), bool))
    behind = step([2, 3], **contact)
    assert behind["ram"].tolist() == [[40, 0]] and behind["collision"].tolist() == [[0, -40]]
    half = step([2, 3], a=0.0, **contact)
    assert half["ram"].tolist() == [[20, 0]] and half["collision"].tolist() == [[-20, -40]]
    assert step([2, 3])["chase"].tolist() == [[1, 0]]
    for other in (step([3, 2], **contact), step([2, 3], seconds=1.0, **contact)):
        assert other["collision"].tolist() == [[-40, -40]] and not other["ram"].any()
    assert step([2, 3], passed=jnp.array([[3, 4]]))["gate"].tolist() == [[0, 5]]
    assert step([3, 2], passed=jnp.array([[4, 2]]))["gate"].tolist() == [[5, 0]]
    cfg = replace(cfg, always=True)
    leading = step([3, 2], **contact)
    assert leading["ram"].tolist() == [[40, 0]] and leading["collision"].tolist() == [[0, -40]]


@pytest.mark.unit
def test_boomer_starts_late() -> None:
    """The waiting boomer stays at its place; its one second to take off counts from its start."""
    cfg = EnvConfig(max_episode_steps=150, hidden_size=8)
    env = BoomerRaceEnv(2, cfg, device="cpu", boomer=boomer_rewards.BoomerConfig())
    try:
        state = env.reset(jax.random.PRNGKey(0))
        assert ((state.delay >= 0) & (state.delay <= 4)).all()
        state = state.replace(delay=jnp.array([0.0, 1.2]))
        place, step = state.data.sim_data.states.pos[:, 0], jax.jit(env.step)
        idle, ended = jnp.zeros((2, 2, 4)).at[..., 3].set(-1.0), []
        for i in range(115):
            state, result = step(state, idle)
            ended.append(np.asarray(result.ended[:, 0]))
            if i == 55:
                np.testing.assert_allclose(state.data.sim_data.states.pos[1, 0], place[1])
        first = np.argmax(ended, axis=0)
        np.testing.assert_allclose(first, [50, 110], atol=2)
    finally:
        env.close()


@pytest.mark.unit
def test_advantages_end_with_the_own_episode() -> None:
    """Nothing after a drone's end, not even the next race, reaches its earlier steps."""
    cfg = PPOConfig(discounting=0.5, gae_lambda=1.0, reward_scale=1.0)
    zero = jnp.zeros((2, 4, 1))
    reward = zero.at[0, :, 0].set(jnp.array([0.0, 1.0, 100.0, 100.0]))
    data = Rollout(
        obs=zero,
        raw_action=zero,
        log_prob=zero,
        value=zero,
        reward=reward,
        active=zero.at[0, 2].set(1.0),
        ended=zero.at[0, 1].set(1.0),
        done=zero > 0,
    )
    advantage, _ = advantages(cfg, data, jnp.full((2, 1), 8.0))
    np.testing.assert_allclose(advantage[0, :2, 0], [0.5, 1.0])
    np.testing.assert_allclose(advantage[1, :, 0], [0.5, 1.0, 2.0, 4.0])


@pytest.fixture(scope="module")
def trained() -> tuple:
    """Two iterations on a tiny race, from scratch."""
    cfg = EnvConfig(max_episode_steps=12, hidden_size=8)
    env = IPPORaceEnv(8, cfg, device="cpu")
    ppo = PPOConfig(unroll_length=8, num_minibatches=2, num_updates=1, critic_only_iterations=1)
    nets, opts, iteration = build_iteration(env, NETWORK, ppo, 2)
    start = init_learner(nets, NETWORK.observation_dim, opts, jax.random.PRNGKey(0), None)
    start = jax.device_get(start)
    learner, state = start, env.reset(jax.random.PRNGKey(1))
    memory, history = init_memory(8, 8), [start]
    for i in range(2):
        learner, state, memory, metrics, logs = iteration(
            jax.tree.map(jnp.array, learner), state, memory, jax.random.PRNGKey(i)
        )
        learner = jax.device_get(learner)
        history.append(learner)
    yield env, nets, history, metrics, logs
    env.close()


@pytest.mark.unit
def test_agents_learn_independently(trained: tuple) -> None:
    """The actor waits for its critic, then both agents change, each in its own way."""
    _, _, (start, first, second), metrics, logs = trained

    def same(a: object, b: object) -> bool:
        return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))

    assert same(start.policy, first.policy) and not same(start.value, first.value)
    assert not same(first.policy, second.policy)
    assert not same(agent_params(second, 0)[1], agent_params(second, 1)[1])
    assert all(np.isfinite(v).all() for v in jax.tree.leaves((metrics, logs)))
    assert metrics["ended"].sum() > 0  # The 12-step deadline ends episodes within the rollouts.


@pytest.mark.unit
def test_exported_agent_acts_the_same_in_the_league(trained: tuple, tmp_path: Path) -> None:
    """The league flies an IPPO agent with its own opponent inputs and knob."""
    env, nets, history, _, _ = trained
    learner = jax.tree.map(jnp.asarray, history[-1])
    pool_dir = tmp_path / "weights"
    paths = [tmp_path / "agent0.pkl", pool_dir / "agent1.pkl"]
    for i, path in enumerate(paths):
        checkpoint.save(
            agent_params(learner, i),
            path,
            network=NETWORK.metadata(),
            env=env.env_record(),
            stage="multi",
            steps=0,
        )
    restored = config_from_record(checkpoint.load(paths[0])["env"])
    assert restored == replace(env.cfg, action=env.action_cfg)
    action = env.env_record()["action"]
    pool = multi_league.League(
        str(paths[0]),
        NETWORK.metadata(),
        action,
        tmp_path / "league",
        4,
        weights_dir=pool_dir,
        mix=dict(ippo=1.0),
    )
    state = env.reset(jax.random.PRNGKey(5))
    _, expected, _, _ = act(
        nets, learner, state.obs, init_memory(8, 8)[0], jax.random.PRNGKey(0), True
    )
    memory = (jnp.zeros((8, pool.hidden_size)), jnp.zeros((8, pool.hidden_size)))
    for i in (0, 1):
        result = pool.predict(
            pool.packed(),
            jnp.full(8, i, jnp.int32),
            state.obs[:, i, :57],
            memory,
            jax.random.PRNGKey(0),
            True,
            a=state.a[:, i],
        )
        np.testing.assert_allclose(result[1], expected[:, i], atol=1e-5)


@pytest.mark.unit
def test_export_copies_the_chosen_labels_once(trained: tuple, tmp_path: Path) -> None:
    """Labels arrive from the command line as one string, a number or a tuple."""
    env, _, history, _, _ = trained
    run, pool = tmp_path / "run", tmp_path / "pool"
    for agent in (0, 1):
        for label in ("000300", "final"):
            checkpoint.save(
                agent_params(history[-1], agent),
                run / "checkpoints" / f"agent{agent}_{label}.pkl",
                network=NETWORK.metadata(),
                env=env.env_record(),
                stage="multi",
                steps=0,
            )
    (run / "settings.json").write_text("{}")
    assert len(exporter.export(str(run), "000300,final", destination=str(pool))) == 4
    assert (pool / "run_agent1_000300.pkl").exists()
    with pytest.raises(FileExistsError):
        exporter.export(str(run), 300, destination=str(pool))


@pytest.mark.unit
def test_league_gives_boomers_their_own_share(trained: tuple, tmp_path: Path) -> None:
    """Of a boomer run only agent 0 is exported; its record makes it the kind ``boomer``."""
    env, _, history, _, _ = trained
    run, weights = tmp_path / "run", tmp_path / "weights"
    record = env.env_record()
    for agent in (0, 1):
        checkpoint.save(
            agent_params(history[-1], agent),
            run / "checkpoints" / f"agent{agent}_final.pkl",
            network=NETWORK.metadata(),
            env=dict(
                record, ippo=dict(record["ippo"], boomer=asdict(boomer_rewards.BoomerConfig()))
            ),
            stage="multi",
            steps=0,
        )
    (run / "settings.json").write_text(json.dumps(dict(boomer={})))
    assert len(exporter.export(str(run), destination=str(weights))) == 1
    pool = multi_league.League(
        str(run / "checkpoints/agent1_final.pkl"),
        NETWORK.metadata(),
        record["action"],
        tmp_path / "league",
        4,
        weights_dir=weights,
        mix=dict(boomer=1.0),
    )
    assert pool.entries[1]["kind"] == "boomer"
    np.testing.assert_allclose(pool.probabilities(pool.packed()), [0, 1, 0, 0])
    np.testing.assert_allclose(pool.packed()["late"][1], [0.5, 0, 4])
