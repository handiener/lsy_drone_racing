"""Race objectives, terminal rules and Solo-to-Multi feature schedules."""

import inspect
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from brax.training.acme import running_statistics, specs

from lsy_drone_racing.control.rl_race_multi.env_wrapper import rewards
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import completion_outcome
from lsy_drone_racing.control.rl_race_multi.evaluation import competition_score, config_from_record
from lsy_drone_racing.control.rl_race_multi.network import (
    NetworkConfig,
    OpponentInputSchedule,
    scale_opponent_inputs,
    zeros,
)
from lsy_drone_racing.control.rl_race_multi.train import RL_DIR, train


def reward(mode: str = "competitive_sparse", **changes):
    cfg = rewards.multi_preset(mode)
    values = dict(
        event=dict(gates=jnp.array([0]), finished=jnp.array([False]), crashed=jnp.array([False])),
        ang_vel=jnp.zeros((1, 3)),
        progress=jnp.zeros(1),
        gate_first=jnp.ones(1),
        signed_rank=jnp.ones(1),
        distance=jnp.ones(1),
        speed=jnp.zeros(1),
        pair_collision=jnp.array([False]),
        win_on_finish=jnp.array([False]),
        timeout=jnp.array([False]),
        active=jnp.array([True]),
        opponent_active=jnp.array([True]),
    )
    values.update(changes)
    return jax.jit(lambda **kwargs: rewards.multi_compute(cfg, **kwargs))(**values)


@pytest.mark.parametrize("first,expected", [(0.0, 4.95), (0.5, 7.45), (1.0, 9.95)])
def test_sparse_gate_rewards_distinguish_first_and_following(first: float, expected: float):
    result, _ = reward(
        event=dict(gates=jnp.array([1]), finished=jnp.array([False]), crashed=jnp.array([False])),
        gate_first=jnp.array([first]),
    )
    assert float(result[0]) == pytest.approx(expected)


def test_finish_bonus_requires_actual_completion_and_rewards_losing_finish_too():
    _, parts = reward(win_on_finish=jnp.array([True]))
    assert parts["outcome"][0] == 0
    event = dict(gates=jnp.array([1]), finished=jnp.array([True]), crashed=jnp.array([False]))
    won, _ = reward(event=event, win_on_finish=jnp.array([True]))
    lost, _ = reward(event=event, gate_first=jnp.array([0.0]))
    assert float(won[0]) == pytest.approx(69.95)
    assert float(lost[0]) == pytest.approx(14.95)


@pytest.mark.parametrize("pair,expected", [(False, -20), (True, -40)])
def test_collision_penalty_is_once_and_never_double_counts_crash(pair: bool, expected: float):
    event = dict(gates=jnp.array([0]), finished=jnp.array([False]), crashed=jnp.array([True]))
    result, _ = reward(event=event, pair_collision=jnp.array([pair]))
    assert result[0] == expected
    # The knob scales the cost of a collision, never the one of an own crash.
    scaled, _ = reward(event=event, pair_collision=jnp.array([pair]), collision_scale=3.0)
    assert scaled[0] == (3 * expected if pair else expected)
    inactive, _ = reward(event=event, pair_collision=jnp.array([pair]), active=jnp.array([False]))
    assert inactive[0] == 0


@pytest.mark.parametrize("mode", ["competitive_sparse", "safe_progress"])
def test_hover_is_negative_even_when_leading_or_opponent_is_gone(mode: str):
    for opponent_active in [True, False]:
        result, parts = reward(mode, opponent_active=jnp.array([opponent_active]))
        assert result[0] < 0
        assert parts["outcome"][0] == 0
        expired, parts = reward(
            mode, timeout=jnp.array([True]), opponent_active=jnp.array([opponent_active])
        )
        assert parts["timeout"][0] == -20 and expired[0] < -20


def test_progress_uses_previous_target_across_gate_change_without_a_reset_jump():
    gates = jnp.array([[[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
    args = dict(
        gates=gates,
        sequence=jnp.array([0, 1]),
        before=jnp.array([[0, 0]]),
        passed=jnp.array([[1, 0]]),
        previous_pos=jnp.array([[[0.99, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        pos=jnp.array([[[1.01, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        delta=jnp.array([[1, 0]]),
    )
    progress, first, rank = jax.jit(rewards.race_geometry)(**args)
    assert abs(float(progress[0])) < 1e-6
    assert first[0] == 1 and rank[0] == 1


@pytest.mark.parametrize(
    "times,crashed,timeout,expected",
    [
        ([np.inf, np.inf], [False, True], False, (0, 0, 0, 0, 0)),
        ([np.inf, 10.0], [False, False], False, (0, 0, 0, 0, 0)),
        ([12.0, np.inf], [False, True], False, (1, 1, 0, 0, 0)),
        ([12.0, 10.0], [False, False], False, (1, 0, 1, 0, 0)),
        ([np.inf, np.inf], [True, False], False, (1, 0, 0, 0, 1)),
        ([np.inf, np.inf], [True, True], False, (1, 0, 0, 1, 0)),
        ([np.inf, np.inf], [False, True], True, (1, 0, 0, 1, 0)),
        ([12.0, 12.0], [False, False], False, (1, 0, 0, 1, 0)),
    ],
)
def test_learner_terminal_outcomes(times, crashed, timeout, expected):
    actual = completion_outcome(
        jnp.array([times]), jnp.array([crashed]), jnp.array([timeout]), False
    )
    assert tuple(int(v[0]) for v in actual) == expected


def test_opponent_gate_preserves_weights_and_solo_at_zero_and_learns_when_positive():
    nets = NetworkConfig((16,), (16,), hidden_size=8).factory()(57, 4)
    params = (
        running_statistics.init_state(specs.Array((57,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    solo = jnp.ones((2, 57)).at[:, 49:].set(0)
    opponents = solo.at[:, 49:].set(1)
    original = nets.policy_network.apply(params[0], params[1], solo, zeros((2,), 8))[1]
    restored = scale_opponent_inputs(params, 0.0)
    solo_after = nets.policy_network.apply(restored[0], restored[1], solo, zeros((2,), 8))[1]
    active_after = nets.policy_network.apply(restored[0], restored[1], opponents, zeros((2,), 8))[1]
    np.testing.assert_allclose(original, solo_after, atol=1e-6)
    np.testing.assert_allclose(original, active_after, atol=1e-6)

    def forward(actor, gain):
        effective = scale_opponent_inputs((params[0], actor, params[2]), gain)
        return nets.policy_network.apply(effective[0], effective[1], opponents, zeros((2,), 8))[
            1
        ].sum()

    gradient = jax.grad(forward)(params[1], 0.5)
    assert np.linalg.norm(gradient["params"]["lstm"]["ig"]["kernel"][49:57]) > 0
    gradient0 = jax.grad(forward)(params[1], 0.0)
    np.testing.assert_array_equal(gradient0["params"]["lstm"]["ig"]["kernel"][49:57], 0)
    assert np.linalg.norm(params[1]["params"]["lstm"]["ig"]["kernel"][49:57]) > 0
    for before, after in zip(
        jax.tree.leaves(params), jax.tree.leaves(scale_opponent_inputs(params, 1))
    ):
        np.testing.assert_array_equal(before, after)


def test_opponent_schedule_uses_actor_iterations_and_resumes_without_restarting():
    schedule = OpponentInputSchedule(512, warmup_iterations=80)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(schedule.gain))(jnp.array([0, 79, 80, 81, 336, 592, 1000])),
        [0, 0, 0, 1 / 512, 0.5, 1, 1],
    )
    saved = schedule.record(336)
    resumed = OpponentInputSchedule(saved["ramp_iterations"], 80, saved["actor_iterations"])
    assert resumed.record(0)["gain"] == resumed.record(80)["gain"] == 0.5
    assert resumed.record(336)["gain"] == 1
    assert OpponentInputSchedule(0, 80).record(0)["gain"] == 1
    for bad in (-1, -512):
        with pytest.raises(ValueError, match="nonnegative"):
            OpponentInputSchedule(bad)


def test_multi_presets_are_saved_separately_from_solo_rewards_and_reject_camping():
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig

    solo = asdict(EnvConfig())
    assert config_from_record(solo).multi_reward is None
    solo["multi_reward"] = asdict(rewards.multi_preset("safe_progress"))
    assert config_from_record(solo).multi_reward.progress == 1
    with pytest.raises(ValueError, match="stationary"):
        rewards.multi_preset("safe_progress", ranking=0.04)


def test_reward_sweep_budget_and_all_trial_arguments_are_valid():
    sweep = yaml.safe_load((RL_DIR / "sweeps/multi_reward.yaml").read_text())
    plan = sweep["parameters"]
    base = {k: v["value"] for k, v in plan.items() if "value" in v}
    ramps = plan["opponent_input_ramp_iterations"]["values"]
    assert len(plan["experiment"]["values"]) * len(ramps) == sweep["run_cap"] == 18
    assert sweep["method"] == "grid" and base["sweep_trial_count"] == 18
    assert ramps == [128, 512, 1536]
    size = base["batch_size"] * base["unroll_length"] * base["num_minibatches"]
    assert size == 262144
    assert base["batch_size"] * base["num_minibatches"] % base["num_envs"] == 0
    assert base["multi_steps"] // size == 6144
    assert (
        base["multi_steps"] // size * base["num_minibatches"] * base["num_updates_per_batch"]
        == 98304
    )
    assert base["multi_steps"] % (size * base["snapshot_interval"]) == 0
    assert base.get("checkpoint_every_iterations") is None
    assert base["final_eval_opponents"] == "fixed"
    assert base["multi_sim_to_real"] == "realistic_mix"
    assert base["multi_sim_to_real_nominal_prob"] == 0.10
    allowed = set(inspect.signature(train).parameters)
    combinations = set()
    for item in plan["experiment"]["values"]:
        for ramp in ramps:
            args = {
                **base,
                **{k: v for k, v in item.items() if k != "name"},
                "opponent_input_ramp_iterations": ramp,
            }
            assert set(args) - allowed <= {"upload_checkpoint", "sweep_trial_count"}
            reward = rewards.multi_preset(
                args["multi_reward"], **args.get("multi_reward_overrides", {})
            )
            assert args["start_params"] == args["solo_checkpoint"]
            assert "/league_pool/weights/lstm/solo/real/" in args["start_params"]
            assert args["start_stage"] == args["end_stage"] == "multi"
            combinations.add((args["start_params"], reward.mode, reward.lead_bonus, ramp))
    assert len(combinations) == 18


def test_competition_score_qualifies_completion_before_optimizing_wins():
    assert competition_score(0.8, 0.5, 0.1, 15) < competition_score(0.79, 1, 0, 10)
    assert competition_score(0.95, 0.8, 0.01, 15) < competition_score(0.95, 0.5, 0.01, 14)
