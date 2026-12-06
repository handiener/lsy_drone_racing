"""Small real-Crazyflow recurrent train/export/official-controller smoke tests.

Thresholds are zero solely to exercise stage transitions, not demonstrate skill.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.controller import network_from_metadata
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import (
    MIN_START_DISTANCE_M,
    MultiRaceEnv,
)
from lsy_drone_racing.control.rl_race_multi.env_wrapper.observations import ObsConfig, encode
from lsy_drone_racing.control.rl_race_multi.evaluation import config_from_record
from lsy_drone_racing.control.rl_race_multi.export import export
from lsy_drone_racing.control.rl_race_multi.league import League
from lsy_drone_racing.control.rl_race_multi.network import zeros
from lsy_drone_racing.control.rl_race_multi.train import RL_DIR, train
from lsy_drone_racing.envs.race_core import build_action_space
from lsy_drone_racing.utils import load_config, load_controller


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("recurrent_e2e")
    weights = root / "empty_fixed_weights"
    weights.mkdir()
    run = train(
        config_file=str(RL_DIR / "configs/smoke.yaml"),
        output_root=str(root),
        device="cpu",
        league_weights=str(weights),
    )
    return Path(run)


@pytest.mark.integration
@pytest.mark.parametrize("swap_starts", [False, True])
def test_random_start_pairs_stay_in_shared_zone_and_preserve_active_worlds(
    swap_starts: bool,
) -> None:
    cfg = EnvConfig()
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = replace(cfg.action, thrust_min=float(space.low[3]), thrust_max=float(space.high[3]))
    pool = SimpleNamespace(action=asdict(action))
    env = MultiRaceEnv(16, cfg, pool, None, device="cpu", swap_starts=swap_starts)
    try:
        reset = jax.jit(env._reset_worlds)
        contacts = jax.jit(env._core.build_contact_check_fn())
        initial = env._template
        mask = jnp.ones(16, bool)
        data = reset(initial, mask, jax.random.key(0))
        repeated = reset(initial, mask, jax.random.key(0))
        np.testing.assert_array_equal(data.sim_data.states.pos, repeated.sim_data.states.pos)
        samples = []
        for i in range(8):
            data = reset(data, mask, jax.random.key(i + 1))
            pos = np.asarray(data.sim_data.states.pos)
            assert (pos >= np.array([0.37, -1.13, 0]) - 1e-6).all()
            assert (pos <= np.array([0.63, -0.87, 0.02]) + 1e-6).all()
            distance = np.linalg.norm(pos[:, 0, :2] - pos[:, 1, :2], axis=-1)
            assert (distance >= MIN_START_DISTANCE_M - 1e-6).all()
            assert not np.asarray(contacts(data)).any()
            np.testing.assert_allclose(pos, data.takeoff_pos)
            np.testing.assert_allclose(pos, data.last_drone_pos)
            samples.append(pos)
        samples = np.concatenate(samples)
        # Each agent reaches both sides of both axes, including the added outer strip.
        for agent in range(2):
            assert samples[:, agent, 0].min() < 0.39
            assert samples[:, agent, 0].max() > 0.61
            assert samples[:, agent, 1].min() < -1.11
            assert samples[:, agent, 1].max() > -0.89
        mask = jnp.arange(16) % 2 == 0
        # Even an invalid pair in an active world must not be relocated by another world's reset.
        pos = data.sim_data.states.pos.at[1, 1].set(data.sim_data.states.pos[1, 0])
        data = data.replace(
            sim_data=data.sim_data.replace(states=data.sim_data.states.replace(pos=pos))
        )
        after = reset(data, mask, jax.random.key(100))
        for name in ("pos", "vel", "quat", "ang_vel"):
            np.testing.assert_array_equal(
                np.asarray(getattr(after.sim_data.states, name))[~np.asarray(mask)],
                np.asarray(getattr(data.sim_data.states, name))[~np.asarray(mask)],
            )
    finally:
        env.close()


@pytest.mark.integration
def test_real_three_stage_smoke_and_league_snapshots(trained):
    stages = json.loads((trained / "stages.json").read_text())
    assert [s["stage"] for s in stages] == ["pretrain", "race", "multi"]
    assert stages[0]["switched_on_success"] and stages[1]["switched_on_success"]
    solo = checkpoint.load(trained / "checkpoints/race_final.pkl")
    multi = checkpoint.load(trained / "checkpoints/multi_final.pkl")
    assert solo["network"] == multi["network"]
    assert solo["env"]["multi_reward"] is None
    assert multi["env"]["multi_reward"]["mode"] == "competitive_sparse"
    assert multi["metadata"]["settings"]["multi_initial_std"] == 0.25
    schedule = multi["metadata"]["opponent_input_schedule"]
    assert schedule == dict(ramp_iterations=512, actor_iterations=2, gain=2 / 512)
    assert multi["league"]["solo_fraction"] >= 0.25
    assert len(multi["league"]["entries"]) >= 2
    assert multi["resume"].startswith("Weights/normalizer restored")
    assert "optimizer" not in multi
    report = json.loads((trained / "final_evaluation.json").read_text())
    assert report["stage"] == "multi" and report["rules"] == "official_full_race"
    assert report["multi_downwash"] is True
    assert report["episodes"] >= 2
    assert "win_rate_vs_frozen_solo" in report and "win_rate_vs_historical" in report
    # Frozen solo opponent remains byte-identical after league PPO and snapshots.
    assert multi["league"]["entries"][0]["checkpoint"] == str(
        trained / "checkpoints/race_final.pkl"
    )


@pytest.mark.integration
@pytest.mark.parametrize("saved_schedule", [False, True])
def test_multi_resume_does_not_reset_learned_opponent_inputs(trained, saved_schedule):
    model = checkpoint.load(trained / "checkpoints/multi_final.pkl")
    actor = jax.tree.map(jnp.asarray, model["params"][1])
    for gate in ("ii", "if", "ig", "io"):
        actor["params"]["lstm"][gate]["kernel"] = (
            actor["params"]["lstm"][gate]["kernel"].at[49:57].set(0.123)
        )
    params = model["params"][0], actor, model["params"][2]
    source = trained / f"resume_source_{saved_schedule}.pkl"
    checkpoint.save(
        params,
        source,
        network=model["network"],
        env=model["env"],
        stage="multi",
        steps=model["steps"],
        league=model["league"],
        metadata=model["metadata"] if saved_schedule else None,
    )
    run = Path(
        train(
            config_file=str(RL_DIR / "configs/smoke.yaml"),
            output_root=str(trained.parent),
            run_name=f"multi_resume_inputs_{saved_schedule}",
            device="cpu",
            start_stage="multi",
            start_params=str(source),
            solo_checkpoint=str(trained / "checkpoints/race_final.pkl"),
            learning_rate=0.0,
            policy_lr_after_switch=0.0,
            reset_critic=False,
            critic_only_iterations=1,
            opponent_input_ramp_iterations=128,
        )
    )
    result = checkpoint.load(run / "checkpoints/multi_final.pkl")
    progress = result["metadata"]["opponent_input_schedule"]
    if saved_schedule:
        assert progress == dict(ramp_iterations=512, actor_iterations=3, gain=3 / 512)
        initial = checkpoint.load(run / "league/iteration_00000001.pkl")
        assert initial["metadata"]["opponent_input_schedule"]["gain"] == 2 / 512
    else:
        assert progress["gain"] == 1
    for (path, expected), actual in zip(
        jax.tree_util.tree_flatten_with_path(actor)[0],
        jax.tree.leaves(result["params"][1]),
        strict=True,
    ):
        if getattr(path[-2], "key", None) == "output":
            expected, actual = expected[..., :4], actual[..., :4]
        np.testing.assert_array_equal(actual, expected)
    nets = network_from_metadata(result["network"]).factory()(57, 4)
    _, logits = nets.policy_network.apply(
        result["params"][0], result["params"][1], jnp.ones((2, 57)), zeros((2,), 8)
    )
    np.testing.assert_allclose(
        nets.parametric_action_distribution.create_dist(logits).scale, 0.25, atol=1e-7
    )


@pytest.mark.integration
def test_runtime_evaluation_opponent_reuses_trace_and_stays_fixed_after_reset(trained):
    model = checkpoint.load(trained / "checkpoints/multi_final.pkl")
    cfg = config_from_record(model["env"])
    pool = League(
        str(trained / "checkpoints/race_final.pkl"),
        model["network"],
        model["env"]["action"],
        trained / "runtime_pool",
        capacity=3,
        manifest=str(trained / "league/manifest.json"),
    )
    nets = network_from_metadata(model["network"]).factory()(57, 4)
    env = MultiRaceEnv(2, cfg, pool, nets, trained / "multi_track.toml", device="cpu")
    traces = []

    def reset(key, index):
        traces.append(1)
        return env.reset(jax.random.split(key, 2), fixed_opponent=index)

    reset = jax.jit(reset)
    step = jax.jit(env.step)
    try:
        for index in [0, 1]:
            state = reset(jax.random.PRNGKey(3), jnp.array(index, jnp.int32))
            np.testing.assert_array_equal(state.info["opponent_index"], index)
            state = state.replace(
                pipeline_state=state.pipeline_state.replace(
                    steps=jnp.full((2,), cfg.max_episode_steps - 1)
                )
            )
            after = step(state, jnp.zeros((2, 4)))
            np.testing.assert_array_equal(after.done, 1)
            np.testing.assert_array_equal(after.info["opponent_index"], index)
        assert len(traces) == 1
    finally:
        env.close()


@pytest.mark.integration
def test_export_recurrent_controller_matches_actor_and_100hz_holds(trained):
    destination = Path(export(str(trained), stage="multi"))
    model = checkpoint.load(trained / "checkpoints/multi_final.pkl")
    nets = network_from_metadata(model["network"]).factory()(57, 4)
    cfg = load_config(trained / "multi_track.toml")
    cfg.controller = [dict(file="rl_race_multi_controller.py", model_dir=str(destination))] * 2
    cfg.env.freq = 100
    env_cfg = config_from_record(model["env"])
    pool = League(
        str(trained / "checkpoints/race_final.pkl"),
        model["network"],
        model["env"]["action"],
        trained / "test_pool",
        capacity=3,
    )
    env = MultiRaceEnv(
        2, env_cfg, pool, nets, str(trained / "multi_track.toml"), device="cpu", swap_starts=False
    )
    try:
        state = env.reset(jax.random.split(jax.random.PRNGKey(1), 2))
        from lsy_drone_racing.envs.race_core import obs as raw_obs

        raw = {k: np.asarray(v[0]) for k, v in raw_obs(state.pipeline_state).items()}
        ctrl_class = load_controller(
            Path(__file__).parents[2] / "lsy_drone_racing/control/rl_race_multi_controller.py"
        )
        controller = ctrl_class(raw, dict(rank=1), cfg)
        command = controller.compute_control(raw, dict(rank=1))
        hidden = jax.tree.map(np.asarray, controller._carry)
        held = controller.compute_control(raw, dict(rank=1))
        np.testing.assert_allclose(command, held)
        for a, b in zip(jax.tree.leaves(hidden), jax.tree.leaves(controller._carry)):
            np.testing.assert_array_equal(a, b)
        ego = {k: jnp.asarray(v[1])[None] for k, v in raw.items()}
        opp = {k: jnp.asarray(v[0])[None] for k, v in raw.items()}
        features = encode(ego, jnp.zeros((1, 4)), ObsConfig(), opp, jnp.array([True]))
        effective = checkpoint.inference_params(model)
        expected_carry, logits = nets.policy_network.apply(
            effective[0], effective[1], features, zeros((1,), 8)
        )
        from lsy_drone_racing.control.rl_race_multi.env_wrapper.actions import (
            ActionConfig,
            to_command,
        )

        expected = to_command(jnp.tanh(logits[..., :4]), ActionConfig(**model["env"]["action"]))
        np.testing.assert_allclose(command, expected[0], atol=1e-6)
        for a, b in zip(jax.tree.leaves(expected_carry), jax.tree.leaves(hidden)):
            np.testing.assert_allclose(a, b, atol=1e-6)
        controller.episode_reset()
        for leaf in jax.tree.leaves(controller._carry):
            np.testing.assert_array_equal(leaf, 0)
        # Joint action reaches two drone states in ONE simulator world.
        previous = np.asarray(state.pipeline_state.sim_data.states.pos)
        next_state = env.step(state, jnp.zeros((2, 4)))
        assert next_state.pipeline_state.sim_data.states.pos.shape == (2, 2, 3)
        assert np.isfinite(next_state.obs).all()
        assert np.any(previous != np.asarray(next_state.pipeline_state.sim_data.states.pos))
    finally:
        env.close()


@pytest.mark.integration
def test_real_collision_and_training_vs_official_world_termination(trained):
    from lsy_drone_racing.control.rl_race_multi.network import make_inference_fn
    from lsy_drone_racing.control.rl_race_multi.recurrent import generate_unroll

    model = checkpoint.load(trained / "checkpoints/multi_final.pkl")
    cfg = config_from_record(model["env"])
    nets = network_from_metadata(model["network"]).factory()(57, 4)
    pool = League(
        str(trained / "checkpoints/race_final.pkl"),
        model["network"],
        model["env"]["action"],
        trained / "collision_pool",
        capacity=3,
    )
    frozen_bytes = (trained / "checkpoints/race_final.pkl").read_bytes()

    def relocate(state, positions):
        data = state.pipeline_state
        states = data.sim_data.states.replace(
            pos=jnp.broadcast_to(jnp.array(positions), (2, 2, 3)), vel=jnp.zeros((2, 2, 3))
        )
        data = data.replace(
            sim_data=data.sim_data.replace(
                states=states, core=data.sim_data.core.replace(mjx_synced=False)
            )
        )
        return state.replace(pipeline_state=data)

    for official in (False, True):
        env = MultiRaceEnv(
            2,
            cfg,
            pool,
            nets,
            str(trained / "multi_track.toml"),
            device="cpu",
            swap_starts=False,
            full_race=official,
            fixed_opponent=0,
        )
        try:
            state = env.reset(jax.random.split(jax.random.PRNGKey(4), 2))
            # An opponent alone exceeds upper bounds. This is not a learner victory.
            state = relocate(state, [[0.0, 0.0, 0.8], [4.0, 0.0, 0.8]])
            result = env.step(state, jnp.zeros((2, 4)))
            np.testing.assert_array_equal(result.metrics["opponent_crashed"], 1)
            np.testing.assert_array_equal(result.metrics["win"], 0)
            np.testing.assert_array_equal(result.done, 0)
            for leaf in jax.tree.leaves(result.info["opponent_carry"]):
                np.testing.assert_array_equal(leaf, 0)
            np.testing.assert_array_equal(result.obs[:, -1], 0)
            terminal = env.step(result, jnp.zeros((2, 4)))
            np.testing.assert_array_equal(terminal.done, 1)
            np.testing.assert_array_equal(terminal.metrics["draw"], 1)
            np.testing.assert_array_equal(terminal.info["truncation"], 0)
            if not official:
                # Real inter-agent contact: both drones at the same airborne position.
                state = env.reset(jax.random.split(jax.random.PRNGKey(6), 2))
                state = relocate(state, [[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
                nonzero = jax.tree.map(lambda x: jnp.ones_like(x), state.info["recurrent"])
                state = state.replace(info=dict(state.info, recurrent=nonzero))
                policy = make_inference_fn(nets)(model["params"])
                after, data = generate_unroll(
                    env, state, policy, jax.random.PRNGKey(7), 1, ("truncation",)
                )
                np.testing.assert_array_equal(after.metrics["collision"], 1)
                np.testing.assert_array_equal(after.metrics["crashed"], 1)
                np.testing.assert_array_equal(after.metrics["opponent_crashed"], 1)
                np.testing.assert_array_equal(after.metrics["draw"], 1)
                np.testing.assert_array_equal(data.discount, 0)
                for leaf in jax.tree.leaves(after.info["recurrent"]):
                    np.testing.assert_array_equal(leaf, 0)
                np.testing.assert_allclose(
                    after.metrics["r_crash"] + after.metrics["r_inter_collision"],
                    -cfg.multi_reward.inter_collision,
                )
                assert np.isfinite(after.obs).all()
        finally:
            env.close()
    assert (trained / "checkpoints/race_final.pkl").read_bytes() == frozen_bytes
