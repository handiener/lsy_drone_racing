"""Real Crazyflow continuation, saved profiles, and two-drone masked reset smoke tests."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from brax.training.acme import running_statistics, specs
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import DEFAULT_CONFIG, EnvConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import DEFAULT_CONFIG as MULTI_CONFIG
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import SimToRealConfig
from lsy_drone_racing.control.rl_race_multi.evaluation import evaluate
from lsy_drone_racing.control.rl_race_multi.league import League
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
from lsy_drone_racing.control.rl_race_multi.train import RL_DIR, train
from lsy_drone_racing.envs.race_core import EnvData, build_action_space


@pytest.mark.integration
@pytest.mark.parametrize("family", ["mlp", "lstm", "multi"])
def test_training_gate_padding_terminates_near_frame_without_gate_credit(family: str):
    if family == "mlp":
        from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig as MLPConfig
        from lsy_drone_racing.control.rl_race.env_wrapper.env import RaceEnv as MLPEnv
        from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import (
            SimToRealConfig as MLPProfile,
        )

        profile = MLPProfile("legacy_v7", 1.0, gate_margin=0.015)
        training = MLPEnv(2, MLPConfig(sim_to_real=profile), device="cpu")
        evaluation = MLPEnv(2, MLPConfig(sim_to_real=profile.for_evaluation()), device="cpu")
    elif family == "lstm":
        from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import RaceEnv

        profile = SimToRealConfig("legacy_v7", 1.0, gate_margin=0.015)
        training = RaceEnv(2, EnvConfig(sim_to_real=profile), device="cpu")
        evaluation = RaceEnv(2, EnvConfig(sim_to_real=profile.for_evaluation()), device="cpu")
    else:
        profile = SimToRealConfig("legacy_v7", 1.0, gate_margin=0.015)
        cfg = EnvConfig(sim_to_real=profile)
        space = build_action_space("attitude", "cf21B_500", "first_principles")
        action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
        league = SimpleNamespace(action=asdict(action))
        training = MultiRaceEnv(2, cfg, league, None, device="cpu")
        evaluation = MultiRaceEnv(
            2, replace(cfg, sim_to_real=profile.for_evaluation()), league, None, device="cpu"
        )

    def cross(env: Any) -> EnvData:
        data, _ = env._core._reset(env._template, seed=7)
        gate, direction = int(data.gate_sequence[0]), int(data.gate_sequence_direction[0])
        gate_quat = data.gates_quat[:, gate]
        gate_rotation = Rotation.from_quat(np.asarray(gate_quat))
        offsets = gate_rotation.apply([[-0.02 * direction, 0.125, 0], [-0.02 * direction, 0, 0]])
        position = data.gates_pos[:, gate] + offsets
        velocity = gate_rotation.apply([3 * direction, 0, 0])
        sd = data.sim_data
        states = sd.states.replace(
            pos=sd.states.pos.at[:, 0].set(position),
            vel=sd.states.vel.at[:, 0].set(velocity),
            quat=sd.states.quat.at[:, 0].set(gate_quat),
            ang_vel=jnp.zeros_like(sd.states.ang_vel),
        )
        data = data.replace(sim_data=sd.replace(states=states), last_drone_pos=states.pos)
        commands = jnp.zeros((*states.pos.shape[:2], 4)).at[..., 3].set(0.43)
        commands = commands.at[:, 0, 2].set(gate_rotation.as_euler("xyz")[:, 2])
        if family == "multi":
            return env._physics(data, commands)[0]
        return env._core._step(data, commands)[0]

    try:
        train_state, eval_state = cross(training), cross(evaluation)
        np.testing.assert_array_equal(train_state.disabled_drones[:, 0], [True, False])
        np.testing.assert_array_equal(eval_state.disabled_drones[:, 0], [False, False])
        np.testing.assert_array_equal(train_state.n_gates_passed[:, 0], [0, 1])
        np.testing.assert_array_equal(eval_state.n_gates_passed[:, 0], [1, 1])
    finally:
        training._core.close()
        evaluation._core.close()


@pytest.mark.integration
def test_selected_solo_mixed_continuation_and_both_multi_drones(tmp_path: Path):
    network = NetworkConfig((16,), (16,), hidden_size=8)
    nets = network.factory()(57, 4)
    params = (
        running_statistics.init_state(specs.Array((57,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    cfg = EnvConfig(hidden_size=8, reference_path="dynamic", max_episode_steps=3)
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    cfg = replace(cfg, action=action)
    source = tmp_path / "source"
    path = source / "checkpoints/race_final.pkl"
    settings = yaml.safe_load((RL_DIR / "configs/smoke.yaml").read_text())
    settings.update(solo_config="/old/missing.toml", multi_config="/old/missing_multi.toml")
    checkpoint.save(
        params,
        path,
        network=network.metadata(),
        env=asdict(cfg),
        stage="race",
        steps=100,
        metadata=dict(settings=settings),
    )
    for config, name in [(DEFAULT_CONFIG, "solo_track.toml"), (MULTI_CONFIG, "multi_track.toml")]:
        shutil.copy2(config, source / name)
    original = path.read_bytes()
    run = Path(
        train(
            finetune_source=str(source),
            finetune_profiles="default",
            run_name="mixed",
            output_root=str(tmp_path),
            device="cpu",
            finetune_iterations=2,
            checkpoint_every_iterations=1,
            warmup_iterations=1,
            final_eval_episodes=2,
            final_eval_seeds=(610001,),
            final_eval_batch_size=2,
            sim_to_real="legacy_v7",
            sim_to_real_nominal_prob=0.5,
            sim_to_real_nominal_decay_fraction=0.75,
            sim_to_real_nominal_final_prob=0.10,
            sim_to_real_inference_delay_ms=18.0,
            num_eval_envs=2,
        )
    )
    model = checkpoint.load(run / "checkpoints/race_final.pkl")
    assert model["steps"] == 108
    assert model["network"] == network.metadata()
    assert model["env"]["reference_path"] == "dynamic"
    assert model["env"]["sim_to_real"] == asdict(
        SimToRealConfig(
            "legacy_v7",
            0.5,
            18.0,
            nominal_decay_steps=3,
            nominal_final_prob=0.10,
            gate_margin=0.015,
        )
    )
    assert model["env"]["reward"] == asdict(replace(cfg.reward, time=0.5 * cfg.reward.time))
    assert model["metadata"]["settings"]["reset_critic"] is False
    assert (run / "checkpoints/race_step_000000000004.pkl").is_file()
    assert (run / "checkpoints/race_step_000000000008.pkl").is_file()
    assert (run / "exported/policy.msgpack").is_file()
    assert (run / "solo_track.toml").read_bytes() == DEFAULT_CONFIG.read_bytes()
    assert path.read_bytes() == original
    for label, preset, probability in [
        ("final", "legacy_v7", 0),
        ("nominal", "none", 0),
        ("perturbed", "legacy_v7", 0),
    ]:
        report = json.loads((run / f"{label}_evaluation.json").read_text())
        assert report["episodes"] == 2
        expected = SimToRealConfig(
            "legacy_v7", 0.5, 18.0, nominal_decay_steps=3, nominal_final_prob=0.10
        ).for_evaluation(preset, probability)
        assert report["sim_to_real"] == json.loads(json.dumps(asdict(expected)))
    evaluate(
        str(run),
        stage="race",
        episodes=2,
        seeds=(610001,),
        batch_size=2,
        device="cpu",
        checkpoint_label="step_000000000004",
        sim_to_real="none",
        report_name="middle",
    )

    manual_weights = tmp_path / "manual_weights"
    manual_weights.mkdir()
    pool = League(
        str(path),
        model["network"],
        model["env"]["action"],
        tmp_path / "pool",
        capacity=3,
        weights_dir=str(manual_weights),
    )
    # Default Multi construction installs mixed even without a train() caller.
    env = MultiRaceEnv(2, cfg, pool, nets, device="cpu", fixed_opponent=0)
    try:
        assert env.cfg.sim_to_real == SimToRealConfig("legacy_v7", nominal_prob=0.10)
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(6), 2))
        profile = state.info["sim_to_real"]
        assert profile["voltage"].shape == (2, 2)
        np.testing.assert_allclose(
            state.pipeline_state.sim_data.controls.force_torque.params["thrust_max"][..., 0], 0.2
        )
        synthetic = dict(profile, omega=jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]] * 2))
        ego, opponent = env._features(
            state.pipeline_state, state.info["previous_action"], jnp.array([True, False]), synthetic
        )
        np.testing.assert_array_equal(ego[:, 15:18], synthetic["omega"][:, 0])
        np.testing.assert_array_equal(opponent[:, 15:18], synthetic["omega"][:, 1])
        np.testing.assert_array_equal(opponent[0, 49:], 0)
        data = state.pipeline_state.replace(steps=jnp.array([cfg.max_episode_steps - 1, 0]))
        state = state.replace(pipeline_state=data)
        after = jax.jit(env.step)(state, jnp.zeros((2, 4)))
        np.testing.assert_array_equal(after.done, [1, 0])
        for name in ("voltage", "rate", "tau", "resistance"):
            np.testing.assert_array_equal(after.info["sim_to_real"][name][1], profile[name][1])
        np.testing.assert_allclose(after.info["sim_to_real"]["age"][1], 0.02)
        assert np.isfinite(after.obs).all() and np.isfinite(after.info["opponent_obs"]).all()
    finally:
        env.close()


@pytest.mark.integration
def test_current_profile_updates_both_drones_without_compounding():
    cfg = EnvConfig(sim_to_real=SimToRealConfig("legacy_v7", 0))
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    env = MultiRaceEnv(2, cfg, SimpleNamespace(action=asdict(action)), None, device="cpu")
    try:
        from lsy_drone_racing.envs.race_core import obs

        data = env._template
        profile = env._s2r.update(None, obs(data), jnp.ones(2, bool), jax.random.PRNGKey(0))
        once = env._s2r.apply(data, profile)
        twice = env._s2r.apply(once, profile)
        assert profile["voltage"].shape == (2, 2)
        assert np.all(np.asarray(profile["voltage"]) >= 3.61)
        assert np.all(np.asarray(profile["voltage"]) <= 4.13)
        np.testing.assert_array_equal(
            once.sim_data.params.rotor_dyn_coef, twice.sim_data.params.rotor_dyn_coef
        )
        np.testing.assert_array_equal(once.sim_data.params.mass, twice.sim_data.params.mass)
        np.testing.assert_array_equal(once.sim_data.params.J, twice.sim_data.params.J)
        assert np.all(np.asarray(once.sim_data.params.mass) >= 0.0434)
        np.testing.assert_allclose(once.sim_data.controls.force_torque.params["thrust_max"], 0.2)
        np.testing.assert_array_equal(profile["inference_ticks"], 9)
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize("preset", ["none", "legacy_v7"])
def test_default_multi_downwash_affects_the_lower_drone_in_either_role(preset: str):
    cfg = EnvConfig(sim_to_real=SimToRealConfig(preset, nominal_prob=0))
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    league = SimpleNamespace(action=asdict(action))
    enabled = MultiRaceEnv(3, cfg, league, None, device="cpu")
    disabled = MultiRaceEnv(3, replace(cfg, multi_downwash=False), league, None, device="cpu")

    def velocities(env: MultiRaceEnv) -> np.ndarray:
        from lsy_drone_racing.envs.race_core import obs

        data, _ = env._core._reset(env._template, seed=7)
        sd = data.sim_data
        upper = [0.0, -0.5, 1.5]
        lower = [0.06, -0.5, 0.9]
        pos = jnp.array([[upper, lower], [lower, upper], [upper, lower]])
        states = sd.states.replace(
            pos=pos,
            quat=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), sd.states.quat.shape),
            vel=jnp.zeros_like(sd.states.vel),
            ang_vel=jnp.zeros_like(sd.states.ang_vel),
            rotor_vel=jnp.full_like(sd.states.rotor_vel, 18000),
        )
        data = data.replace(
            sim_data=sd.replace(states=states),
            last_drone_pos=pos,
            n_gates_passed=data.n_gates_passed.at[2, 0].set(env.n_seq),
        )
        if env._s2r is not None:
            profile = env._s2r.update(None, obs(data), jnp.ones(3, bool), jax.random.PRNGKey(0))
            data = env._s2r.apply(data, profile)
        commands = jnp.zeros((3, 2, 4)).at[..., 3].set(0.43)
        after, contacts, _ = env._physics(data, commands)
        assert not contacts.any()
        assert set(after.sim_data.plugins) == set(data.sim_data.plugins)
        return np.asarray(after.sim_data.states.vel)

    try:
        delta = velocities(enabled) - velocities(disabled)
        assert delta[0, 1, 2] < -1e-3
        assert delta[1, 0, 2] < -1e-3
        np.testing.assert_allclose(delta[[0, 1], [0, 1]], 0, atol=1e-7)
        np.testing.assert_allclose(delta[2, 1], 0, atol=1e-7)
    finally:
        enabled.close()
        disabled.close()
