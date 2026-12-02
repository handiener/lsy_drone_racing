"""Real Crazyflow continuation, saved profiles, and two-drone masked reset smoke tests."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from brax.training.acme import running_statistics, specs

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import DEFAULT_CONFIG, EnvConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import DEFAULT_CONFIG as MULTI_CONFIG
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import SimToRealConfig
from lsy_drone_racing.control.rl_race_multi.evaluation import evaluate
from lsy_drone_racing.control.rl_race_multi.league import League
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
from lsy_drone_racing.control.rl_race_multi.train import RL_DIR, train
from lsy_drone_racing.envs.race_core import build_action_space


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
            run_name="mixed",
            output_root=str(tmp_path),
            device="cpu",
            finetune_iterations=2,
            checkpoint_every_iterations=1,
            warmup_iterations=1,
            final_eval_episodes=2,
            final_eval_seeds=(610001,),
            final_eval_batch_size=2,
            sim_to_real="realistic_mix",
            sim_to_real_nominal_prob=0.5,
            num_eval_envs=2,
        )
    )
    model = checkpoint.load(run / "checkpoints/race_final.pkl")
    assert model["steps"] == 108
    assert model["network"] == network.metadata()
    assert model["env"]["reference_path"] == "dynamic"
    assert model["env"]["sim_to_real"] == asdict(
        SimToRealConfig("realistic_mix", 0.5, 18.0, nominal_decay_steps=3, nominal_final_prob=0.25)
    )
    assert model["env"]["reward"] == asdict(cfg.reward)
    assert model["metadata"]["settings"]["reset_critic"] is False
    assert (run / "checkpoints/race_step_000000000004.pkl").is_file()
    assert (run / "checkpoints/race_step_000000000008.pkl").is_file()
    assert (run / "exported/policy.msgpack").is_file()
    assert (run / "solo_track.toml").read_bytes() == DEFAULT_CONFIG.read_bytes()
    assert path.read_bytes() == original
    for label, preset, probability in [
        ("final", "realistic_mix", 0),
        ("nominal", "none", 0),
        ("perturbed", "realistic_mix", 0),
    ]:
        report = json.loads((run / f"{label}_evaluation.json").read_text())
        assert report["episodes"] == 2
        expected = SimToRealConfig(
            "realistic_mix", 0.5, 18.0, nominal_decay_steps=3, nominal_final_prob=0.25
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
        assert env.cfg.sim_to_real == SimToRealConfig("realistic_mix", nominal_prob=0.25)
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(6), 2))
        profile = state.info["sim_to_real"]
        assert profile["cap"].shape == (2, 2)
        np.testing.assert_allclose(
            state.pipeline_state.sim_data.controls.force_torque.params["thrust_max"][..., 0],
            profile["cap"] / 4,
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
        for name in ("cap", "rate", "delay", "tau"):
            np.testing.assert_array_equal(after.info["sim_to_real"][name][1], profile[name][1])
        np.testing.assert_allclose(
            after.info["sim_to_real"]["history"][1, :, 1:], profile["history"][1, :, :-1]
        )
        assert np.isfinite(after.obs).all() and np.isfinite(after.info["opponent_obs"]).all()
    finally:
        env.close()


@pytest.mark.integration
def test_reference_profile_changes_both_drone_rotor_dynamics_and_caps():
    cfg = EnvConfig(sim_to_real=SimToRealConfig("reference", 0))
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    env = MultiRaceEnv(2, cfg, SimpleNamespace(action=asdict(action)), None, device="cpu")
    try:
        from lsy_drone_racing.envs.race_core import obs

        data = env._template
        profile = env._s2r.update(None, obs(data), jnp.ones(2, bool), jax.random.PRNGKey(0))
        once = env._s2r.apply(data, profile)
        twice = env._s2r.apply(once, profile)
        np.testing.assert_allclose(
            once.sim_data.params.rotor_dyn_coef,
            np.broadcast_to(env._s2r.rotor_base * 0.8, (2, 2, 1, 4)),
        )
        np.testing.assert_array_equal(
            once.sim_data.params.rotor_dyn_coef, twice.sim_data.params.rotor_dyn_coef
        )
        np.testing.assert_allclose(once.sim_data.controls.force_torque.params["thrust_max"], 0.175)
        np.testing.assert_array_equal(profile["delay"], 2)
    finally:
        env.close()
