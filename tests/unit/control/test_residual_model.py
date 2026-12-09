"""Physical, recurrent-state, dataset and checkpoint contracts for the new residual."""

import importlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.sim import Sim
from crazyflow.sim.functional import attitude_control

PREFIX = "lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper"
model = importlib.import_module(PREFIX + ".model")
runtime = importlib.import_module(PREFIX + ".runtime")


def checkpoint(path: Any, *, bias: Any = None, io: Any = None, num_layers: int = 1) -> Any:
    """Create an explicitly untrained checkpoint fixture."""
    cfg = model.ModelConfig(hidden_size=8, num_layers=num_layers)
    p = model.initialize(cfg, jax.random.PRNGKey(1))
    if bias is not None:
        p["head_bias"] = jnp.asarray(bias)
    model.save_checkpoint(
        path,
        p,
        jnp.zeros(20),
        jnp.ones(20),
        cfg,
        dict(trained=False, test_fixture=True, io=io or {}),
    )
    return p, cfg


def flying(sd: Any) -> Any:
    """Place a simulator fixture in free flight with running rotors."""
    return sd.replace(
        states=sd.states.replace(
            pos=jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), sd.states.pos.shape),
            rotor_vel=jnp.full_like(sd.states.rotor_vel, 14500.0),
        )
    )


@pytest.mark.parametrize("num_layers", [1, 2])
def test_zero_residual_preserves_original_physics_and_stages(num_layers: int) -> None:
    args = dict(
        n_worlds=2,
        n_drones=1,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
        rng_key=1,
    )
    base, learned = Sim(**args), Sim(**args)
    cfg = model.ModelConfig(8, num_layers=num_layers)
    p = model.initialize(cfg, jax.random.PRNGKey(2))
    originals = dict(learned.step_pipeline)
    runtime.install(
        learned, p, jnp.zeros(20), jnp.ones(20), cfg, 0.0, jnp.array([50.0] * 3 + [1500.0] * 3)
    )
    for name in (
        "attitude_controller",
        "force_torque_controller",
        "integration",
        "clip_rotor_vel_cmd",
    ):
        assert learned.step_pipeline[name] is originals[name]
    a, b = flying(base.data), flying(learned.data)
    step_a, step_b = (
        jax.jit(base.build_step_fn(), static_argnums=1),
        jax.jit(learned.build_step_fn(), static_argnums=1),
    )
    u = jnp.broadcast_to(jnp.array([0.1, -0.05, 0.2, 0.48]), (2, 1, 4))
    for _ in range(3):
        a = step_a(attitude_control(a, u), 10)
        b = step_b(attitude_control(b, u), 10)
        for name in ("pos", "quat", "vel", "ang_vel", "rotor_vel", "force", "torque"):
            np.testing.assert_allclose(
                getattr(a.states, name), getattr(b.states, name), atol=2e-6, rtol=2e-6
            )
        for name in ("mass", "J", "rotor_dyn_coef", "rpm2thrust"):
            np.testing.assert_array_equal(getattr(a.params, name), getattr(b.params, name))
    base.close()
    learned.close()


def test_fitting_and_runtime_apply_the_same_body_acceleration() -> None:
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.physics import (
        CrazyflowTransitions,
    )

    physics = CrazyflowTransitions(1)
    sim = Sim(
        n_worlds=1,
        n_drones=1,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
        rng_key=22,
    )
    cfg = model.ModelConfig(8)
    p = model.initialize(cfg, jax.random.PRNGKey(1))
    correction = jnp.array([1.0, -0.7, 0.4, 4.0, -3.0, 2.0])
    p["head_bias"] = correction
    runtime.install(
        sim,
        p,
        jnp.zeros(20),
        jnp.ones(20),
        cfg,
        0.0,
        jnp.array([50.0] * 3 + [1500.0] * 3),
        warmup_steps=0,  # Isolate the learned mean from PPO rollout startup handling.
    )
    u = jnp.array([0.1, -0.05, 0.2, 0.48])
    a = flying(physics.sim.data)
    b = flying(sim.data)
    a = jax.jit(physics.step)(a, jnp.broadcast_to(u, (1, 10, 4)), correction[None])
    b = jax.jit(sim.build_step_fn(), static_argnums=1)(attitude_control(b, u[None, None]), 10)
    for name in ("pos", "quat", "vel", "ang_vel", "rotor_vel", "force", "torque"):
        np.testing.assert_allclose(
            getattr(a.states, name), getattr(b.states, name), atol=3e-6, rtol=3e-6
        )
    np.testing.assert_allclose(b.states.force, 0, atol=1e-7)
    np.testing.assert_allclose(b.states.torque, 0, atol=1e-7)
    physics.close()
    sim.close()


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_compiled_runtime_infers_once_per_control_tick_for_the_entire_batch(
    monkeypatch: Any, family: str
) -> None:
    backend = importlib.import_module(
        f"lsy_drone_racing.control.{family}.env_wrapper.sim_to_real_wrapper.runtime"
    )
    predict = backend.model.predict
    batches = []

    def counted_predict(parameters: Any, mean: Any, scale: Any, x: Any, carry: Any) -> Any:
        # A runtime callback counts executions, not JAX's one-time tracing calls.
        jax.debug.callback(lambda value: batches.append(np.asarray(value)), x, ordered=True)
        return predict(parameters, mean, scale, x, carry)

    monkeypatch.setattr(backend.model, "predict", counted_predict)
    sim = Sim(
        n_worlds=3,
        n_drones=2,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
        rng_key=22,
    )
    try:
        cfg = backend.model.ModelConfig(8, num_layers=2)
        parameters = backend.model.initialize(cfg, jax.random.PRNGKey(1))
        backend.install(
            sim,
            parameters,
            jnp.zeros(20),
            jnp.ones(20),
            cfg,
            0.0,
            jnp.array([50.0] * 3 + [1500.0] * 3),
        )
        data = flying(sim.data)
        command = jnp.broadcast_to(jnp.array([0.1, -0.05, 0.2, 0.48]), (3, 2, 4))
        result = sim.build_step_fn()(attitude_control(data, command), 21)
        jax.block_until_ready(result)
        jax.effects_barrier()
        assert len(batches) == 3  # Tick 0, 10 and 20, rather than all 21 physics ticks.
        assert all(batch.shape == (3, 2, 20) for batch in batches)
    finally:
        sim.close()


@pytest.mark.parametrize("num_layers", [1, 2])
def test_portable_checkpoint_requires_training_and_matches_both_stacks(
    tmp_path: Any, num_layers: int
) -> None:
    path = tmp_path / "residual.npz"
    p, cfg = checkpoint(path, bias=[1, 2, 3, 4, 5, 6], num_layers=num_layers)
    with pytest.raises(ValueError, match="untrained"):
        model.load_checkpoint(path)
    other = importlib.import_module(
        "lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper.model"
    )
    a = model.load_checkpoint(path, allow_untrained=True)
    b = other.load_checkpoint(path, allow_untrained=True)
    x = jnp.ones((2, 20))
    carry = model.zeros((2,), cfg)
    assert carry[0].shape == (2, num_layers, 8)
    for _ in range(5):
        ca, ya = model.predict(a[0], a[1], a[2], x, carry)
        cb, yb = other.predict(b[0], b[1], b[2], x, carry)
        np.testing.assert_array_equal(ya, yb)
        jax.tree.map(np.testing.assert_array_equal, ca, cb)
        carry = ca


def test_v1_checkpoint_remains_loadable_and_missing_stacked_arrays_are_rejected(
    tmp_path: Any,
) -> None:
    path = tmp_path / "old.npz"
    checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    header = json.loads(str(arrays["metadata_json"]))
    header["schema"] = "cf2_residual_lstm_v1"
    header["model"].pop("num_layers")
    arrays["metadata_json"] = np.asarray(json.dumps(header))
    np.savez(path, **arrays)
    assert model.load_checkpoint(path, allow_untrained=True)[3].num_layers == 1
    header["schema"] = model.SCHEMA
    header["model"]["num_layers"] = 2
    arrays["metadata_json"] = np.asarray(json.dumps(header))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="architecture"):
        model.load_checkpoint(path, allow_untrained=True)


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
@pytest.mark.parametrize("num_layers", [1, 2])
def test_partial_reset_clears_only_corresponding_residual_memory(
    tmp_path: Any, family: Any, num_layers: int
) -> None:
    prefix = f"lsy_drone_racing.control.{family}.env_wrapper"
    config = importlib.import_module(prefix + ".sim_to_real_wrapper.config").SimToRealConfig
    envmod = importlib.import_module(prefix + ".env")
    path = tmp_path / "zero.npz"
    checkpoint(
        path,
        io=dict(inference_delay_ms=6, rate_delay_ms=12, rate_filter_tau_ms=75),
        num_layers=num_layers,
    )
    cfg = envmod.EnvConfig(
        max_episode_steps=100,
        sim_to_real=config("residual", weights_path=str(path), allow_untrained=True),
    )
    env = envmod.RaceEnv(2, cfg, device="cpu")
    # Checkpoint diagnostics must not automatically alter policy IO.
    assert env._s2r.delay_ms == 0
    assert env._s2r.config.rate_delay_ms == 0
    assert env._s2r.config.rate_filter_tau_ms == 0
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    sd = state.pipeline_state.sim_data
    assert env._core.settings.disturbances == {}
    assert "drone_mass" not in env._core.settings.randomizations
    np.testing.assert_array_equal(sd.params.mass, env._core.sim.default_data.params.mass)
    p = sd.plugins[runtime.PLUGIN]
    p = p.replace(
        h=jnp.ones_like(p.h),
        c=jnp.full_like(p.c, 2.0),
        control_steps=jnp.full_like(p.control_steps, 17),
    )
    data = state.pipeline_state.replace(
        sim_data=sd.replace(plugins={**sd.plugins, runtime.PLUGIN: p})
    )
    raw = importlib.import_module("lsy_drone_racing.envs.race_core").obs(data)
    if family == "rl_race":
        raw = {k: v[:, 0] for k, v in raw.items()}
    updated = env._s2r.update(
        state.info["sim_to_real"],
        raw,
        jnp.array([True, False]),
        jax.random.PRNGKey(1),
        advance=False,
    )
    data = env._s2r.apply(data, updated)
    out = data.sim_data.plugins[runtime.PLUGIN]
    np.testing.assert_array_equal(out.h[0], 0)
    np.testing.assert_array_equal(out.c[0], 0)
    np.testing.assert_array_equal(out.h[1], 1)
    np.testing.assert_array_equal(out.c[1], 2)
    np.testing.assert_array_equal(out.control_steps[0], 0)
    np.testing.assert_array_equal(out.control_steps[1], 17)
    np.testing.assert_array_equal(out.gain[1], p.gain[1])
    np.testing.assert_array_equal(
        updated["residual_gain"][1], state.info["sim_to_real"]["residual_gain"][1]
    )
    env._core.close()


def test_two_physical_drones_have_independent_residual_memory(tmp_path: Any) -> None:
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import load_track
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import DEFAULT_CONFIG
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import (
        SimToReal,
        SimToRealConfig,
    )
    from lsy_drone_racing.envs.multi_drone_race import VecMultiDroneRaceEnv
    from lsy_drone_racing.envs.race_core import obs

    path = tmp_path / "portable.npz"
    checkpoint(path, num_layers=2)
    config = load_track(DEFAULT_CONFIG, 2)
    core = VecMultiDroneRaceEnv(
        num_envs=2,
        freq=50,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.kwargs[0]["sensor_range"],
        control_mode="attitude",
        device="cpu",
    )
    try:
        wrapper = SimToReal(
            core, SimToRealConfig("residual", weights_path=str(path), allow_untrained=True)
        )
        assert wrapper.delay_ms == 0.0  # No guessed command-path delay without an override.
        sd = core.data.sim_data
        p = sd.plugins[runtime.PLUGIN]
        assert p.h.shape == (2, 2, 2, 8)
        p = p.replace(h=jnp.ones_like(p.h).at[:, 1].set(2), c=jnp.ones_like(p.c))
        data = core.data.replace(sim_data=sd.replace(plugins={**sd.plugins, runtime.PLUGIN: p}))
        state = wrapper.update(
            None, obs(data), jnp.array([True, False]), jax.random.PRNGKey(1), advance=False
        )
        data = wrapper.apply(data, state)
        memory = data.sim_data.plugins[runtime.PLUGIN].h
        np.testing.assert_array_equal(memory[0], 0)
        np.testing.assert_array_equal(memory[1, 0], 1)
        np.testing.assert_array_equal(memory[1, 1], 2)
    finally:
        core.close()


def test_legacy_config_dispatch_is_explicit_and_saved_v4_v7_remain_recognized() -> None:
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import SimToRealConfig

    assert (
        SimToRealConfig.from_record(dict(preset="realistic_mix", version="calibrated_v7")).preset
        == "legacy_v7"
    )
    assert (
        SimToRealConfig.from_record(
            dict(preset="realistic_mix", hardware_prior="ab_joint_v4")
        ).preset
        == "legacy_v4"
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        SimToRealConfig.from_record(dict(preset="realistic_mix"))
    with pytest.raises(ValueError, match="historical Git"):
        SimToRealConfig.from_record(dict(preset="realistic_mix", version="calibrated_v6"))
    historical = SimToRealConfig.from_record(dict(preset="realistic_mix", version="calibrated_v7"))
    current = historical.for_evaluation("residual")
    assert current.version == "residual_v1" and current.legacy_record_json is None


def test_features_do_not_encode_horizontal_position_or_quaternion_sign() -> None:
    pos = jnp.array([[1.0, 2.0, 0.7], [-2.0, -3.0, 0.7]])
    quat = jnp.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]])
    x = model.features(pos, quat, jnp.zeros((2, 3)), jnp.zeros((2, 3)), jnp.zeros((2, 4)))
    assert x.shape == (2, 20)
    np.testing.assert_array_equal(x[0], x[1])


@pytest.mark.parametrize("delay_ms", [0, 2, 18, 26])
def test_command_queue_preserves_each_command_until_its_execution_time(delay_ms: int) -> None:
    sim = Sim(n_worlds=1, n_drones=1, freq=500, control="attitude", device="cpu")
    cfg = model.ModelConfig(8)
    runtime.install(
        sim,
        model.initialize(cfg, jax.random.PRNGKey(1)),
        jnp.zeros(20),
        jnp.ones(20),
        cfg,
        delay_ms,
        jnp.ones(6) * 1000,
    )
    hook = next(f for f in sim.step_pipeline.values() if f.__name__ == "residual_command_timing")
    sd = sim.data
    commands = [
        jnp.array([0.1, 0.2, 0.3, 0.4]),
        jnp.array([-0.1, -0.2, -0.3, 0.5]),
        jnp.array([0.2, 0.1, 0.4, 0.6]),
    ]
    for tick in range(30):
        sd = sd.replace(core=sd.core.replace(steps=jnp.asarray(tick)))
        if tick % 10 == 0:
            sd = attitude_control(sd, commands[tick // 10][None, None])
        sd = hook(sd)
        issued = [i for i in range(len(commands)) if i * 10 + delay_ms // 2 <= tick]
        expected = commands[max(issued)] if issued else jnp.zeros(4)
        np.testing.assert_allclose(sd.controls.attitude.staged_cmd[0, 0], expected)
    sim.close()


def test_sequence_loss_has_finite_gradients_and_carries_history_across_blocks() -> None:
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.physics import (
        CrazyflowTransitions,
    )
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.train import (
        TrainConfig,
        initial_carry,
        sequence_loss,
    )

    physics = CrazyflowTransitions(1)
    cfg, network = TrainConfig(rollout_steps=2), model.ModelConfig(8)
    parameters = model.initialize(network, jax.random.PRNGKey(4))
    command = jnp.array([0.1, -0.05, 0.2, 0.45])
    batch = dict(
        pos=jnp.tile(jnp.array([0.0, 0.0, 1.0]), (3, 1, 1)),
        quat=jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (3, 1, 1)),
        vel=jnp.zeros((3, 1, 3)),
        ang_vel=jnp.zeros((3, 1, 3)),
        command=jnp.tile(command, (3, 1, 1)),
        command_substeps=jnp.tile(command, (3, 1, 10, 1)),
        valid=jnp.ones((3, 1), bool),
        loss_mask=jnp.ones((3, 1), bool),
        index=jnp.arange(3)[:, None],
    )
    for name in ("pos", "quat", "vel", "ang_vel"):
        batch["next_" + name] = batch[name]
    initial = initial_carry(physics, batch, network)

    def loss(p: Any, carry: Any, block: Any) -> Any:
        return sequence_loss(
            p, carry, block, physics=physics, mean=jnp.zeros(20), scale=jnp.ones(20), cfg=cfg
        )

    (value, (whole, _)), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(
        parameters, initial, batch
    )
    assert np.isfinite(value)
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(grad))
    assert np.linalg.norm(grad["head_bias"]) > 0
    _, (part, _) = jax.jit(loss)(parameters, initial, jax.tree.map(lambda x: x[:1], batch))
    _, (part, _) = jax.jit(loss)(parameters, part, jax.tree.map(lambda x: x[1:], batch))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6),
        (
            whole.context_sd.states,
            whole.context_memory,
            whole.prediction_sd.states,
            whole.prediction_memory,
        ),
        (
            part.context_sd.states,
            part.context_memory,
            part.prediction_sd.states,
            part.prediction_memory,
        ),
    )
    physics.close()


def test_reconstruction_has_no_post_cut_commands_and_disjoint_whole_flight_splits() -> None:
    root = Path(__file__).resolve().parents[3] / "single_residual_data"
    if not (root / "manifest.json").exists():
        pytest.skip("Local prepared flight dataset is not present")
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.data import (
        ResidualDataset,
    )

    dataset = ResidualDataset(root, require_review=False)
    assert dataset.manifest["command_timing"]["imposed_post_send_delay_ms"] == 0.0
    assert dataset.manifest["recommended_io"]["inference_delay_ms"] == 0.0
    for session, record in dataset.records.items():
        a = dataset.load(session)
        assert a["time"][0] >= record["start_s"] - 1e-7
        assert a["time"][-1] <= record["end_s"] + 1e-7
        assert a["command_event_time"].max() <= record["end_s"] + 1e-7
        for invalid in record["invalid_intervals"]:
            assert not np.any((a["time"] >= invalid["start_s"]) & (a["time"] <= invalid["end_s"]))
        metadata = json.loads(str(a["metadata_json"]))
        assert metadata["command_semantics"] == model.COMMAND_SEMANTICS
        assert np.isfinite(a["command_substeps"]).all()
        assert metadata["command_timing"]["imposed_post_send_delay_ms"] == 0.0
        # Replay the logged commands at their recorded times, without shifting them.
        event_time = a["command_event_time"]
        query = a["time"][:-1, None] + np.arange(10)[None, :] * 0.002
        covered = query >= event_time[0]
        index = np.clip(
            np.searchsorted(event_time, query, side="right") - 1, 0, len(event_time) - 1
        )
        np.testing.assert_array_equal(
            a["command_substeps"][covered], a["command_event"][index[covered]]
        )
        covered = a["time"] >= event_time[0]
        index = np.clip(
            np.searchsorted(event_time, a["time"], side="right") - 1, 0, len(event_time) - 1
        )
        np.testing.assert_array_equal(
            a["effective_command"][covered], a["command_event"][index[covered]]
        )
    # Protect the distinction between low free flight, a real recovery, and supported tails.
    if "20261207T085908_s01" in dataset.records:
        recovered = dataset.load("20261207T085908_s01")
        assert recovered["time"][0] < 8 and recovered["time"][-1] > 16
    if "20261207T105731_s01" in dataset.records:
        low = dataset.load("20261207T105731_s01")
        assert low["pos"][low["loss_mask"], 2].min() < 0.07
    for parent, stop in (
        ("20261207T101348", 8.2),
        ("20261207T110018", 6.2),
        ("20261207T111357", 2.5),
    ):
        for record in dataset.records.values():
            if record["session_id"] == parent:
                assert record["end_s"] < stop
