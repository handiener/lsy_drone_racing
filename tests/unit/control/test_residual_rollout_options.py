"""Selected mean model, causal warmup, episode gains and shared launch coverage."""

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.sim import Sim
from crazyflow.sim.functional import attitude_control

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(params=["rl_race", "rl_race_multi"])
def backend(request: Any) -> Any:
    prefix = f"lsy_drone_racing.control.{request.param}.env_wrapper.sim_to_real_wrapper"
    return SimpleNamespace(
        config=importlib.import_module(prefix + ".config"),
        runtime=importlib.import_module(prefix + ".runtime"),
        model=importlib.import_module(prefix + ".model"),
    )


def test_selected_a_is_a_trained_independent_local_checkpoint(backend: Any):
    path = backend.config.SimToRealConfig("residual").resolved_weights()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "40a35f98f2ffd92d397b6b2c062ad8f537c99817384342aad26c021b4aed9d20"
    )
    _, _, _, net, metadata = backend.model.load_checkpoint(path)
    assert (net.hidden_size, net.num_layers, metadata["epochs"]) == (256, 2, 96)
    assert metadata["training_config"]["horizon_schedule"] == "grow"
    assert not path.is_symlink()


@pytest.mark.parametrize(
    "options",
    [
        {"warmup_steps": -1},
        {"warmup_steps": 0.5},
        {"warmup_steps": True},
        {"gain_range": (1.1, 0.9)},
        {"gain_range": (-0.1, 1)},
        {"gain_range": (0.9, float("nan"))},
        {"gain_range": None},
        {"start_xy_half_width_m": -0.1},
    ],
)
def test_invalid_rollout_options_fail_early(backend: Any, options: dict):
    with pytest.raises(ValueError):
        backend.config.SimToRealConfig("residual", **options)


@pytest.mark.parametrize("warmup_steps", [0, 20])
def test_residual_ramps_at_50hz_and_holds_during_physics_substeps(backend: Any, warmup_steps: int):
    sim = Sim(
        n_worlds=2,
        n_drones=1,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
    )
    try:
        cfg = backend.model.ModelConfig(8)
        parameters = backend.model.initialize(cfg, jax.random.PRNGKey(1))
        bias = jnp.array([1.0, -0.5, 0.2, 3.0, -2.0, 1.0])
        parameters["head_bias"] = bias
        # Small bounds exercise ramping of a saturated correction, as well as
        # the gain shared by all six acceleration components.
        limits = jnp.array([0.8, 0.8, 0.3, 2.0, 3.0, 2.0])
        backend.runtime.install(
            sim,
            parameters,
            jnp.zeros(20),
            jnp.ones(20),
            cfg,
            0.0,
            limits,
            warmup_steps=warmup_steps,
        )
        gain = jnp.array([[0.9], [1.1]])
        sd = sim.data.replace(
            states=sim.data.states.replace(
                pos=jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), (2, 1, 3)),
                rotor_vel=jnp.full_like(sim.data.states.rotor_vel, 14500.0),
            ),
            plugins={
                **sim.data.plugins,
                backend.runtime.PLUGIN: sim.data.plugins[backend.runtime.PLUGIN].replace(gain=gain),
            },
        )
        command = jnp.broadcast_to(jnp.array([0.1, -0.05, 0.2, 0.48]), (2, 1, 4))
        physical_step = sim.build_step_fn()

        @jax.jit
        def run(sd: Any) -> Any:
            def advance(sd: Any, _: Any) -> Any:
                sd = physical_step(attitude_control(sd, command), 1)
                state = sd.plugins[backend.runtime.PLUGIN]
                return sd, (state.control_steps, state.residual)

            return jax.lax.scan(advance, sd, None, length=220)

        sd, (counts, corrections) = run(sd)
        full = np.asarray(jnp.clip(gain[..., None] * bias, -limits, limits))
        # Every 50 Hz control interval spans exactly ten 500 Hz physical steps.
        expected_counts = np.repeat(np.arange(1, 23), 10)
        factors = np.minimum(expected_counts / max(warmup_steps, 1), 1.0)
        np.testing.assert_array_equal(np.asarray(counts)[:, 0, 0], expected_counts)
        np.testing.assert_allclose(corrections, factors[:, None, None, None] * full, atol=1e-6)
        state = sd.plugins[backend.runtime.PLUGIN]
        assert np.any(np.asarray(state.h) != 0)
        np.testing.assert_array_equal(state.gain, gain)

        # Restart one episode only. Its next step returns to 5%, while the
        # uninterrupted world's correction stays at full strength.
        state = state.replace(control_steps=state.control_steps.at[0].set(0))
        sd = sd.replace(plugins={**sd.plugins, backend.runtime.PLUGIN: state})
        step = jax.jit(physical_step, static_argnums=1)
        sd = step(attitude_control(sd, command), 10)
        restarted = sd.plugins[backend.runtime.PLUGIN]
        np.testing.assert_allclose(
            restarted.residual[0], full[0] * (0.05 if warmup_steps else 1.0), atol=1e-6
        )
        np.testing.assert_allclose(restarted.residual[1], full[1], atol=1e-6)
        np.testing.assert_array_equal(restarted.control_steps[:, 0], [1, 23])

        # Nominal episodes and zero-thrust commands still suppress correction.
        sd = sd.replace(
            plugins={
                **sd.plugins,
                backend.runtime.PLUGIN: restarted.replace(enabled=jnp.array([[False], [True]])),
            }
        )
        stopped = command.at[1, 0, 3].set(0)
        sd = step(attitude_control(sd, stopped), 10)
        np.testing.assert_array_equal(sd.plugins[backend.runtime.PLUGIN].residual, 0)
    finally:
        sim.close()


def test_gain_is_independent_per_drone_and_changes_only_on_selected_world_reset(backend: Any):
    wrapper = backend.runtime.ResidualWrapper.__new__(backend.runtime.ResidualWrapper)
    wrapper.single = False
    wrapper.shape = (64, 2)
    # __new__ bypasses the production constructor that resolves optional IO to 0.
    wrapper.config = backend.config.SimToRealConfig(
        "residual", observation_delay_ms=0, rate_delay_ms=0, rate_filter_tau_ms=0
    )
    wrapper.delay_ms = 0.0
    raw = {
        name: jnp.zeros((64, 2, width))
        for name, width in [("pos", 3), ("vel", 3), ("ang_vel", 3), ("quat", 4)]
    }
    raw["quat"] = raw["quat"].at[..., 3].set(1)
    state = wrapper.update(None, raw, jnp.ones(64, bool), jax.random.PRNGKey(1))
    gain = np.asarray(state["residual_gain"])
    assert ((gain >= 0.9) & (gain <= 1.1)).all()
    assert np.any(gain[:, 0] != gain[:, 1])
    for seed in range(2, 8):
        state = wrapper.update(state, raw, jnp.zeros(64, bool), jax.random.PRNGKey(seed))
        np.testing.assert_array_equal(state["residual_gain"], gain)
    mask = jnp.arange(64) % 2 == 0
    state = wrapper.update(state, raw, mask, jax.random.PRNGKey(22), advance=False)
    np.testing.assert_array_equal(np.asarray(state["residual_gain"])[1::2], gain[1::2])
    assert np.all(np.asarray(state["residual_gain"])[::2] != gain[::2])


def test_residual_start_square_matches_multi_without_mutating_the_toml(backend: Any):
    from lsy_drone_racing.utils import load_config

    env = load_config(ROOT / "config/level2.toml").env
    before = env.to_dict()
    cfg = backend.config.SimToRealConfig("residual")
    options = backend.config.environment_options(cfg, env)
    position = options["randomizations"]["drone_pos"]["kwargs"]
    np.testing.assert_allclose(position["minval"], [-0.13, -0.13, 0])
    np.testing.assert_allclose(position["maxval"], [0.13, 0.13, 0.02])
    multi = load_config(ROOT / "config/multi_level2_RL.toml").env
    assert dict(position) == multi.randomizations.drone_pos.kwargs.to_dict()
    assert env.to_dict() == before
    raw = backend.config.environment_options(backend.config.SimToRealConfig("none"), env)
    if "rl_race_multi" in backend.config.__name__:
        assert raw["randomizations"].to_dict() == before["randomizations"]
    else:  # rl_race: every preset starts in the Multi square
        assert raw["randomizations"]["drone_pos"]["kwargs"] == position
        assert env.to_dict() == before


def test_actual_solo_resets_cover_the_full_multi_square(backend: Any):
    prefix = backend.config.__name__.removesuffix(".sim_to_real_wrapper.config")
    envmod = importlib.import_module(prefix + ".env")
    starts = importlib.import_module(prefix + ".starts")
    cfg = envmod.EnvConfig(
        start=starts.StartConfig(official_prob=1.0),
        sim_to_real=backend.config.SimToRealConfig("residual"),
    )
    env = envmod.RaceEnv(256, cfg, device="cpu")
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(42), 256))
        sd = state.pipeline_state.sim_data
        pos = np.asarray(sd.states.pos[:, 0])
        delta = pos[:, :2] - np.array([0.5, -1.0])
        assert np.all(np.abs(delta) <= 0.130001)
        # Both dimensions reach beyond the former +/-10 cm Solo region and
        # include all four corners of Multi's square, without pair conditioning.
        for axis in (0, 1):
            assert delta[:, axis].min() < -0.12
            assert delta[:, axis].max() > 0.12
        for xsign in (-1, 1):
            for ysign in (-1, 1):
                assert np.any((xsign * delta[:, 0] > 0.1) & (ysign * delta[:, 1] > 0.1))
        assert ((pos[:, 2] >= 0) & (pos[:, 2] <= 0.02)).all()
        assert sd.plugins[backend.runtime.PLUGIN].h.shape[:2] == (256, 1)
        assert state.pipeline_state.gate_sequence.shape[0] == 23
    finally:
        env._core.close()
