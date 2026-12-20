"""Physical-substep PPO rules, motor requests and independent stack contracts."""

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
from jax.scipy.spatial.transform import Rotation


# rl_race moved its flight rules to env_wrapper.rules (per-world tilt from the aggressiveness
# knob); they are tested in test_rl_race.py. These tests cover the multi stack's residual rules.
@pytest.fixture(params=("rl_race_multi",))
def backend(request: Any) -> Any:
    prefix = f"lsy_drone_racing.control.{request.param}.env_wrapper"
    return SimpleNamespace(
        family=request.param,
        prefix=prefix,
        rules=importlib.import_module(prefix + ".sim_to_real_wrapper.rules"),
        config=importlib.import_module(prefix + ".sim_to_real_wrapper.config").SimToRealConfig,
    )


@pytest.fixture
def simulation(backend: Any) -> Any:
    sim = Sim(
        n_worlds=2,
        n_drones=2,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
        rng_key=2,
    )
    sim.data = sim.data.replace(
        states=sim.data.states.replace(pos=sim.data.states.pos.at[..., 2].set(1))
    )
    cfg = backend.config("residual")
    backend.rules.install(sim, cfg)
    try:
        yield sim, cfg
    finally:
        sim.close()


def test_defaults_and_evaluation_keep_flight_rules_but_restore_geometry(backend: Any) -> None:
    cfg = backend.config("residual")
    assert cfg.nominal_prob == cfg.nominal_final_prob == 0.2
    assert (cfg.min_height_m, cfg.max_tilt_deg, cfg.motor_free_fraction) == (0.1, 80, 0.8)
    assert cfg.motor_penalty == 0.05
    evaluation = cfg.for_evaluation()
    assert evaluation.nominal_prob == 0.2
    assert evaluation.min_height_m == 0.1 and evaluation.max_tilt_deg == 80
    assert evaluation.gate_margin == 0 and evaluation.boundary_margin_xy == (0, 0)
    assert backend.config("none").nominal_prob == 0
    assert backend.config("legacy_v7").nominal_prob == 0
    assert backend.config("residual", nominal_prob=0).nominal_prob == 0


def test_nominal_twenty_percent_is_sampled_per_episode_and_persists(backend: Any) -> None:
    from dataclasses import replace

    runtime = importlib.import_module(backend.prefix + ".sim_to_real_wrapper.runtime")
    wrapper = runtime.ResidualWrapper.__new__(runtime.ResidualWrapper)
    wrapper.shape = (4096, 2)
    wrapper.single = False
    wrapper.config = replace(
        backend.config("residual"),
        inference_delay_ms=0,
        observation_delay_ms=0,
        rate_delay_ms=0,
        rate_filter_tau_ms=0,
    )
    wrapper.delay_ms = 0
    raw = dict(
        pos=jnp.ones((4096, 2, 3)),
        vel=jnp.zeros((4096, 2, 3)),
        quat=jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (4096, 2, 1)),
        ang_vel=jnp.zeros((4096, 2, 3)),
    )
    state = wrapper.update(None, raw, jnp.ones(4096, bool), jax.random.PRNGKey(1))
    np.testing.assert_allclose(np.asarray(~state["enabled"]).mean(axis=0), 0.2, atol=0.025)
    after = wrapper.update(state, raw, jnp.zeros(4096, bool), jax.random.PRNGKey(2))
    np.testing.assert_array_equal(after["enabled"], state["enabled"])


@pytest.mark.parametrize(
    "options",
    [
        dict(min_height_m=-1),
        dict(max_tilt_deg=0),
        dict(max_tilt_deg=181),
        dict(takeoff_grace_s=float("inf")),
        dict(motor_free_fraction=1),
        dict(motor_free_fraction=-0.1),
        dict(motor_penalty=-1),
    ],
)
def test_invalid_rules_are_rejected(backend: Any, options: dict) -> None:
    with pytest.raises(ValueError):
        backend.config("residual", **options)


def test_per_motor_dead_zone_and_squared_excess(backend: Any) -> None:
    requests = jnp.array([[70, 79, 80, 0], [100, 60, 60, 60], [90, 90, 90, 90], [100] * 4])
    result = jax.jit(backend.rules.motor_cost, static_argnums=(1, 2))(requests, 100.0, 0.8)
    np.testing.assert_allclose(result, [0, 0.25, 0.25, 1], atol=2e-6)
    np.testing.assert_array_equal(requests[1], [100, 60, 60, 60])


def test_ten_substeps_average_without_hiding_single_motor_spikes(
    backend: Any, simulation: Any
) -> None:
    sim, _ = simulation
    record = jax.jit(sim.step_pipeline["record_motor_requests"])
    from crazyflow.sim.sim import rotor_vel_limits

    _, maximum = rotor_vel_limits(sim.dynamics, sim.drone)
    sd = sim.data
    for tick in range(10):
        request = jnp.full((2, 2, 4), maximum * 0.6)
        if tick == 0:
            request = request.at[..., 0].set(maximum)
        sd = record(
            sd.replace(
                core=sd.core.replace(steps=jnp.full_like(sd.core.steps, tick)),
                controls=sd.controls.replace(rotor_vel=request),
            )
        )
    p = sd.plugins[backend.rules.PLUGIN]
    np.testing.assert_array_equal(p.motor_samples, 10)
    np.testing.assert_allclose(p.motor_cost_sum / p.motor_samples, 0.025, atol=1e-6)
    sd = record(sd.replace(core=sd.core.replace(steps=jnp.full_like(sd.core.steps, 10))))
    p = sd.plugins[backend.rules.PLUGIN]
    np.testing.assert_array_equal(p.motor_samples, 1)
    np.testing.assert_array_equal(p.motor_cost_sum, 0)


def test_actual_combined_tilt_is_latched_and_yaw_is_free(backend: Any, simulation: Any) -> None:
    sim, _ = simulation
    post = jax.jit(sim.step_pipeline["check_actual_pose"])
    angles = jnp.array([[[79, 0, 0], [0, 0, 175]], [[70, 70, 0], [81, 0, 0]]], jnp.float32)
    quat = Rotation.from_euler("xyz", angles, degrees=True).as_quat()
    sd = post(sim.data.replace(states=sim.data.states.replace(quat=quat)))
    np.testing.assert_array_equal(backend.rules.failed(sd), [[False, False], [True, True]])
    sd = post(sd.replace(states=sd.states.replace(quat=sim.data.states.quat)))
    np.testing.assert_array_equal(backend.rules.failed(sd), [[False, False], [True, True]])


def test_ground_takeoff_grace_is_finite_and_later_low_pass_is_latched(
    backend: Any, simulation: Any
) -> None:
    sim, cfg = simulation
    rules = backend.rules
    post = jax.jit(sim.step_pipeline["check_actual_pose"])
    sd = sim.data.replace(states=sim.data.states.replace(pos=sim.data.states.pos.at[..., 2].set(0)))
    sd = rules.reset(sd, jnp.ones((2, 2), bool), cfg)
    sd = post(sd)
    assert not np.asarray(rules.failed(sd)).any()
    p = sd.plugins[rules.PLUGIN].replace(episode_ticks=jnp.full((2, 2), 499))
    sd = post(sd.replace(plugins={**sd.plugins, rules.PLUGIN: p}))
    np.testing.assert_array_equal(sd.plugins[rules.PLUGIN].takeoff_failed, True)
    sd = rules.reset(sd, jnp.ones((2, 2), bool), cfg)
    sd = post(sd.replace(states=sd.states.replace(pos=sd.states.pos.at[..., 2].set(0.11))))
    sd = post(sd.replace(states=sd.states.replace(pos=sd.states.pos.at[0, 1, 2].set(0.09))))
    sd = post(sd.replace(states=sd.states.replace(pos=sd.states.pos.at[..., 2].set(0.5))))
    np.testing.assert_array_equal(rules.failed(sd), [[False, True], [False, False]])
    before = sd.plugins[rules.PLUGIN]
    sd = rules.reset(sd, jnp.array([[True, True], [False, False]]), cfg)
    after = sd.plugins[rules.PLUGIN]
    np.testing.assert_array_equal(rules.failed(sd), False)
    np.testing.assert_array_equal(after.episode_ticks[1], before.episode_ticks[1])
    np.testing.assert_array_equal(after.episode_ticks[0], 0)


def test_rules_do_not_change_physics_or_limit_motor_requests(backend: Any, simulation: Any) -> None:
    sim, _ = simulation
    args = dict(
        n_worlds=2,
        n_drones=2,
        dynamics="first_principles",
        drone="cf21B_500",
        control="attitude",
        freq=500,
        state_freq=50,
        attitude_freq=500,
        device="cpu",
        rng_key=2,
    )
    base = Sim(**args)
    try:
        sd = base.data.replace(states=sim.data.states)
        command = jnp.broadcast_to(jnp.array([0.1, -0.1, 0.0, 0.8]), (2, 2, 4))
        plain = base.build_step_fn()(attitude_control(sd, command), 10)
        observed = sim.build_step_fn()(attitude_control(sim.data, command), 10)
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6),
            plain.states,
            observed.states,
        )
        np.testing.assert_array_equal(plain.controls.rotor_vel, observed.controls.rotor_vel)
        np.testing.assert_array_equal(observed.plugins[backend.rules.PLUGIN].motor_samples, 10)
    finally:
        base.close()


def test_solo_reward_integrates_motor_cost_and_failure_wins_over_last_gate(
    backend: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    envmod = importlib.import_module(backend.prefix + ".env")
    model = importlib.import_module(backend.prefix + ".sim_to_real_wrapper.model")
    race_core = importlib.import_module("lsy_drone_racing.envs.race_core")
    config = model.ModelConfig(8)
    path = tmp_path / "fixture.npz"
    model.save_checkpoint(
        path,
        model.initialize(config, jax.random.PRNGKey(1)),
        jnp.zeros(20),
        jnp.ones(20),
        config,
        dict(trained=False),
    )
    cfg = envmod.EnvConfig(
        sim_to_real=backend.config(
            "residual",
            weights_path=str(path),
            allow_untrained=True,
            nominal_prob=1,
            boundary_margin_xy=(0, 0),
            gate_margin=0,
        )
    )
    env = envmod.RaceEnv(2, cfg, device="cpu")
    try:
        state = env.reset(jax.random.split(jax.random.PRNGKey(2), 2))
        data = state.pipeline_state
        data = data.replace(n_gates_passed=jnp.full_like(data.n_gates_passed, env.n_seq - 1))
        state = state.replace(pipeline_state=data)

        def fake_physics(data: Any, command: Any) -> Any:
            p = data.sim_data.plugins[backend.rules.PLUGIN].replace(
                tilt_failed=jnp.array([[True], [False]]),
                motor_cost_sum=jnp.array([[2.5], [10.0]]),
                motor_samples=jnp.full((2, 1), 10),
            )
            data = data.replace(
                sim_data=data.sim_data.replace(
                    plugins={**data.sim_data.plugins, backend.rules.PLUGIN: p}
                ),
                n_gates_passed=jnp.full_like(data.n_gates_passed, env.n_seq),
                steps=data.steps + 1,
            )
            return data, (
                race_core.obs(data),
                jnp.zeros((2, 1)),
                jnp.zeros((2, 1), bool),
                jnp.zeros((2, 1), bool),
                {},
            )

        monkeypatch.setattr(env._core, "_step", fake_physics)
        result = jax.jit(env.step)(state, jnp.zeros((2, 4)))
        np.testing.assert_allclose(result.metrics["r_motor_speed"], [-0.0125, -0.05], atol=1e-6)
        np.testing.assert_array_equal(result.metrics["finished"], [0, 1])
        np.testing.assert_array_equal(result.metrics["crashed"], [1, 0])
        np.testing.assert_array_equal(result.metrics["r_gate"], [0, 10])
        np.testing.assert_array_equal(result.metrics["r_lap"], [0, 50])
        np.testing.assert_array_equal(result.metrics["tilt_failure"], [1, 0])
        assert not np.asarray(backend.rules.failed(result.pipeline_state.sim_data)).any()
    finally:
        env._core.close()


@pytest.mark.parametrize(
    "reward_family,finish",
    [("competitive_sparse", True), ("legacy", True), ("competitive_sparse", False)],
)
def test_multi_rules_fail_each_drone_independently_and_charge_learner_only(
    tmp_path: Path, monkeypatch: Any, reward_family: str, finish: bool
) -> None:
    from dataclasses import asdict

    from lsy_drone_racing.control.rl_race_multi.env_wrapper import rewards
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import model, rules
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper.config import (
        SimToRealConfig,
    )
    from lsy_drone_racing.envs.race_core import build_action_space

    path = tmp_path / "fixture.npz"
    network = model.ModelConfig(8)
    model.save_checkpoint(
        path,
        model.initialize(network, jax.random.PRNGKey(1)),
        jnp.zeros(20),
        jnp.ones(20),
        network,
        dict(trained=False),
    )
    cfg = EnvConfig(
        hidden_size=8,
        multi_reward=rewards.multi_preset(reward_family),
        sim_to_real=SimToRealConfig(
            "residual",
            weights_path=str(path),
            allow_untrained=True,
            nominal_prob=1,
            boundary_margin_xy=(0, 0),
            gate_margin=0,
        ),
    )
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    pool = SimpleNamespace(
        action=asdict(action),
        hidden_size=8,
        capacity=2,
        prepare=lambda track: None,
        packed=lambda: dict(solo=jnp.array([True, True])),
        predict=lambda pool, index, obs, carry, key, deterministic, **kwargs: (
            carry,
            jnp.zeros((2, 4)),
            jnp.zeros((2, 4)),
        ),
    )
    env = MultiRaceEnv(2, cfg, pool, None, device="cpu", fixed_opponent=0, swap_starts=False)
    try:
        state = env.reset(jax.random.split(jax.random.PRNGKey(4), 2))
        data = state.pipeline_state
        data = data.replace(n_gates_passed=jnp.full_like(data.n_gates_passed, env.n_seq - 1))
        state = state.replace(pipeline_state=data)

        def fake_physics(data: Any, commands: Any) -> Any:
            p = data.sim_data.plugins[rules.PLUGIN].replace(
                tilt_failed=jnp.array([[True, False], [False, True]]),
                motor_cost_sum=jnp.array([[2.5, 10.0], [10.0, 2.5]]),
                motor_samples=jnp.full((2, 2), 10),
            )
            states = data.sim_data.states.replace(pos=data.sim_data.states.pos.at[..., 2].set(1))
            data = data.replace(
                n_gates_passed=(
                    jnp.full_like(data.n_gates_passed, env.n_seq) if finish else data.n_gates_passed
                ),
                steps=data.steps + 1,
                sim_data=data.sim_data.replace(
                    states=states, plugins={**data.sim_data.plugins, rules.PLUGIN: p}
                ),
            )
            return data, jnp.zeros(2, bool), states.pos

        monkeypatch.setattr(env, "_physics", fake_physics)
        after = jax.jit(env.step)(state, jnp.zeros((2, 4)))
        np.testing.assert_array_equal(after.metrics["finished"], [0, int(finish)])
        np.testing.assert_array_equal(after.metrics["crashed"], [1, 0])
        np.testing.assert_array_equal(after.metrics["opponent_finished"], [int(finish), 0])
        np.testing.assert_array_equal(after.metrics["opponent_crashed"], [0, 1])
        np.testing.assert_allclose(after.metrics["r_motor_speed"], [-0.0125, -0.05], atol=1e-6)
        np.testing.assert_array_equal(after.metrics["tilt_failure"], [1, 0])
        np.testing.assert_array_equal(after.metrics["opponent_tilt_failure"], [0, 1])
        np.testing.assert_array_equal(after.done, [1, int(finish)])
        if finish:
            assert not np.asarray(rules.failed(after.pipeline_state.sim_data)).any()
        else:
            np.testing.assert_array_equal(
                rules.failed(after.pipeline_state.sim_data), [[False, False], [False, True]]
            )
            again = jax.jit(env.step)(after, jnp.zeros((2, 4)))
            assert again.done[1] == 0
            assert again.metrics["opponent_tilt_failure"][1] == 0
    finally:
        env._core.close()
