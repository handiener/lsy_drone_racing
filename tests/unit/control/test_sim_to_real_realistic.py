"""Functional invariants for the combined hardware model, not hardware identification."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import toml

from lsy_drone_racing.control.rl_race.env_wrapper.env import DEFAULT_CONFIG
from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig as MLPConfig
from lsy_drone_racing.control.rl_race.env_wrapper.env import RaceEnv as MLPEnv
from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
    SimToRealConfig,
)


def make_env(
    family: str = "mlp",
    probability: float = 0.0,
    steps: int = 4,
    preset: str = "realistic_mix",
    config_path: Path | None = None,
    boundary_margin_xy: tuple[float, float] = (0.10, 0.08),
) -> Any:
    """Construct small real simulators with the same control and start distributions."""
    if family == "mlp":
        cfg = MLPConfig(
            max_episode_steps=steps,
            sim_to_real=SimToRealConfig(preset, probability, boundary_margin_xy=boundary_margin_xy),
        )
        return MLPEnv(3, cfg, config_path=config_path, device="cpu", seed=23)
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig, RaceEnv
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        SimToRealConfig as RecurrentConfig,
    )

    cfg = EnvConfig(
        max_episode_steps=steps,
        hidden_size=8,
        sim_to_real=RecurrentConfig(preset, probability, boundary_margin_xy=boundary_margin_xy),
    )
    return RaceEnv(3, cfg, config_path=config_path, device="cpu", seed=23)


@pytest.fixture(scope="module")
def hardware_env() -> Any:
    env = make_env()
    yield env
    env._core.close()


def reset(env: Any, seed: int = 17) -> Any:
    return jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(seed), 3))


@pytest.mark.parametrize("family", ["mlp", "lstm"])
def test_nominal_episodes_preserve_physical_states_and_policy_observations(family: str):
    hardware = make_env(family, probability=1.0, steps=20)
    nominal_env = make_env(family, probability=1.0, steps=20, preset="none")
    try:
        a, b = reset(hardware), reset(nominal_env)
        step_a, step_b = jax.jit(hardware.step), jax.jit(nominal_env.step)
        for k in range(4):
            np.testing.assert_allclose(a.obs, b.obs, atol=2e-6, rtol=2e-6)
            sa, sb = a.pipeline_state.sim_data, b.pipeline_state.sim_data
            for name in ("pos", "quat", "vel", "ang_vel", "rotor_vel", "force", "torque"):
                np.testing.assert_allclose(
                    getattr(sa.states, name), getattr(sb.states, name), atol=2e-6, rtol=2e-6
                )
            np.testing.assert_array_equal(a.done, b.done)
            np.testing.assert_array_equal(sa.plugins["realistic"].firmware, 0.0)
            action = jnp.broadcast_to(jnp.array([0.12, -0.08, 0.04, 0.05 * k]), (3, 4))
            a, b = step_a(a, action), step_b(b, action)
    finally:
        hardware._core.close()
        nominal_env._core.close()


@pytest.mark.parametrize("family", ["mlp", "lstm"])
def test_partial_autoreset_clears_only_finished_world_hardware(family: str):
    env = make_env(family)
    try:
        state = reset(env)
        before = state.info["sim_to_real"]
        data = state.pipeline_state
        data = data.replace(
            steps=jnp.array([3, 0, 0]),
            sim_data=data.sim_data.replace(
                states=data.sim_data.states.replace(
                    rotor_vel=jnp.full_like(data.sim_data.states.rotor_vel, 15000.0)
                )
            ),
        )
        after = jax.jit(env.step)(state.replace(pipeline_state=data), jnp.zeros((3, 4)))
        np.testing.assert_array_equal(after.done, [1.0, 0.0, 0.0])
        profile = after.info["sim_to_real"]
        p = after.pipeline_state.sim_data.plugins["realistic"]
        for name in (
            "rate",
            "roll_torque_gain",
            "pitch_torque_gain",
            "yaw_torque_gain",
            "torque_noise_std",
            "motor_curve",
            "initial_compensation_voltage",
            "voltage",
            "resistance",
            "discharge",
            "com",
            "roll_pitch_inertia",
            "yaw_inertia",
            "mass_scale",
            "inference_base_ticks",
            "controller_bias",
            "turn_bias",
            "floor_z",
            "restitution",
            "margin",
        ):
            np.testing.assert_array_equal(profile[name][1:], before[name][1:])
        np.testing.assert_array_equal(profile["age"][0], 0.0)
        np.testing.assert_allclose(profile["age"][1:], 0.02)
        np.testing.assert_array_equal(p.charge[0], 0.0)
        np.testing.assert_array_equal(p.torque_noise[0], 0.0)
        np.testing.assert_array_equal(p.torque_noise_target[0], 0.0)
        np.testing.assert_array_equal(profile["torque_noise"][0], 0.0)
        assert np.any(np.asarray(profile["torque_noise"][1:]) != 0.0)
        np.testing.assert_allclose(
            np.asarray(p.voltage[0]).reshape(-1), np.asarray(profile["voltage"][0]).reshape(-1)
        )
        np.testing.assert_allclose(
            np.asarray(p.compensation_voltage[0]).reshape(-1),
            np.asarray(profile["initial_compensation_voltage"][0]).reshape(-1),
        )
        assert np.all(np.asarray(p.charge[1:]) > 0)
        np.testing.assert_array_equal(p.command_due[0], -100)
        np.testing.assert_array_equal(p.command_queue[0], 0.0)
        np.testing.assert_array_equal(p.applied[0], 0.0)
        assert np.isfinite(after.obs).all()
        assert np.all(np.linalg.eigvalsh(after.pipeline_state.sim_data.params.J) > 0)
        inertia = np.diagonal(after.pipeline_state.sim_data.params.J, axis1=-2, axis2=-1)
        baseline = np.diagonal(env._core.sim.default_data.params.J, axis1=-2, axis2=-1)
        assert np.all((inertia / baseline >= 0.9 - 1e-6) & (inertia / baseline <= 1.1 + 1e-6))
        assert np.any(np.asarray(profile["voltage"][0]) != np.asarray(before["voltage"][0]))
    finally:
        env._core.close()


def test_command_queue_delivers_each_proposal_at_zero_eight_and_twelve_ticks(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    p = sd.plugins["realistic"].replace(inference_ticks=jnp.array([0, 8, 12])[:, None, None])
    sd = sd.replace(plugins=dict(sd.plugins, realistic=p))
    timing = hardware_env._core.sim.step_pipeline["command_timing"]

    @jax.jit
    def run(data: Any) -> Any:
        def tick(data: Any, i: Any) -> tuple:
            # External policy submits a new complete command every20ms (10physics ticks).
            proposal = jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0, 4.0]) * (i // 10 + 1), (3, 1, 4))
            ac = data.controls.attitude
            staged = jnp.where((i % 10) == 0, proposal, ac.staged_cmd)
            data = data.replace(
                core=data.core.replace(steps=jnp.full_like(data.core.steps, i)),
                controls=data.controls.replace(attitude=ac.replace(staged_cmd=staged)),
            )
            data = timing(data)
            return data, data.plugins["realistic"].applied

        return jax.lax.scan(tick, data, jnp.arange(37))[1]

    applied = np.asarray(run(sd))
    for i in range(len(applied)):
        for world, delay in enumerate((0, 8, 12)):
            factor = 0 if i < delay else (i - delay) // 10 + 1
            np.testing.assert_array_equal(applied[i, world, 0], np.array([1, 2, 3, 4]) * factor)


def test_torque_response_changes_only_motor_moment_and_preserves_external_torque(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    pipeline = jax.jit(hardware_env._core.sim.step_pipeline["correlated_wrench"])
    rpm = jnp.broadcast_to(jnp.array([10000.0, 15000.0, 17000.0, 12000.0]), (3, 1, 4))
    quat = jnp.broadcast_to(jnp.array([0.0, 0.0, 2**-0.5, 2**-0.5]), (3, 1, 4))
    external = jnp.broadcast_to(jnp.array([0.001, -0.002, 0.003]), (3, 1, 3))
    p = sd.plugins["realistic"]
    p = p.replace(
        com=jnp.zeros_like(p.com),
        com_turn=jnp.zeros_like(p.com_turn),
        torque_gain=jnp.ones_like(p.torque_gain),
        torque_noise=jnp.zeros_like(p.torque_noise),
        torque_noise_target=jnp.zeros_like(p.torque_noise_target),
        last_torque=jnp.zeros_like(p.last_torque),
    )
    sd = sd.replace(
        states=sd.states.replace(
            rotor_vel=rpm, quat=quat, torque=external, ang_vel=jnp.zeros_like(sd.states.ang_vel)
        ),
        params=sd.params.replace(prop_inertia=jnp.zeros_like(sd.params.prop_inertia)),
        plugins=dict(sd.plugins, realistic=p),
    )
    base = pipeline(sd)
    gain = jnp.array([0.5, 0.75, 0.9])
    changed = pipeline(sd.replace(plugins=dict(sd.plugins, realistic=p.replace(torque_gain=gain))))
    np.testing.assert_allclose(base.states.torque, external, atol=1e-9)
    np.testing.assert_array_equal(changed.states.force, base.states.force)
    np.testing.assert_array_equal(changed.params.J, base.params.J)
    np.testing.assert_array_equal(changed.states.rotor_vel, base.states.rotor_vel)
    from crazyflow.sim.dynamics import first_principles_dynamics

    a = first_principles_dynamics(base).ang_acc
    b = first_principles_dynamics(changed).ang_acc
    external_body = jnp.stack((external[..., 1], -external[..., 0], external[..., 2]), -1)
    external_acc = (base.params.J_inv @ external_body[..., None])[..., 0]
    np.testing.assert_allclose(b - external_acc, (a - external_acc) * gain, rtol=2e-5, atol=1e-4)
    assert np.max(np.abs(np.asarray(b - a))) > 1.0
    # Subtract unchanged external and rotor-inertia contributions; the extra
    # moment must affect angular acceleration in body coordinates after rotation.
    correction_world = changed.states.torque - base.states.torque
    correction_body = jnp.stack(
        (correction_world[..., 1], -correction_world[..., 0], correction_world[..., 2]), axis=-1
    )
    expected = (base.params.J_inv @ correction_body[..., None])[..., 0]
    np.testing.assert_allclose(b - a, expected, rtol=2e-5, atol=1e-4)
    again = pipeline(changed)
    np.testing.assert_allclose(again.states.torque, changed.states.torque, atol=1e-9)


def test_torque_noise_is_bounded_smooth_and_has_no_motor_off_effect(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    p = sd.plugins["realistic"]
    p = p.replace(
        torque_gain=jnp.ones_like(p.torque_gain),
        torque_noise=jnp.zeros_like(p.torque_noise),
        torque_noise_target=jnp.ones_like(p.torque_noise_target) * 0.00005,
        com=jnp.zeros_like(p.com),
        com_turn=jnp.zeros_like(p.com_turn),
        last_torque=jnp.zeros_like(p.last_torque),
    )
    sd = sd.replace(
        states=sd.states.replace(
            rotor_vel=jnp.zeros_like(sd.states.rotor_vel), torque=jnp.zeros_like(sd.states.torque)
        ),
        plugins=dict(sd.plugins, realistic=p),
    )
    pipeline = jax.jit(hardware_env._core.sim.step_pipeline["correlated_wrench"])
    first = pipeline(sd)
    second = pipeline(first)
    np.testing.assert_allclose(first.states.torque, 0, atol=1e-9)
    np.testing.assert_allclose(second.states.torque, 0, atol=1e-9)
    assert np.all(np.asarray(first.plugins["realistic"].torque_noise) > 0)
    assert np.all(
        np.asarray(first.plugins["realistic"].torque_noise)
        < np.asarray(second.plugins["realistic"].torque_noise)
    )
    assert np.all(np.asarray(second.plugins["realistic"].torque_noise) < 0.00005)
    running = sd.replace(
        states=sd.states.replace(rotor_vel=jnp.full_like(sd.states.rotor_vel, 15000))
    )
    assert np.linalg.norm(np.asarray(pipeline(running).states.torque)) > 0.0


def test_floor_model_applies_only_to_enabled_worlds(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    plugin = sd.plugins["realistic"].replace(
        firmware=jnp.array([0.0, 1.0, 1.0])[:, None, None],
        floor_z=jnp.full((3, 1, 1), 0.05),
        restitution=jnp.full((3, 1, 1), 0.25),
        friction=jnp.full((3, 1, 1), 0.5),
    )
    states = sd.states.replace(
        pos=jnp.zeros((3, 1, 3)),
        quat=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (3, 1, 4)),
        vel=jnp.broadcast_to(jnp.array([1.0, 0.0, -1.0]), (3, 1, 3)),
    )
    sd = sd.replace(states=states, plugins=dict(sd.plugins, realistic=plugin))
    after = jax.jit(hardware_env._core.sim.step_pipeline["clip_floor_pos"])(sd)
    np.testing.assert_allclose(after.states.pos[1:, :, 2], 0.05)
    np.testing.assert_allclose(after.states.vel[1:, :, 2], 0.25)
    np.testing.assert_allclose(after.states.vel[1:, :, 0], 0.5)
    assert float(after.states.pos[0, 0, 2]) < 0.01
    assert float(after.states.vel[0, 0, 2]) <= 0


def test_internal_estimator_bias_changes_controller_but_not_true_quaternion(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    identity = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (3, 1, 4))
    zeros = jnp.zeros((3, 1, 3))
    p = sd.plugins["realistic"].replace(
        firmware=jnp.ones((3, 1, 1)),
        force_drop=jnp.ones((3, 1, 1)),
        motor_curve=jnp.broadcast_to(
            sd.plugins["realistic"].motor_curve[0:1], sd.plugins["realistic"].motor_curve.shape
        ),
        motor_scale=jnp.ones((3, 1, 4)),
        voltage=jnp.full((3, 1, 1), 4.0),
        compensation_voltage=jnp.full((3, 1, 1), 4.0),
        controller_bias=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.0]])[:, None],
        turn_bias=zeros,
        gyro_bias=zeros,
        bias_load=jnp.zeros((3, 1, 1)),
    )
    ac = sd.controls.attitude.replace(
        staged_cmd=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 0.5]), (3, 1, 4)),
        r_int_error=zeros,
        prev_ang_vel=zeros,
        ang_vel_des=zeros,
        staged_ang_vel_des=zeros,
    )
    sd = sd.replace(
        states=sd.states.replace(quat=identity, ang_vel=zeros),
        controls=sd.controls.replace(attitude=ac),
        plugins=dict(sd.plugins, realistic=p),
    )
    after = jax.jit(hardware_env._core.sim.step_pipeline["attitude_controller"])(sd)
    np.testing.assert_array_equal(after.states.quat, identity)
    np.testing.assert_array_equal(after.states.ang_vel, zeros)
    forces = np.asarray(after.plugins["realistic"].motor_force)
    np.testing.assert_allclose(forces[0], forces[2], atol=1e-7)
    assert np.max(np.abs(forces[1] - forces[0])) > 1e-4


def test_guard_keeps_official_start_and_gate_centers_feasible(hardware_env: Any):
    state = reset(hardware_env)
    data = state.pipeline_state
    profile = state.info["sim_to_real"]
    profile = dict(profile, margin=jnp.broadcast_to(jnp.array([0.10, 0.08, 0.0]), (3, 3)))
    assert not np.asarray(hardware_env._s2r.guard(data, profile)).any()
    # XY margins do not shrink vertical floor/takeoff tolerance.
    positions = jnp.broadcast_to(jnp.array([0.5, -1.0, -0.0005]), (3, 1, 3))
    assert not np.asarray(
        hardware_env._s2r.guard(
            data.replace(
                sim_data=data.sim_data.replace(states=data.sim_data.states.replace(pos=positions))
            ),
            dict(profile, airborne=jnp.zeros(3, bool)),
        )
    ).any()
    for gate_id in range(data.gates_pos.shape[1]):
        positions = data.gates_pos[:, gate_id, None]
        at_gate = data.replace(
            sim_data=data.sim_data.replace(states=data.sim_data.states.replace(pos=positions))
        )
        assert not np.asarray(hardware_env._s2r.guard(at_gate, profile)).any()
    positions = jnp.broadcast_to(jnp.array([2.49, 0.0, 0.5]), (3, 1, 3))
    near_boundary = data.replace(
        sim_data=data.sim_data.replace(states=data.sim_data.states.replace(pos=positions))
    )
    assert np.asarray(hardware_env._s2r.guard(near_boundary, profile)).all()


def test_correlated_wrench_does_not_accumulate_and_battery_evolves(tmp_path: Path):
    config = toml.loads(DEFAULT_CONFIG.read_text())
    config["env"]["disturbances"].pop("dynamics")
    config_path = tmp_path / "without_force_noise.toml"
    config_path.write_text(toml.dumps(config))
    env = make_env(config_path=config_path)
    try:
        sd = reset(env).pipeline_state.sim_data
        p = sd.plugins["realistic"].replace(
            com=jnp.full((3, 1, 3), 0.0003),
            gust=jnp.broadcast_to(jnp.array([0.003, 0.0, 0.0]), (3, 1, 3)),
            wake_coefficient=jnp.zeros((3, 1, 1)),
            wake=jnp.zeros((3, 1, 1)),
        )
        sd = sd.replace(
            states=sd.states.replace(
                rotor_vel=jnp.full((3, 1, 4), 15000.0),
                force=jnp.zeros((3, 1, 3)),
                torque=jnp.zeros((3, 1, 3)),
            ),
            plugins=dict(sd.plugins, realistic=p),
        )
        update = jax.jit(env._core.sim.step_pipeline["correlated_wrench"])
        first = update(sd)
        second = update(first)
        np.testing.assert_allclose(first.states.force, second.states.force, atol=1e-8)
        np.testing.assert_allclose(first.states.torque, second.states.torque, atol=1e-8)
        assert np.all(
            np.asarray(second.plugins["realistic"].charge)
            > np.asarray(first.plugins["realistic"].charge)
        )
        assert np.all(
            np.asarray(second.plugins["realistic"].voltage)
            < np.asarray(sd.plugins["realistic"].voltage)
        )
        assert np.all(
            np.asarray(first.plugins["realistic"].compensation_voltage)
            > np.asarray(first.plugins["realistic"].voltage)
        )
        assert np.all(
            np.asarray(second.plugins["realistic"].compensation_voltage)
            < np.asarray(first.plugins["realistic"].compensation_voltage)
        )
    finally:
        env._core.close()


def test_two_drone_realistic_jit_autoreset(tmp_path: Path):
    from brax.training.acme import running_statistics, specs

    from lsy_drone_racing.control.rl_race_multi import checkpoint
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
    from lsy_drone_racing.control.rl_race_multi.league import League
    from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
    from lsy_drone_racing.envs.race_core import build_action_space

    network = NetworkConfig((8,), (8,), hidden_size=8)
    nets = network.factory()(57, 4)
    params = (
        running_statistics.init_state(specs.Array((57,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    cfg = EnvConfig(
        max_episode_steps=4, hidden_size=8, sim_to_real=SimToRealConfig("realistic_mix", 0.0)
    )
    space = build_action_space("attitude", "cf21B_500", "first_principles")
    action = cfg.action.with_thrust_bounds(float(space.low[3]), float(space.high[3]))
    cfg = EnvConfig(max_episode_steps=4, hidden_size=8, action=action, sim_to_real=cfg.sim_to_real)
    path = tmp_path / "source.pkl"
    checkpoint.save(
        params, path, network=network.metadata(), env=asdict(cfg), stage="race", steps=0
    )
    weights = tmp_path / "empty_weights"
    weights.mkdir()
    league = League(
        str(path),
        network.metadata(),
        asdict(action),
        tmp_path / "league",
        capacity=2,
        weights_dir=str(weights),
    )
    env = MultiRaceEnv(2, cfg, league, nets, device="cpu", fixed_opponent=0)
    try:
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(17), 2))
        profile = state.info["sim_to_real"]
        assert profile["enabled"].shape == (2, 2)
        data = state.pipeline_state
        data = data.replace(
            steps=jnp.array([3, 0]),
            sim_data=data.sim_data.replace(
                states=data.sim_data.states.replace(
                    rotor_vel=jnp.full_like(data.sim_data.states.rotor_vel, 15000.0)
                )
            ),
        )
        after = jax.jit(env.step)(state.replace(pipeline_state=data), jnp.zeros((2, 4)))
        np.testing.assert_array_equal(after.done, [1.0, 0.0])
        for name in ("voltage", "roll_pitch_inertia", "motor_scale", "inference_base_ticks"):
            np.testing.assert_array_equal(after.info["sim_to_real"][name][1], profile[name][1])
        plugin = after.pipeline_state.sim_data.plugins["realistic"]
        assert plugin.command_queue.shape == (2, 2, 2, 4)
        np.testing.assert_array_equal(plugin.command_due[0], -100)
        np.testing.assert_array_equal(plugin.charge[0], 0.0)
        assert np.all(np.asarray(plugin.charge[1]) > 0)
        assert np.isfinite(after.obs).all()
        assert np.isfinite(after.info["opponent_obs"]).all()
    finally:
        env.close()


def test_full_pipeline_preserves_firmware_low_and_high_motor_force_targets(hardware_env: Any):
    """Upstream nominal RPM clipping must not undo the physical compensated motor map."""
    from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.actuator import (
        MIN_COMPENSATED_FORCE,
    )

    sd = reset(hardware_env).pipeline_state.sim_data
    p = sd.plugins["realistic"].replace(
        firmware=jnp.array([1.0, 0.0, 1.0])[:, None, None],
        force_drop=jnp.ones((3, 1, 1)),
        motor_curve=jnp.broadcast_to(
            sd.plugins["realistic"].motor_curve[0:1], sd.plugins["realistic"].motor_curve.shape
        )
        * jnp.array([1.0, 1.0, 1.4])[:, None, None],
        motor_scale=jnp.ones((3, 1, 4)),
        voltage=jnp.full((3, 1, 1), 4.0),
        compensation_voltage=jnp.full((3, 1, 1), 4.0),
        inference_ticks=jnp.zeros((3, 1, 1), jnp.int32),
        controller_bias=jnp.zeros((3, 1, 3)),
        turn_bias=jnp.zeros((3, 1, 3)),
        gyro_bias=jnp.zeros((3, 1, 3)),
        bias_load=jnp.zeros((3, 1, 1)),
        idle_force=jnp.zeros((3, 1, 1)),
    )
    commands = jnp.array([[0.4, -0.3, 0.1, 0.09], [0.4, -0.3, 0.1, 0.09], [0.0, 0.0, 0.0, 0.8]])[
        :, None
    ]
    sd = sd.replace(
        states=sd.states.replace(
            quat=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (3, 1, 4)),
            ang_vel=jnp.zeros((3, 1, 3)),
        ),
        plugins=dict(sd.plugins, realistic=p),
        controls=sd.controls.replace(attitude=sd.controls.attitude.replace(staged_cmd=commands)),
    )
    after = hardware_env._core.sim.build_step_fn()(sd, 1)
    rpm = np.asarray(after.controls.rotor_vel)
    c = np.asarray(after.params.rpm2thrust)
    target_force = c[..., 0] + c[..., 1] * rpm + c[..., 2] * rpm**2
    np.testing.assert_allclose(
        target_force[[0, 2]], np.asarray(after.plugins["realistic"].motor_force)[[0, 2]], atol=2e-6
    )
    assert np.min(target_force[0]) < MIN_COMPENSATED_FORCE * 0.8
    assert np.min(target_force[1]) >= MIN_COMPENSATED_FORCE - 1e-6
    assert np.max(target_force[1]) <= 0.2 + 1e-6
    assert np.min(target_force[2]) > 0.2
    # The target changes first. Actual rotor speed still follows through the original ODE.
    assert np.max(np.abs(np.asarray(after.states.rotor_vel)[2] - rpm[2])) > 100.0


def test_ground_training_guard_ignores_takeoff_but_includes_nominal_episodes(hardware_env: Any):
    """The floor clamp must not turn a delayed cold start into immediate episode failure."""
    state = reset(hardware_env)
    profile = dict(
        state.info["sim_to_real"],
        airborne=jnp.array([False, True, True]),
        enabled=jnp.array([True, True, False]),
        margin=jnp.zeros(3),
    )
    sd = state.pipeline_state.sim_data
    p = sd.plugins["realistic"].replace(floor_since_command=jnp.ones((3, 1, 1), bool))
    sd = sd.replace(
        plugins=dict(sd.plugins, realistic=p),
        states=sd.states.replace(pos=jnp.broadcast_to(jnp.array([0.5, -1.0, 0.05]), (3, 1, 3))),
    )
    guarded = hardware_env._s2r.guard(state.pipeline_state.replace(sim_data=sd), profile)
    np.testing.assert_array_equal(guarded[:, 0], [False, True, True])


def test_rotor_acceleration_and_deceleration_are_independent_and_do_not_compound(hardware_env: Any):
    """The two response hypotheses must affect the corresponding motor motion only."""
    from crazyflow.sim.dynamics import first_principles_dynamics

    state = reset(hardware_env)
    profile = dict(
        state.info["sim_to_real"],
        rate=jnp.ones(3),
        accel_scale=jnp.ones(3),
        decel_scale=jnp.ones(3),
    )
    data = hardware_env._s2r.apply(state.pipeline_state, profile)
    slower = hardware_env._s2r.apply(data, dict(profile, accel_scale=jnp.full(3, 0.5)))
    faster_brake = hardware_env._s2r.apply(data, dict(profile, decel_scale=jnp.full(3, 2.0)))
    repeated = hardware_env._s2r.apply(faster_brake, dict(profile, decel_scale=jnp.full(3, 2.0)))
    np.testing.assert_array_equal(
        faster_brake.sim_data.params.rotor_dyn_coef, repeated.sim_data.params.rotor_dyn_coef
    )
    np.testing.assert_array_equal(faster_brake.sim_data.params.J, repeated.sim_data.params.J)

    def acceleration(d: Any, requested: float) -> np.ndarray:
        sd = d.sim_data
        sd = sd.replace(
            states=sd.states.replace(rotor_vel=jnp.full_like(sd.states.rotor_vel, 15000.0)),
            controls=sd.controls.replace(rotor_vel=jnp.full_like(sd.controls.rotor_vel, requested)),
        )
        return np.asarray(first_principles_dynamics(sd).rotor_acc)

    up, down = acceleration(data, 16000.0), acceleration(data, 14000.0)
    assert np.all(up > 0) and np.all(down < 0)
    np.testing.assert_allclose(acceleration(slower, 16000.0), 0.5 * up, rtol=2e-6)
    np.testing.assert_allclose(acceleration(slower, 14000.0), down, rtol=2e-6)
    np.testing.assert_allclose(acceleration(faster_brake, 16000.0), up, rtol=2e-6)
    np.testing.assert_allclose(acceleration(faster_brake, 14000.0), 2 * down, rtol=2e-6)


@pytest.mark.parametrize("single", [True, False])
def test_fractional_observation_age_follows_fresh_filter_and_resets_independently(single: bool):
    """A 10ms common age must not recursively re-filter already aged measurements."""
    from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        SimToReal as Single,
    )
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        SimToReal as Multi,
    )

    if single:
        from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.plant import (
            RealisticPlant,
        )
    else:
        from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.plant import (
            RealisticPlant,
        )

    wrapper = object.__new__(Single if single else Multi)
    wrapper.n = 2
    wrapper.drones = 2
    wrapper.config = SimToRealConfig("realistic_mix", 0.0)
    plant = object.__new__(RealisticPlant)
    plant.n, plant.d, plant.single, plant.recurrent = 2, 1 if single else 2, single, not single
    plant.inference_ticks = 1 if single else 9
    plant.shape = (2,) if single else (2, 2)
    wrapper._plant = plant
    leading = plant.shape

    def raw_snapshot(x: float, omega: float, negative_quat: bool = False) -> dict:
        q = np.array([0.0, 0.0, np.sin(0.1 * x), np.cos(0.1 * x)])
        if negative_quat:
            q = -q
        return dict(
            pos=jnp.broadcast_to(jnp.array([x, 0.0, 0.4]), leading + (3,)),
            vel=jnp.broadcast_to(jnp.array([2 * x, 0.0, 0.0]), leading + (3,)),
            quat=jnp.broadcast_to(jnp.asarray(q), leading + (4,)),
            ang_vel=jnp.full(leading + (3,), omega),
        )

    current = raw_snapshot(0.0, 0.0)
    state = wrapper.update(None, current, jnp.ones(2, bool), jax.random.PRNGKey(1))
    state.update(
        tau=jnp.full(leading, 0.07),
        observation_age_s=jnp.full(leading, 0.01),
        rate_age_s=jnp.full(leading, 0.015),
    )
    base = np.asarray(state["inference_base_ticks"])
    alpha = 1 - np.exp(-0.02 / 0.07)
    previous_filtered = 0.0
    for k in range(1, 7):
        current = raw_snapshot(float(k), 1.0, negative_quat=k % 2 == 0)
        state = wrapper.update(state, current, jnp.zeros(2, bool), jax.random.PRNGKey(k + 1))
        expected_filtered = 1 - (1 - alpha) ** k
        expected_omega = 0.25 * expected_filtered + 0.75 * previous_filtered
        np.testing.assert_allclose(state["omega_filtered"], expected_filtered, rtol=2e-6)
        np.testing.assert_allclose(state["omega"], expected_omega, rtol=2e-6)
        observed = wrapper.observe(current, state)
        np.testing.assert_allclose(observed["pos"][..., 0], k - 0.5, rtol=1e-6)
        np.testing.assert_allclose(observed["vel"][..., 0], 2 * k - 1, rtol=1e-6)
        np.testing.assert_array_equal(state["raw_pos"][..., 0], k)
        np.testing.assert_array_equal(current["pos"][..., 0], k)
        q_expected = np.array([0.0, 0.0, np.sin(0.1 * (k - 0.5)), np.cos(0.1 * (k - 0.5))])
        dot = np.sum(np.asarray(observed["quat"]) * q_expected, axis=-1)
        np.testing.assert_allclose(np.abs(dot), 1.0, atol=2e-6)
        np.testing.assert_allclose(jnp.linalg.norm(observed["quat"], axis=-1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(state["inference_base_ticks"], base)
        previous_filtered = expected_filtered

    before = state
    if not single:
        frozen = wrapper.update(
            state,
            raw_snapshot(99.0, 7.0),
            jnp.zeros(2, bool),
            jax.random.PRNGKey(80),
            advance=False,
        )
        for name in (
            "omega",
            "omega_filtered",
            "raw_pos",
            "raw_vel",
            "raw_quat",
            "observed_pos",
            "observed_vel",
            "observed_quat",
            "age",
            "inference_ticks",
        ):
            np.testing.assert_array_equal(frozen[name], before[name])
        state = frozen
    reset_raw = {k: v.at[0].set(raw_snapshot(99.0, 7.0)[k][0]) for k, v in current.items()}
    kwargs = {} if single else dict(advance=False)
    after = wrapper.update(
        state, reset_raw, jnp.array([True, False]), jax.random.PRNGKey(99), **kwargs
    )
    for name in ("pos", "vel", "quat"):
        np.testing.assert_array_equal(after["raw_" + name][0], reset_raw[name][0])
        np.testing.assert_array_equal(after["observed_" + name][0], reset_raw[name][0])
    np.testing.assert_array_equal(after["omega"][0], 7.0)
    np.testing.assert_array_equal(after["omega_filtered"][0], 7.0)
    np.testing.assert_array_equal(after["age"][0], 0.0)
    if not single:
        for name in (
            "omega",
            "omega_filtered",
            "raw_pos",
            "raw_vel",
            "raw_quat",
            "observed_pos",
            "observed_vel",
            "observed_quat",
            "age",
            "inference_ticks",
        ):
            np.testing.assert_array_equal(after[name][1], before[name][1])
    else:
        np.testing.assert_allclose(after["omega_filtered"][1], 1 - (1 - alpha) ** 7, rtol=2e-6)


@pytest.mark.parametrize("family, ticks", [("mlp", 1), ("lstm", 9)])
def test_default_inference_age_is_constant_across_policy_steps(family: str, ticks: int):
    env = make_env(family, steps=20)
    try:
        state = reset(env)
        step = jax.jit(env.step)
        for _ in range(3):
            np.testing.assert_array_equal(state.info["sim_to_real"]["inference_ticks"], ticks)
            state = step(state, jnp.zeros((3, 4)))
    finally:
        env._core.close()


def test_drag_override_is_absolute_and_short_pose_noise_resets(hardware_env: Any):
    state = reset(hardware_env)
    profile = dict(state.info["sim_to_real"])
    profile["drag_scale"] = jnp.broadcast_to(jnp.array([1.2, 1.0, 0.95]), (3, 3))
    profile["controller_noise"] = jnp.full((3, 3), 0.02)
    once = hardware_env._s2r.apply(state.pipeline_state, profile)
    twice = hardware_env._s2r.apply(once, profile)
    np.testing.assert_allclose(once.sim_data.params.drag_matrix, twice.sim_data.params.drag_matrix)
    np.testing.assert_allclose(
        twice.sim_data.plugins["realistic"].controller_bias[:, 0], profile["controller_bias"] + 0.02
    )
    raw = {k: profile["raw_" + k] for k in ("pos", "vel", "quat")}
    raw["ang_vel"] = profile["omega"]
    new = hardware_env._s2r.update(
        profile, raw, jnp.array([True, False, False]), jax.random.PRNGKey(31)
    )
    np.testing.assert_array_equal(new["controller_noise"][0], 0)


def test_nominal_episode_cannot_collect_reward_after_a_floor_bounce():
    """Clean-physics mixture episodes must terminate instead of exploiting floor clipping."""
    env = make_env(probability=1.0, steps=20)
    try:
        state = reset(env)
        sd = state.pipeline_state.sim_data
        state = state.replace(
            pipeline_state=state.pipeline_state.replace(
                sim_data=sd.replace(
                    states=sd.states.replace(
                        pos=sd.states.pos.at[..., 2].set(0.055),
                        vel=sd.states.vel.at[..., 2].set(-0.5),
                    )
                )
            ),
            info=dict(
                state.info, sim_to_real=dict(state.info["sim_to_real"], airborne=jnp.ones(3, bool))
            ),
        )
        after = jax.jit(env.step)(state, jnp.zeros((3, 4)))
        np.testing.assert_array_equal(after.done, 1)
        np.testing.assert_array_equal(after.metrics["crashed"], 1)
        # A fresh ground start is unlatched; a fresh path start is already airborne.
        np.testing.assert_array_equal(
            after.info["sim_to_real"]["airborne"],
            np.asarray(after.pipeline_state.sim_data.states.pos[:, 0, 2]) > 0.25,
        )
    finally:
        env._core.close()


@pytest.mark.parametrize("family", ["mlp", "lstm"])
def test_nominal_evaluation_keeps_floor_guard_and_saved_delay(family: str):
    if family == "lstm":
        from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
            SimToRealConfig as Config,
        )
    else:
        Config = SimToRealConfig
    saved = Config("realistic_mix", 0.5, inference_delay_ms=18)
    nominal = saved.for_evaluation("none", 0)
    assert nominal.preset == "realistic_mix" and nominal.nominal_prob == 1
    assert nominal.inference_delay_ms == 18
    assert nominal.boundary_margin_xy == (0.0, 0.0)
    assert saved.for_evaluation().boundary_margin_xy == (0.0, 0.0)
    assert saved.for_evaluation("realistic_mix", 0).boundary_margin_xy == (0.0, 0.0)
    assert saved.for_evaluation("realistic_mix", 0).nominal_prob == 0


@pytest.mark.parametrize("family", ["mlp", "lstm"])
def test_training_boundary_is_episode_fixed_but_evaluation_uses_real_bounds(family: str):
    training = make_env(family, probability=1.0, steps=20)
    evaluation = make_env(family, probability=1.0, steps=20, boundary_margin_xy=(0.0, 0.0))
    try:
        state, eval_state = reset(training), reset(evaluation)
        profile = state.info["sim_to_real"]
        margins = np.asarray(profile["margin"])
        assert np.all(margins[..., :2] > 0)
        assert np.all(margins <= np.array([0.10, 0.08, 0.0]) + 1e-8)
        np.testing.assert_array_equal(margins[..., 2], 0)
        np.testing.assert_array_equal(eval_state.info["sim_to_real"]["margin"], 0)
        step = jax.jit(training.step)
        next_state = step(state, jnp.zeros((3, 4)))
        np.testing.assert_array_equal(next_state.info["sim_to_real"]["margin"], margins)

        # A point inside the real room but outside the reduced training box
        # must pay a crash only in training, including nominal-physics worlds.
        positions = jnp.array([[2.45, 0.0, 0.5], [-2.45, 0.0, 0.5], [0.0, 1.70, 0.5]])
        data = state.pipeline_state
        data = data.replace(
            sim_data=data.sim_data.replace(
                states=data.sim_data.states.replace(pos=positions[:, None])
            )
        )
        maximum = jnp.broadcast_to(jnp.array([0.10, 0.08, 0.0]), profile["margin"].shape)
        inside_real = dict(profile, margin=jnp.zeros_like(maximum))
        assert np.asarray(training._s2r.guard(data, dict(profile, margin=maximum))).all()
        assert not np.asarray(training._s2r.guard(data, inside_real)).any()
        state = state.replace(
            pipeline_state=data, info=dict(state.info, sim_to_real=dict(profile, margin=maximum))
        )
        crashed = step(state, jnp.zeros((3, 4)))
        np.testing.assert_array_equal(crashed.metrics["crashed"], 1)
        np.testing.assert_array_equal(crashed.metrics["r_crash"], -training.cfg.reward.crash)
        eval_data = eval_state.pipeline_state
        eval_state = eval_state.replace(
            pipeline_state=eval_data.replace(
                sim_data=eval_data.sim_data.replace(
                    states=eval_data.sim_data.states.replace(pos=positions[:, None])
                )
            )
        )
        continued = jax.jit(evaluation.step)(eval_state, jnp.zeros((3, 4)))
        np.testing.assert_array_equal(continued.metrics["crashed"], 0)
    finally:
        training._core.close()
        evaluation._core.close()


def test_turn_com_torque_scales_with_filtered_angular_load(hardware_env: Any):
    sd = reset(hardware_env).pipeline_state.sim_data
    load = jnp.array([0.0, 0.5, 1.0])[:, None, None]
    p = sd.plugins["realistic"].replace(
        com=jnp.zeros((3, 1, 3)),
        com_turn=jnp.broadcast_to(jnp.array([0.001, 0.0, 0.0]), (3, 1, 3)),
        bias_load=load,
        last_torque=jnp.zeros((3, 1, 3)),
    )
    sd = sd.replace(
        states=sd.states.replace(
            quat=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (3, 1, 4)),
            ang_vel=jnp.zeros((3, 1, 3)),
            rotor_vel=jnp.full((3, 1, 4), 15000.0),
            torque=jnp.zeros((3, 1, 3)),
        ),
        plugins=dict(sd.plugins, realistic=p),
    )
    updated = jax.jit(hardware_env._core.sim.step_pipeline["correlated_wrench"])(sd)
    c = sd.params.rpm2thrust
    rpm = sd.states.rotor_vel
    lift = jnp.sum(c[..., 0] + c[..., 1] * rpm + c[..., 2] * rpm**2, axis=-1)
    np.testing.assert_allclose(
        updated.plugins["realistic"].last_torque[..., 1],
        0.001 * load[..., 0] * lift,
        rtol=2e-6,
        atol=1e-9,
    )
    np.testing.assert_allclose(updated.plugins["realistic"].last_torque[..., 0], 0, atol=1e-9)
