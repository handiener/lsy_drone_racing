"""Measured capacity, episode uncertainty and independent-stack contracts."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_compensated_pwm_preserves_hover_and_limits_full_command_by_voltage(family: str):
    actuator = importlib.import_module(
        f"lsy_drone_racing.control.{family}.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.actuator"
    )
    requests = jnp.array([0.43 / 0.8, 1.0, 1.0])[:, None] * jnp.ones((3, 4)) * 65535
    result = jax.jit(actuator.raw_pwm_to_actual_forces)(requests, jnp.array([3.6, 2.8, 3.6]))
    force = result["motor_force"].sum(axis=1)
    np.testing.assert_allclose(force[jnp.array([0, 2])], [0.43, 0.8], atol=2e-6)
    assert 0.61 < float(force[1]) < 0.69
    assert np.asarray(result["saturated"]).tolist() == [False, True, False]


@pytest.mark.parametrize("shape", [(4096,), (2048, 2)])
def test_bounded_variation_preserves_nominal_parameters(shape: tuple):
    from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        prior,
    )
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        prior as other,
    )

    enabled = jnp.arange(np.prod(shape)).reshape(shape) % 4 != 0
    sample = dict(enabled=enabled)
    for fields in prior.GROUPS.values():
        for name, (_, _, _, _, width) in fields.items():
            dims = shape if width == 1 else shape + (width,)
            sample[name] = jnp.full(dims, 0.123)
    for name in prior.FIXED:
        sample[name] = jnp.full(shape, 0.123)
    result = jax.jit(prior.sample_parameters)(sample, jax.random.PRNGKey(22))
    duplicate = jax.jit(other.sample_parameters)(sample, jax.random.PRNGKey(22))
    for name in result:
        np.testing.assert_array_equal(result[name], duplicate[name])
        np.testing.assert_array_equal(result[name][~enabled], sample[name][~enabled])
    for fields in prior.GROUPS.values():
        for name, (center, std, low, high, _) in fields.items():
            data = np.asarray(result[name][enabled])
            assert data.min() >= low - 1e-7 and data.max() <= high + 1e-7
            assert abs(float(data.mean()) - center) < 0.08 * std


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_fitted_curve_changes_physical_force_without_recalibrating_firmware_pwm(family: str):
    prefix = f"lsy_drone_racing.control.{family}.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy"
    actuator = importlib.import_module(prefix + ".actuator")
    calibration = importlib.import_module(prefix + ".calibration")
    curve = jnp.mean(jnp.asarray(calibration.MOTOR_FORCE_PROFILES), axis=0)
    raw = jnp.full((2, 4), 65535.0)
    voltage = jnp.array([3.8, 4.2])
    reference = actuator.raw_pwm_to_actual_forces(raw, voltage)
    physical = jax.jit(actuator.raw_pwm_to_actual_forces)(raw, voltage, motor_curve=curve)
    np.testing.assert_array_equal(physical["motor_pwm"], reference["motor_pwm"])
    np.testing.assert_array_equal(physical["saturated"], reference["saturated"])
    total = np.asarray(physical["motor_force"].sum(axis=-1))
    assert np.all((total > 0.55) & (total < 0.75))
    np.testing.assert_allclose(total[0], total[1], atol=2e-6)

    stronger = actuator.raw_pwm_to_actual_forces(raw, voltage, motor_curve=curve * 1.1)
    np.testing.assert_allclose(stronger["motor_force"], physical["motor_force"] * 1.1, atol=2e-6)
    np.testing.assert_array_equal(stronger["motor_pwm"], physical["motor_pwm"])


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_compensation_uses_filtered_voltage_and_physics_uses_raw_voltage(family: str):
    prefix = f"lsy_drone_racing.control.{family}.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy"
    actuator = importlib.import_module(prefix + ".actuator")
    calibration = importlib.import_module(prefix + ".calibration")
    curve = jnp.mean(jnp.asarray(calibration.MOTOR_FORCE_PROFILES), axis=0)
    raw = jnp.full((2, 4), 45000.0)
    result = jax.jit(actuator.raw_pwm_to_actual_forces)(
        raw, jnp.array([3.0, 4.0]), compensation_voltage=jnp.full(2, 4.0), motor_curve=curve
    )
    np.testing.assert_array_equal(result["motor_pwm"][0], result["motor_pwm"][1])
    np.testing.assert_allclose(result["motor_voltage"][0], 0.75 * result["motor_voltage"][1])
    assert float(result["motor_force"][0].sum()) < float(result["motor_force"][1].sum())


@pytest.mark.parametrize("shape", [(4096,), (2048, 2)])
def test_fitted_episode_curves_are_monotone_and_battery_parameters_stay_joint(shape: tuple):
    from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        prior,
    )
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy import (
        prior as other,
    )

    enabled = jnp.arange(np.prod(shape)).reshape(shape) % 4 != 0
    sample = jax.jit(prior.sample_episode, static_argnums=2)(enabled, jax.random.PRNGKey(22), 1)
    duplicate = jax.jit(other.sample_episode, static_argnums=2)(enabled, jax.random.PRNGKey(22), 1)
    for name in sample:
        np.testing.assert_array_equal(sample[name], duplicate[name])
    curves = np.asarray(sample["motor_curve"])
    assert np.all(np.diff(curves, axis=-1) >= -1e-7)
    np.testing.assert_array_equal(curves[..., 0], 0)
    np.testing.assert_array_equal(curves[~enabled], 0)
    np.testing.assert_array_equal(sample["resistance"][~enabled], 0)
    np.testing.assert_array_equal(sample["discharge"][~enabled], 0)
    np.testing.assert_array_equal(sample["voltage"][~enabled], 4.0)
    voltage = np.asarray(sample["voltage"])[enabled]
    resistance = np.asarray(sample["resistance"])[enabled]
    assert np.corrcoef(voltage, resistance)[0, 1] < -0.8
    assert np.all(np.asarray(sample["initial_compensation_voltage"])[enabled] >= voltage)
    inertia = np.concatenate(
        (np.asarray(sample["roll_pitch_inertia"]), np.asarray(sample["yaw_inertia"])[..., None]),
        axis=-1,
    )
    np.testing.assert_array_equal(inertia[~enabled], 1.0)
    assert np.all((inertia[enabled] >= 0.9) & (inertia[enabled] <= 1.1))
    np.testing.assert_allclose(inertia[enabled].mean(axis=0), 1.0, atol=0.005)
