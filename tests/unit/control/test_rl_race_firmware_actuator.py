"""Physical invariants for nonlinear brushless allocation and post-compensation limits."""

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.rl_race.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.actuator import (
    firmware_motor_map,
    motor_force_to_voltage,
    raw_pwm_to_actual_forces,
    voltage_to_motor_force,
)


def test_inverse_cubic_is_finite_and_roundtrips_in_calibrated_range():
    forces = jnp.linspace(0.021362631, 0.6, 100)
    volts = jax.jit(motor_force_to_voltage)(forces)
    assert np.isfinite(volts).all()
    np.testing.assert_allclose(voltage_to_motor_force(volts), forces, atol=3e-6)


def test_idle_is_post_compensation_pwm_and_is_not_a_fixed_force_floor():
    raw = jnp.array([[0.0, 6999.0, 7000.0, 9000.0]])
    actual = raw_pwm_to_actual_forces(raw, jnp.array([3.7]))
    np.testing.assert_array_equal(actual["motor_pwm"][0, :2], 7000.0)
    assert np.all(np.asarray(actual["motor_force"][0, :2]) < 0.005)
    assert float(actual["motor_force"][0, 2]) > 0.02
    lower_voltage = raw_pwm_to_actual_forces(raw, jnp.array([3.0]))
    assert float(lower_voltage["motor_force"][0, 0]) < float(actual["motor_force"][0, 0])


def test_common_mode_caps_after_voltage_compensation_and_reduces_lift():
    args = (jnp.array([65535.0]), jnp.array([[32000.0, 32000.0, 0.0]]), jnp.array([3.0]))
    common = jax.jit(firmware_motor_map)(*args)
    separate = firmware_motor_map(*args, common_mode_cap=False)
    assert common["saturated"].all()
    np.testing.assert_allclose(jnp.max(common["motor_pwm"], axis=-1), 65535.0)
    assert np.all(np.asarray(common["motor_pwm"]) >= 7000.0)
    assert float(common["motor_force"].sum()) < float(separate["motor_force"].sum())


def test_body_and_logged_torque_frames_match_and_nominal_unsaturated_force_is_linear():
    t, legacy, v = jnp.array([45000.0]), jnp.array([[5000.0, -2000.0, 3000.0]]), jnp.array([4.0])
    logged = firmware_motor_map(t, legacy, v, body_frame=False)
    body = firmware_motor_map(t, legacy * jnp.array([1.0, -1.0, -1.0]), v, body_frame=True)
    np.testing.assert_array_equal(logged["raw_pwm"], body["raw_pwm"])
    assert not logged["saturated"].any()
    np.testing.assert_allclose(logged["motor_force"], logged["requested_force"], atol=3e-6)
