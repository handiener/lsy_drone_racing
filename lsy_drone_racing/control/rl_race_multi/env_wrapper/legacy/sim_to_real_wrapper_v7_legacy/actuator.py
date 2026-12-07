"""Fixed firmware compensation and fitted physical motor output.

The map follows the publicly documented Crazyflie 2.1 Brushless equations; the device
firmware revision is unknown. Its predicted PWM must be checked against recorded outputs.
"""

from typing import Any

import jax.numpy as jnp

from .calibration import MOTOR_VOLTAGE_KNOTS

VOLTAGE_THRUST_CURVE = (
    -0.014058926705279723,
    0.04265273261724981,
    0.0018327760144017432,
    0.0020576974784587178,
)
MIN_COMPENSATED_FORCE = 0.02136263065537499


def physical_motor_force(voltage: Any, motor_curve: Any) -> Any:
    """Evaluate an episode's monotone measured curve for its four motors.

    Curve knots append one axis to the world/drone shape. Voltage appends
    the four-motor axis. Correlated knot samples preserve the measured shape.
    """
    knots = jnp.asarray(MOTOR_VOLTAGE_KNOTS)
    widths = jnp.diff(knots)
    slopes = jnp.diff(jnp.asarray(motor_curve), axis=-1) / widths
    intervals = jnp.clip(jnp.asarray(voltage)[..., None] - knots[:-1], 0.0, widths)
    return jnp.sum(intervals * slopes[..., None, :], axis=-1)


def voltage_to_motor_force(voltage: Any, coefficients: Any = VOLTAGE_THRUST_CURVE) -> Any:
    """Return nonnegative per-motor force from the brushless voltage polynomial."""
    c = jnp.asarray(coefficients)
    v = jnp.maximum(jnp.asarray(voltage), 0.0)
    return jnp.maximum(((c[..., 3] * v + c[..., 2]) * v + c[..., 1]) * v + c[..., 0], 0.0)


def motor_force_to_voltage(force: Any, coefficients: Any = VOLTAGE_THRUST_CURVE) -> Any:
    """Invert the monotonic brushless polynomial using bounded monotonic bisection."""
    c = jnp.asarray(coefficients)
    f = jnp.maximum(jnp.asarray(force), 0.0)

    lower, upper = jnp.zeros_like(f), jnp.full_like(f, 8.0)
    # Fixed unrolling allows XLA to fuse this elementwise map into the controller.
    for _ in range(20):
        v = (lower + upper) * 0.5
        value = ((c[..., 3] * v + c[..., 2]) * v + c[..., 1]) * v + c[..., 0]
        below = value < f
        lower, upper = jnp.where(below, v, lower), jnp.where(below, upper, v)
    return (lower + upper) * 0.5


def raw_pwm_to_actual_forces(
    raw_pwm: Any,
    vbat: Any,
    *,
    common_mode_cap: bool = True,
    battery_compensation: bool = True,
    max_force_per_motor: float = 0.2,
    idle_pwm: float = 7000.0,
    min_compensated_force: float = MIN_COMPENSATED_FORCE,
    coefficients: Any = VOLTAGE_THRUST_CURVE,
    compensation_voltage: Any = None,
    motor_curve: Any = None,
) -> dict:
    """Apply brushless voltage compensation, PWM limits, then the physical force curve.

    ``vbat`` is raw battery voltage; ``compensation_voltage`` is its firmware-filtered
    counterpart. Optional ``motor_curve`` selects the fitted physical forward map.
    Raw motor PWM appends a four-motor axis to the leading shape. Positive
    collective may mix below the unique-inverse threshold; those motors receive
    zero before the post-compensation PWM idle floor is applied.
    """
    raw_pwm = jnp.asarray(raw_pwm)
    voltage = jnp.asarray(vbat)
    compensated_voltage = (
        voltage if compensation_voltage is None else jnp.asarray(compensation_voltage)
    )
    requested_force = raw_pwm / 65535.0 * max_force_per_motor
    if battery_compensation:
        requested_voltage = motor_force_to_voltage(requested_force, coefficients)
        uncapped_pwm = (
            requested_voltage / jnp.maximum(compensated_voltage[..., None], 2.0) * 65535.0
        )
        uncapped_pwm = jnp.where(
            (requested_force >= min_compensated_force) & (compensated_voltage[..., None] >= 2.0),
            uncapped_pwm,
            0.0,
        )
    else:
        uncapped_pwm = raw_pwm
    reduction = jnp.maximum(jnp.max(uncapped_pwm, axis=-1, keepdims=True) - 65535.0, 0.0)
    adjusted = uncapped_pwm - reduction if common_mode_cap else uncapped_pwm
    motor_pwm = jnp.clip(adjusted, idle_pwm, 65535.0)
    physical_voltage = motor_pwm / 65535.0 * voltage[..., None]
    motor_force = (
        voltage_to_motor_force(physical_voltage, coefficients)
        if motor_curve is None
        else physical_motor_force(physical_voltage, motor_curve)
    )
    return dict(
        raw_pwm=raw_pwm,
        requested_force=requested_force,
        uncapped_pwm=uncapped_pwm,
        motor_pwm=motor_pwm,
        motor_force=motor_force,
        motor_voltage=physical_voltage,
        common_reduction=reduction[..., 0],
        saturated=reduction[..., 0] > 0.0,
    )


def firmware_motor_map(
    collective_pwm: Any,
    torque_pwm: Any,
    vbat: Any,
    *,
    body_frame: bool = True,
    common_mode_cap: bool = True,
    battery_compensation: bool = True,
    max_force_per_motor: float = 0.2,
    idle_pwm: float = 7000.0,
    min_compensated_force: float = MIN_COMPENSATED_FORCE,
    coefficients: Any = VOLTAGE_THRUST_CURVE,
    compensation_voltage: Any = None,
    motor_curve: Any = None,
) -> dict:
    """Map collective/torque PWM through battery compensation and output limits.

    ``collective_pwm`` and ``vbat`` have matching leading shapes; ``torque_pwm``
    appends the three angular axes. If ``body_frame=True`` torque signs use the
    standard simulator body axes. With False they use logged ``ctrlMel.cmd_*``.
    The idle limit is a PWM floor AFTER compensation, not a force floor.
    """
    collective = jnp.asarray(collective_pwm)
    torque = jnp.asarray(torque_pwm)
    voltage = jnp.asarray(vbat)
    # Firmware integer control outputs and half-roll/pitch allocation.
    pwm_torque = torque * jnp.asarray([1.0, -1.0, -1.0]) if body_frame else torque
    pwm_torque = jnp.trunc(jnp.clip(pwm_torque, -32000.0, 32000.0))
    roll = jnp.trunc(pwm_torque[..., 0] / 2.0)
    pitch = jnp.trunc(pwm_torque[..., 1] / 2.0)
    yaw = pwm_torque[..., 2]
    differential = jnp.stack(
        (-roll + pitch + yaw, -roll - pitch - yaw, roll - pitch + yaw, roll + pitch - yaw), axis=-1
    )
    raw_pwm = collective[..., None] + differential
    return raw_pwm_to_actual_forces(
        raw_pwm,
        voltage,
        common_mode_cap=common_mode_cap,
        battery_compensation=battery_compensation,
        max_force_per_motor=max_force_per_motor,
        idle_pwm=idle_pwm,
        min_compensated_force=min_compensated_force,
        coefficients=coefficients,
        compensation_voltage=compensation_voltage,
        motor_curve=motor_curve,
    )
