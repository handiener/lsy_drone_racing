"""Brushless battery compensation and post-compensation motor allocation hypotheses.

The map follows the publicly documented Crazyflie 2.1 Brushless equations; the device
firmware revision is unknown. Its predicted PWM must be checked against recorded outputs.
"""

from typing import Any

import jax.numpy as jnp

from .prior import REFERENCE_VOLTAGE

VOLTAGE_THRUST_CURVE = (
    -0.014058926705279723,
    0.04265273261724981,
    0.0018327760144017432,
    0.0020576974784587178,
)
MIN_COMPENSATED_FORCE = 0.02136263065537499


def available_thrust(reference: Any, voltage: Any, slope: Any, charge: Any, fade: Any) -> Any:
    """Total reachable thrust in N; the reference is the loaded 3.2 V plateau."""
    return jnp.clip(
        reference + slope * (voltage - REFERENCE_VOLTAGE) - fade * charge,
        0.50,
        jnp.maximum(0.70, reference),
    )


def limit_motor_forces(force: Any, total_limit: Any, motor_scale: Any) -> Any:
    """Apply a common force-space reduction before the rotor ODE, retaining torque headroom.

    This is an output-capacity approximation, not a second actor command scaling.
    It preserves motor force differences until a lower bound is reached.
    """
    health = motor_scale / jnp.mean(motor_scale, axis=-1, keepdims=True)
    maximum = total_limit / 4 * health
    reduction = jnp.maximum(jnp.max(force - maximum, axis=-1, keepdims=True), 0.0)
    return jnp.clip(force - reduction, 0.0, maximum)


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
) -> dict:
    """Apply brushless voltage compensation, PWM limits, then the physical force curve.

    Raw motor PWM appends a four-motor axis to ``vbat``'s leading shape. Positive
    collective may mix below the unique-inverse threshold; those motors receive
    zero before the post-compensation PWM idle floor is applied.
    """
    raw_pwm = jnp.asarray(raw_pwm)
    voltage = jnp.asarray(vbat)
    requested_force = raw_pwm / 65535.0 * max_force_per_motor
    if battery_compensation:
        requested_voltage = motor_force_to_voltage(requested_force, coefficients)
        uncapped_pwm = requested_voltage / jnp.maximum(voltage[..., None], 2.0) * 65535.0
        uncapped_pwm = jnp.where(
            (requested_force >= min_compensated_force) & (voltage[..., None] >= 2.0),
            uncapped_pwm,
            0.0,
        )
    else:
        uncapped_pwm = raw_pwm
    reduction = jnp.maximum(jnp.max(uncapped_pwm, axis=-1, keepdims=True) - 65535.0, 0.0)
    adjusted = uncapped_pwm - reduction if common_mode_cap else uncapped_pwm
    motor_pwm = jnp.clip(adjusted, idle_pwm, 65535.0)
    physical_voltage = motor_pwm / 65535.0 * voltage[..., None]
    motor_force = voltage_to_motor_force(physical_voltage, coefficients)
    return dict(
        raw_pwm=raw_pwm,
        requested_force=requested_force,
        uncapped_pwm=uncapped_pwm,
        motor_pwm=motor_pwm,
        motor_force=motor_force,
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
    )
