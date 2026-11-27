"""Crazyflie 2.1 Brushless firmware: motor mixing, battery compensation and cap.

Re-implementation of the chain from the controller output to the motor PWM in
bitcraze/crazyflie-firmware (master, read 2026-11-27, GPLv3):

- ``stabilizer.c`` ``controlMotors``: ``powerDistribution`` -> ``batteryCompensation`` ->
  ``powerDistributionCap`` -> ``motorsSetRatio``. ``motor.m1..m4`` log the result.
- ``power_distribution_quadrotor.c`` ``powerDistributionLegacy`` (Mellinger sets
  ``controlModeLegacy``) and ``powerDistributionCap``: if the highest motor exceeds 65535, the
  excess is subtracted from all four (attitude kept), then every motor is raised to at least
  the idle thrust.
- ``motors.c`` ``motorsCompensateBatteryVoltage``: inverts the cubic motor model
  ``T(V) = T0 + T1 V + T2 V^2 + T3 V^3`` (per motor, motor voltage V) so that a motor command
  ``c`` yields ``c / 65535 * THRUST_MAX``, and returns ``65535 * V_motor / V_supply``. The supply
  voltage is low-pass filtered with ``b = 0.01`` per 1 kHz step (about 100 ms), starting at 4.2 V.
- Constants from ``platform_defaults_cf21bl.h``; ``CONFIG_ENABLE_THRUST_BAT_COMPENSATED``
  defaults to y for CF21BL, ``CONFIG_MOTORS_DEFAULT_IDLE_THRUST`` to 7000.

In attitude mode the firmware passes the commanded collective PWM through unchanged
(``thrust = setpoint->thrust``), so ``ctrlMel.cmd_thrust`` equals the host command.

All functions take an array namespace ``xp`` (``numpy`` or ``jax.numpy``) so the same code
serves the log analysis and the simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

PWM_MAX = 65535.0
IDLE_THRUST = 7000.0
THRUST_MAX = 0.2  # N per motor (CONFIG_THRUST_BAT_COMPENSATION_MAX_THRUST = 200 mN)
THRUST_MIN = 0.02136263065537499  # N per motor
VMOTOR2THRUST = (
    -0.014058926705279723,
    0.04265273261724981,
    0.0018327760144017432,
    0.0020576974784587178,
)
SUPPLY_FILTER_TAU = -1e-3 / np.log(1 - 0.01)  # s, b = 0.01 per 1 ms step
SUPPLY_INIT = 4.2  # V, initial value of the static filter state after boot

NDArrayLike = Any  # numpy array or anything np.asarray accepts


def motor_thrust(v_motor: Any, xp: ModuleType = np) -> Any:
    """Per-motor thrust in N of the firmware's cubic model at motor voltage ``v_motor``."""
    t0, t1, t2, t3 = VMOTOR2THRUST
    return t0 + v_motor * (t1 + v_motor * (t2 + v_motor * t3))


def motor_voltage(thrust: Any, xp: ModuleType = np) -> Any:
    """Invert the cubic model (Cardano form, exactly as in ``motorsCompensateBatteryVoltage``)."""
    t0, t1, t2, t3 = VMOTOR2THRUST
    p = -t2 / (3 * t3)
    q = p**3 + (t2 * t1 - 3 * t3 * (t0 - thrust)) / (6 * t3 * t3)
    r = t1 / (3 * t3)
    qrp = xp.sqrt(q * q + (r - p * p) ** 3)
    return xp.cbrt(q + qrp) + xp.cbrt(q - qrp) + p


def legacy_mix(thrust: Any, roll: Any, pitch: Any, yaw: Any, xp: ModuleType = np) -> Any:
    """Motor commands m1..m4 (last axis) from the controller output, before compensation."""
    r = xp.trunc(roll / 2.0)  # int16_t r = control->roll / 2.0f
    p = xp.trunc(pitch / 2.0)
    return xp.stack(
        [thrust - r + p + yaw, thrust - r - p - yaw, thrust + r - p + yaw, thrust + r + p - yaw],
        axis=-1,
    )


def compensate(command: Any, v_supply: Any, xp: ModuleType = np) -> Any:
    """Battery-compensated, uncapped motor PWM for motor command(s) ``command``.

    Returns 0 below ``THRUST_MIN`` and for ``v_supply < 2 V`` (as the firmware does). The result
    can exceed 65535; ``cap`` brings it back.
    """
    thrust = command / PWM_MAX * THRUST_MAX
    out = PWM_MAX * motor_voltage(thrust, xp) / v_supply
    valid = (thrust >= THRUST_MIN) & (v_supply >= 2.0)
    return xp.where(valid, out, 0.0)


def cap(motors: Any, idle: float = IDLE_THRUST, xp: ModuleType = np) -> Any:
    """``powerDistributionCap``: shift all motors down by the excess over 65535, floor at idle."""
    excess = xp.maximum(xp.max(motors, axis=-1, keepdims=True) - PWM_MAX, 0.0)
    return xp.maximum(motors - excess, idle)


def motor_pwm(
    thrust: Any, roll: Any, pitch: Any, yaw: Any, v_supply: Any, xp: ModuleType = np
) -> Any:
    """Full chain: controller output and filtered supply voltage -> logged motor PWM m1..m4."""
    mixed = legacy_mix(thrust, roll, pitch, yaw, xp)
    return cap(compensate(mixed, v_supply[..., None], xp), xp=xp)


def filter_supply(volt: NDArrayLike, t: NDArrayLike, motors_on: NDArrayLike) -> np.ndarray:
    """Replay the firmware's supply-voltage filter on logged samples (numpy only).

    The filter state starts at 4.2 V and only advances while the motors run.
    """
    out = np.empty(len(volt))
    state = SUPPLY_INIT
    for k in range(len(volt)):
        if motors_on[k] and k > 0:
            alpha = 1.0 - np.exp(-(t[k] - t[k - 1]) / SUPPLY_FILTER_TAU)
            state += alpha * (volt[k] - state)
        out[k] = state
    return out
