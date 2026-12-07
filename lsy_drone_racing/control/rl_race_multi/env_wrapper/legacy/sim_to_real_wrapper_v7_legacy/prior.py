"""Measured output curves and joint battery profiles with episode-level uncertainty.

Correlated curve and battery samples retain their measured relationships. Existing
mechanical, sensing and disturbance ranges remain separate engineering priors.
"""

from typing import Any

import jax
import jax.numpy as jnp

from .calibration import BATTERY_PROFILES, MOTOR_FORCE_PROFILES, MOTOR_VOLTAGE_KNOTS

VERSION = "calibrated_v7"

# name: (center, standard deviation, lower bound, upper bound, vector width)
# Rise/fall entries multiply Crazyflow's existing rotor ODE, not its time constants.
GROUPS = {
    "actuator": {
        "motor_scale": (1.0, 0.025, 0.94, 1.06, 4),
        "rate": (0.95, 0.05, 0.82, 1.08, 1),
        "accel_scale": (1.0, 0.06, 0.86, 1.14, 1),
        "decel_scale": (0.98, 0.07, 0.82, 1.14, 1),
    },
    "mechanics": {
        "mass_scale": (1.08, 0.04, 1.00, 1.16, 1),
        # Placement uncertainty only; do not absorb angular-response errors into inertia.
        "roll_pitch_inertia": (1.00, 0.05, 0.90, 1.10, 2),
        "yaw_inertia": (1.00, 0.05, 0.90, 1.10, 1),
        "com": (0.0, 0.0006, -0.0015, 0.0015, 3),
        "com_turn": (0.0, 0.00025, -0.0006, 0.0006, 3),
    },
    "sensing": {
        "tau": (0.075, 0.012, 0.051, 0.099, 1),
        "rate_age_s": (0.012, 0.003, 0.006, 0.018, 1),
        "observation_age_s": (0.008, 0.002, 0.003, 0.013, 1),
        "controller_bias": (0.0, 0.005, -0.012, 0.012, 3),
        "turn_bias": (0.0, 0.015, -0.035, 0.035, 3),
        "gyro_bias": (0.0, 0.006, -0.015, 0.015, 3),
    },
    "disturbances": {
        "wake_coefficient": (0.025, 0.008, 0.005, 0.045, 1),
        "gust_std": (0.0010, 0.0003, 0.0003, 0.0017, 1),
        "com_noise_std": (0.000025, 0.000008, 0.000005, 0.000045, 1),
    },
    "angular_actuation": {
        # Conservative response uncertainty, not independently identified inertias.
        "roll_torque_gain": (0.80, 0.12, 0.55, 1.05, 1),
        "pitch_torque_gain": (0.70, 0.12, 0.40, 1.05, 1),
        "yaw_torque_gain": (0.90, 0.07, 0.75, 1.05, 1),
        "torque_noise_std": (0.000030, 0.000008, 0.000015, 0.000050, 1),
    },
}

# Identical event coefficients for perturbed episodes; their states evolve in flight.
FIXED = {
    "drop_prob": 0.0003,  # Per 20 ms, an optional small intermittent residual.
    "drop_size": 0.04,
    "idle_force": 0.0,  # The actuator already enforces the firmware's PWM idle floor.
}


def sample_parameters(sample: dict, key: Any) -> dict:
    """Draw truncated normal parameters around one center, preserving nominal physics."""
    enabled = sample["enabled"]
    result = dict(sample)
    index = 0
    key = jax.random.fold_in(key, 52026)
    for fields in GROUPS.values():
        for name, (center, std, low, high, width) in fields.items():
            tail = () if width == 1 else (width,)
            noise = jax.random.truncated_normal(
                jax.random.fold_in(key, index),
                (low - center) / std,
                (high - center) / std,
                enabled.shape + tail,
            )
            value = center + std * noise
            default = sample.get(name, jnp.zeros_like(value))
            result[name] = jnp.where(
                enabled.reshape(enabled.shape + (1,) * len(tail)), value, default
            )
            index += 1
    for name, value in FIXED.items():
        result[name] = jnp.where(
            enabled, value, sample.get(name, jnp.zeros_like(enabled, dtype=float))
        )
    return result


def sample_episode(enabled: Any, key: Any, inference_ticks: int) -> dict:
    """Start at nominal physics, then sample the enabled episodes around one reference."""
    shape = enabled.shape
    zero = jnp.zeros(shape)
    one = jnp.ones(shape)
    vector = jnp.zeros(shape + (3,))
    sample = dict(
        enabled=enabled,
        rate=one,
        tau=zero,
        motor_curve=jnp.zeros(shape + (len(MOTOR_VOLTAGE_KNOTS),)),
        motor_scale=jnp.ones(shape + (4,)),
        voltage=zero + 4.0,
        initial_compensation_voltage=zero + 4.0,
        resistance=zero,
        discharge=zero,
        com=vector,
        com_turn=vector,
        mass_scale=one,
        roll_pitch_inertia=jnp.ones(shape + (2,)),
        yaw_inertia=one,
        gust_std=zero,
        com_noise_std=zero,
        wake_coefficient=zero,
        drop_prob=zero,
        drop_size=zero,
        inference_base_ticks=jnp.where(enabled, inference_ticks, 0),
        margin=jnp.zeros(shape + (3,)),
        firmware=enabled.astype(jnp.float32),
        controller_bias=vector,
        turn_bias=vector,
        gyro_bias=vector,
        floor_z=jnp.where(enabled, 0.05, -0.001),
        restitution=jnp.where(enabled, 0.2, 0.0),
        friction=jnp.where(enabled, 0.4, 0.0),
        accel_scale=one,
        decel_scale=one,
        idle_force=zero,
        observation_age_s=zero,
        rate_age_s=zero,
        drag_scale=jnp.ones(shape + (3,)),
        controller_noise_std=zero,
        roll_torque_gain=one,
        pitch_torque_gain=one,
        yaw_torque_gain=one,
        torque_noise_std=zero,
    )
    result = sample_parameters(sample, key)
    # Convex curve samples keep all slopes nonnegative and vary the whole shape coherently.
    curves = jnp.asarray(MOTOR_FORCE_PROFILES)
    curve_indices = jax.random.randint(jax.random.fold_in(key, 610), shape + (2,), 0, len(curves))
    weight = jax.random.uniform(jax.random.fold_in(key, 611), shape + (1,))
    curve = weight * curves[curve_indices[..., 0]] + (1 - weight) * curves[curve_indices[..., 1]]
    result["motor_curve"] = jnp.where(enabled[..., None], curve, result["motor_curve"])

    # Keep the voltage baseline, sag, discharge and initial filter state paired.
    batteries = jnp.asarray(BATTERY_PROFILES)
    battery_indices = jax.random.randint(
        jax.random.fold_in(key, 612), shape + (2,), 0, len(batteries)
    )
    weight = jax.random.uniform(jax.random.fold_in(key, 613), shape + (1,))
    battery = (
        weight * batteries[battery_indices[..., 0]]
        + (1 - weight) * batteries[battery_indices[..., 1]]
    )
    for index, name in enumerate(
        ("voltage", "resistance", "discharge", "initial_compensation_voltage")
    ):
        result[name] = jnp.where(enabled, battery[..., index], result[name])
    return result
