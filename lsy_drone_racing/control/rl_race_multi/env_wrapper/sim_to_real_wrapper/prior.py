"""One physical reference with bounded variation; no discrete failure-conditioned centers.

Force limits are anchored to the supplied eight jump tests. Other uncertainties are
engineering ranges, not additional identified hardware parameters. Fixed coefficients
are drawn once per episode; voltage, load, charge and correlated noise evolve in flight.
"""

from typing import Any

import jax
import jax.numpy as jnp

VERSION = "calibrated_v5"
REFERENCE_VOLTAGE = 3.2  # Loaded voltage, not open-circuit/pre-burn voltage.

# name: (center, standard deviation, lower bound, upper bound, vector width)
# Rise/fall entries multiply Crazyflow's existing rotor ODE, not its time constants.
GROUPS = {
    "actuator": {
        "force_limit": (0.65, 0.015, 0.60, 0.70, 1),
        "capacity_slope": (0.20, 0.025, 0.14, 0.26, 1),  # N / V
        "gain": (0.94, 0.045, 0.85, 1.03, 1),
        "gamma": (1.0, 0.025, 0.94, 1.06, 1),
        "motor_scale": (1.0, 0.025, 0.94, 1.06, 4),
        "rate": (0.95, 0.05, 0.82, 1.08, 1),
        "accel_scale": (1.0, 0.06, 0.86, 1.14, 1),
        "decel_scale": (0.98, 0.07, 0.82, 1.14, 1),
    },
    "battery": {
        "voltage": (3.55, 0.10, 3.30, 3.80, 1),
        "resistance": (0.55, 0.05, 0.42, 0.68, 1),  # Effective V / normalized load.
    },
    "mechanics": {
        "inertia": (1.05, 0.09, 0.85, 1.27, 3),
        "com": (0.0, 0.0006, -0.0015, 0.0015, 3),
        "com_turn": (0.0, 0.00025, -0.0006, 0.0006, 3),
    },
    "sensing": {
        "tau": (0.020, 0.005, 0.008, 0.032, 1),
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
}

# Identical coefficients for every perturbed episode; states still evolve with flight.
FIXED = {
    "discharge": 0.002,  # V / accumulated normalized-load seconds.
    "capacity_fade": 0.0004,  # N / accumulated normalized-load seconds.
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
            default = sample.get(name, jnp.full_like(value, 0.8 if name == "force_limit" else 0))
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
        gain=one,
        gamma=one,
        motor_scale=jnp.ones(shape + (4,)),
        voltage=zero + 4.0,
        resistance=zero,
        discharge=zero,
        com=vector,
        com_turn=vector,
        inertia=jnp.ones(shape + (3,)),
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
        drag_scale=jnp.ones(shape + (3,)),
        controller_noise_std=zero,
        force_limit=zero + 0.8,
        capacity_slope=zero,
        capacity_fade=zero,
    )
    return sample_parameters(sample, key)
