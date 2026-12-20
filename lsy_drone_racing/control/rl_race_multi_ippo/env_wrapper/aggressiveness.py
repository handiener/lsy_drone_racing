"""One aggressiveness knob ``a`` in [0, 1] per drone: 0 is the most conservative, 1 the fastest.

Same knob as ``rl_race`` and ``rl_race_multi``; here both drones of a race draw their own value:

    tilt limit      tilt_deg[0]         -> tilt_deg[1]         actual tilt beyond it is a crash
    motor penalty   motor_penalty[0]    -> motor_penalty[1]    cost of rotor requests above 80%
    time penalty    time_scale[0]       -> time_scale[1]       multiplies the time cost
    proximity cost  proximity_scale[0]  -> proximity_scale[1]  multiplies the proximity cost
    collision cost  collision_scale[0]  -> collision_scale[1]  multiplies the collision cost

Sampling puts ``endpoint_prob`` of the draws on a = 0 or a = 1 (half each) and the rest uniform in
between. ``redraw_prob`` is the per-step chance that a flying drone gets a new ``a``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class AggressivenessConfig:
    """Knob ranges as (a = 0, a = 1) pairs; frozen so it can be a static jit argument."""

    tilt_deg: tuple[float, float] = (70.0, 90.0)
    motor_penalty: tuple[float, float] = (0.2, 0.0)
    time_scale: tuple[float, float] = (1.0, 1.0)
    proximity_scale: tuple[float, float] = (1.0, 1.0)
    collision_scale: tuple[float, float] = (1.0, 1.0)
    endpoint_prob: float = 2 / 3
    redraw_prob: float = 0.0
    motor_free_fraction: float = 0.80  # fixed: rotor requests above it cost motor_penalty

    def __post_init__(self) -> None:
        """Check ranges."""
        pairs = (
            self.tilt_deg,
            self.motor_penalty,
            self.time_scale,
            self.proximity_scale,
            self.collision_scale,
        )
        if any(len(p) != 2 or not all(math.isfinite(v) and v >= 0 for v in p) for p in pairs):
            raise ValueError("Knob ranges need two finite nonnegative values (a=0, a=1)")
        if not all(0 < v <= 180 for v in self.tilt_deg):
            raise ValueError("tilt_deg must lie in (0, 180]")
        if not (0 <= self.endpoint_prob <= 1 and 0 <= self.redraw_prob <= 1):
            raise ValueError("endpoint_prob and redraw_prob must be in [0, 1]")


def sample(cfg: AggressivenessConfig, key: Array, shape: tuple[int, ...]) -> Array:
    """Training draws of the knob: endpoints or uniform."""
    k_end, k_side, k_mid = jax.random.split(key, 3)
    endpoint = jax.random.uniform(k_end, shape) < cfg.endpoint_prob
    side = (jax.random.uniform(k_side, shape) < 0.5).astype(jnp.float32)
    return jnp.where(endpoint, side, jax.random.uniform(k_mid, shape))


def knobs(cfg: AggressivenessConfig, a: Array) -> dict[str, Array]:
    """Interpolate every knob linearly in ``a``; each value has the shape of ``a``."""

    def lerp(pair: tuple[float, float]) -> Array:
        return pair[0] + (pair[1] - pair[0]) * a

    return {
        "cos_tilt": jnp.cos(jnp.deg2rad(lerp(cfg.tilt_deg))),
        "motor_penalty": lerp(cfg.motor_penalty),
        "time_scale": lerp(cfg.time_scale),
        "proximity_scale": lerp(cfg.proximity_scale),
        "collision_scale": lerp(cfg.collision_scale),
    }
