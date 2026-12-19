"""Aggressiveness-dependent command limits that keep the policy out of large sim-to-real gaps.

The gap analysis of all onboard-logged flights (lsy_flight_logs, ``analysis/gap``) found the
attitude error of the training sim after 0.3 s grows with the commanded roll/pitch rate and the
speed, so the policy gets three limits that a per-episode input ``a`` in [0, 1] relaxes
linearly (0: strictest, the deployment default; 1: practically unlimited):

* roll/pitch command rate: the applied (roll, pitch) command moves toward the policy's target by
  at most ``rate(a)`` per second, measured on the combined change (norm of both axes);
* thrust floor: the collective thrust command never goes below ``thrust_floor(a)``;
* speed: an episode ends (as a crash) when the speed exceeds ``speed(a)``.

At a = 1/3 the three limits equal the values suggested by the analysis (750 deg/s, 4 m/s, 0.2 N).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class LimitConfig:
    """Limits at a = 0 and a = 1 (linear in between) and the training range of a."""

    enabled: bool = False
    aggressiveness: tuple[float, float] = (0.0, 1.0)  # uniform per episode; equal ends = fixed
    rate_deg_s: tuple[float, float] = (250.0, 1750.0)
    speed_mps: tuple[float, float] = (2.5, 7.0)
    thrust_floor_n: tuple[float, float] = (0.3, 0.0)

    def __post_init__(self) -> None:
        """Check ranges and store tuples (configs read from JSON carry lists)."""
        for name in ("aggressiveness", "rate_deg_s", "speed_mps", "thrust_floor_n"):
            value = tuple(float(v) for v in getattr(self, name))
            if len(value) != 2:
                raise ValueError(f"{name} needs two values")
            object.__setattr__(self, name, value)
        low, high = self.aggressiveness
        if not 0 <= low <= high <= 1:
            raise ValueError("Need 0 <= aggressiveness low <= high <= 1")
        if min(self.rate_deg_s) <= 0 or min(self.speed_mps) <= 0 or min(self.thrust_floor_n) < 0:
            raise ValueError("Rates and speeds must be positive, thrust floors non-negative")

    def fixed(self, a: float) -> LimitConfig:
        """The same limits with a fixed aggressiveness (evaluation, deployment)."""
        return LimitConfig(self.enabled, (a, a), self.rate_deg_s, self.speed_mps, self.thrust_floor_n)


def _lerp(ends: tuple[float, float], a: Array) -> Array:
    return ends[0] + (ends[1] - ends[0]) * a


def sample(cfg: LimitConfig, key: Array, count: int) -> Array:
    """(count,) aggressiveness values, uniform in the configured range."""
    low, high = cfg.aggressiveness
    return jax.random.uniform(key, (count,), minval=low, maxval=high)


def max_speed(cfg: LimitConfig, a: Array) -> Array:
    """Speed [m/s] above which an episode ends; inf when the limits are off."""
    return _lerp(cfg.speed_mps, a) if cfg.enabled else jnp.full_like(a, jnp.inf)


def apply(cfg: LimitConfig, target: Array, previous: Array, a: Array, freq: float) -> Array:
    """The command actually sent: ``target`` (n, 4) [roll, pitch, yaw, thrust] rate-limited from
    the previously applied command ``previous`` and lifted to the thrust floor."""
    if not cfg.enabled:
        return target
    step = jnp.deg2rad(_lerp(cfg.rate_deg_s, a)) / freq
    delta = target[:, :2] - previous[:, :2]
    norm = jnp.linalg.norm(delta, axis=-1)
    scale = jnp.minimum(1.0, step / jnp.maximum(norm, 1e-9))
    roll_pitch = previous[:, :2] + delta * scale[:, None]
    thrust = jnp.maximum(target[:, 3], _lerp(cfg.thrust_floor_n, a))
    return jnp.concatenate([roll_pitch, target[:, 2:3], thrust[:, None]], axis=-1)
