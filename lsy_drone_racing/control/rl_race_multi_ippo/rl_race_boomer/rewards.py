"""Reward of the boomer (agent 0); the racer (agent 1) keeps the ordinary competitive reward.

While the boomer is behind, it hunts: closing in and ramming pay, gates do not. In the lead it
earns the ordinary reward, collision cost included, until it is overtaken. With ``always`` it hunts
from any position and never races.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax import Array

from ..env_wrapper import rewards


@dataclass(frozen=True)
class BoomerConfig:
    """Hunting terms; ``strength`` (a = 0, a = 1) blends from the race reward to pure hunting."""

    ram: float = 200.0  # Contact with the leader, instead of the collision cost.
    chase: float = 10.0  # Per metre of distance closed.
    strength: tuple[float, float] = (0.0, 1.0)
    hunt_after_s: float = 2.0  # No hunting at the start, where nobody could evade.
    always: bool = False  # Hunt in the lead as well.
    delay_s: tuple[float, float] = (0.0, 4.0)  # Range of the late start, uniform ...
    late_share: float = 0.5  # ... in this share of the races, in training and in the league.

    def __post_init__(self) -> None:
        """Reject negative rewards and strengths outside [0, 1]."""
        values = (self.ram, self.chase, self.hunt_after_s, *self.delay_s)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Boomer coefficients must be finite and nonnegative")
        if len(self.strength) != 2 or any(not 0 <= v <= 1 for v in self.strength):
            raise ValueError("strength needs two values in [0, 1]")
        if len(self.delay_s) != 2 or self.delay_s[0] > self.delay_s[1]:
            raise ValueError("delay_s needs an increasing range")
        if not 0 <= self.late_share <= 1:
            raise ValueError("late_share must be in [0, 1]")


def compute(
    boomer: BoomerConfig,
    cfg: rewards.RewardConfig,
    *,
    seconds: Array,
    a: Array,
    previous_separation: Array,
    **event: Any,
) -> tuple[Array, dict[str, Array]]:
    """Reward and components, (n, 2) each; ``event`` holds the arguments of the race reward.

    Args:
        boomer: Hunting terms.
        cfg: Race reward of both drones.
        seconds: (n,) race time before the step.
        a: (n,) knob of the boomer.
        previous_separation: (n,) distance between the drones before the step.
        event: See ``env_wrapper.rewards.compute``.
    """
    _, parts = rewards.compute(cfg, **event)
    before, distance = event["before"], event["previous_distance"]
    behind = (before[:, 0] < before[:, 1]) | (
        (before[:, 0] == before[:, 1]) & (distance[:, 0] > distance[:, 1])
    )
    behind |= bool(boomer.always)
    hunting = jnp.all(event["active"], axis=1) & behind & (seconds >= boomer.hunt_after_s)
    rammed = hunting & event["collided"][:, 0] & event["crashed"][:, 0]
    strength = boomer.strength[0] + (boomer.strength[1] - boomer.strength[0]) * a
    for name in ("gate", "lead"):
        parts[name] = parts[name].at[:, 0].multiply(1 - strength * hunting)
    parts["collision"] = parts["collision"].at[:, 0].multiply(1 - strength * rammed)
    closed = previous_separation - event["separation"][:, 0]
    nothing = jnp.zeros_like(parts["time"])
    parts["ram"] = nothing.at[:, 0].set(boomer.ram * strength * rammed)
    parts["chase"] = nothing.at[:, 0].set(boomer.chase * strength * closed * hunting)
    return sum(parts.values()).astype(jnp.float32), parts
