"""Normalized actions to absolute attitude commands [roll, pitch, yaw, thrust].

Four actions [roll, pitch, yaw, thrust], or three [roll, pitch, thrust] with ``hold_yaw``: the
yaw command then stays at 0 (the takeoff heading of every track config).

Thrust is linear in the action from ``thrust_min`` (-1) to ``thrust_max`` (+1), or, with
``thrust_hover`` set, piecewise linear with action 0 at the hover thrust, so an untrained policy
(mean action 0) hovers instead of staying on the ground.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

ACTION_SIZE = 4
ACTION_ORDER = ("roll", "pitch", "yaw", "thrust")


@dataclass(frozen=True)
class ActionConfig:
    """Attitude limits; frozen so it can be a static jit argument."""

    roll_limit_deg: float = 70.0
    pitch_limit_deg: float = 70.0
    yaw_limit_deg: float = 70.0
    thrust_min_fraction: float = 0.0
    thrust_max_fraction: float = 1.0
    # Absolute upper bound on the commanded collective thrust [N], applied after the fraction.
    # 0.72 N keeps both real drones below cf2's firmware setpoint clamp (60000 PWM = 0.732 N),
    # where the measured thrust is consistent across battery packs.
    thrust_cap: float | None = None
    thrust_min: float = 0.0
    thrust_max: float = 1.0
    hold_yaw: bool = False
    # Centre the thrust action on hover: RaceEnv fills ``thrust_hover`` [N] (action 0) from the
    # track config's mass and thrust gain. None keeps the linear mapping (earlier runs).
    hover_centered: bool = False
    thrust_hover: float | None = None

    @property
    def size(self) -> int:
        """Number of policy actions."""
        return 3 if self.hold_yaw else ACTION_SIZE

    def __post_init__(self) -> None:
        """Check limits: the official attitude interface clips at +/- 90 degrees."""
        for limit in (self.roll_limit_deg, self.pitch_limit_deg, self.yaw_limit_deg):
            if not 0 < limit <= 90:
                raise ValueError("Attitude limits must be in (0, 90] degrees")
        if not 0 <= self.thrust_min_fraction < self.thrust_max_fraction <= 1:
            raise ValueError("Thrust fractions must satisfy 0 <= min < max <= 1")
        if self.thrust_cap is not None and self.thrust_cap <= 0:
            raise ValueError("thrust_cap must be positive")
        if not self.thrust_max > self.thrust_min >= 0:
            raise ValueError("Need thrust_max > thrust_min >= 0")
        if self.thrust_hover is not None and not self.thrust_min < self.thrust_hover < self.thrust_max:
            raise ValueError("thrust_hover must lie strictly between thrust_min and thrust_max")


def to_command(action: Array, cfg: ActionConfig) -> Array:
    """Map (n, cfg.size) actions in [-1, 1] to (n, 4) commands [roll, pitch, yaw, total_thrust]."""
    action = jnp.clip(jnp.asarray(action, dtype=jnp.float32), -1.0, 1.0)
    if action.shape[-1] != cfg.size:
        raise ValueError(f"Expected {cfg.size} actions, got {action.shape[-1]}")
    if cfg.hold_yaw:
        action = jnp.concatenate(
            [action[..., :2], jnp.zeros_like(action[..., :1]), action[..., 2:]], axis=-1
        )
    angles = action[..., :3] * jnp.deg2rad(
        jnp.array([cfg.roll_limit_deg, cfg.pitch_limit_deg, cfg.yaw_limit_deg])
    )
    thrust = _thrust_from_action(action[..., 3], cfg)
    return jnp.concatenate([angles, thrust[..., None]], axis=-1)


def to_action(command: Array, cfg: ActionConfig) -> Array:
    """Inverse of ``to_command``: (n, 4) commands to (n, cfg.size) normalized actions."""
    angles = command[..., :3] / jnp.deg2rad(
        jnp.array([cfg.roll_limit_deg, cfg.pitch_limit_deg, cfg.yaw_limit_deg])
    )
    thrust = _action_from_thrust(command[..., 3:], cfg)
    action = jnp.concatenate([angles, thrust], axis=-1)
    if cfg.hold_yaw:
        action = jnp.concatenate([action[..., :2], action[..., 3:]], axis=-1)
    return action


def _thrust_from_action(action: Array, cfg: ActionConfig) -> Array:
    if cfg.thrust_hover is None:
        return cfg.thrust_min + 0.5 * (action + 1.0) * (cfg.thrust_max - cfg.thrust_min)
    span = jnp.where(action < 0, cfg.thrust_hover - cfg.thrust_min, cfg.thrust_max - cfg.thrust_hover)
    return cfg.thrust_hover + action * span


def _action_from_thrust(thrust: Array, cfg: ActionConfig) -> Array:
    if cfg.thrust_hover is None:
        return 2.0 * (thrust - cfg.thrust_min) / (cfg.thrust_max - cfg.thrust_min) - 1.0
    span = jnp.where(
        thrust < cfg.thrust_hover, cfg.thrust_hover - cfg.thrust_min, cfg.thrust_max - cfg.thrust_hover
    )
    return (thrust - cfg.thrust_hover) / span
