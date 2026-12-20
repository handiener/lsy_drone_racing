"""Competitive race reward, computed for both drones at once; every array is (n, 2).

The default is the sparse reward of Pasumarti et al. (arXiv:2512.11781): a gate pays more when it is
passed before the opponent, and only a completed course that beats the opponent pays the win bonus.
``progress``, ``ranking`` and ``proximity`` are the dense terms of Geles et al. (arXiv:2605.22748),
off by default. An opponent's failure alone pays nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

COMPONENTS = (
    "gate",
    "lead",
    "finish",
    "win",
    "time",
    "ang_vel",
    "motor",
    "crash",
    "collision",
    "timeout",
    "progress",
    "ranking",
    "proximity",
)


@dataclass(frozen=True)
class RewardConfig:
    """Coefficients per event, step or metre; static jit argument."""

    gate: float = 5.0
    lead: float = 5.0  # Extra for passing a gate first; half for a tie.
    finish: float = 10.0
    win: float = 50.0
    time: float = 0.05
    ang_vel: float = 0.005
    crash: float = 40.0
    collision: float = 40.0  # Replaces the crash cost when the drones touch.
    timeout: float = 20.0
    progress: float = 0.0
    ranking: float = 0.0
    proximity: float = 0.0
    collision_distance: float = 0.2
    proximity_distance: float = 0.4
    proximity_exponent: float = 7.0
    proximity_speed_scale: float = 5.0

    def __post_init__(self) -> None:
        """Reject invalid scales and rewards that pay for waiting."""
        if not all(math.isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError("Reward coefficients must be finite and nonnegative")
        if self.time <= self.ranking / 2:
            raise ValueError("Time cost must exceed the maximum stationary ranking reward")
        if not 0 < self.collision_distance < self.proximity_distance:
            raise ValueError("Proximity distance must exceed collision distance")
        if self.collision < self.crash:
            raise ValueError("Collision cost must not be below ordinary crash cost")


def compute(
    cfg: RewardConfig,
    *,
    active: Array,
    before: Array,
    passed: Array,
    crashed: Array,
    collided: Array,
    timeout: Array,
    finish_times: Array,
    n_seq: int,
    ang_vel: Array,
    speed: Array,
    previous_distance: Array,
    distance: Array,
    next_distance: Array,
    separation: Array,
    motor_cost: Array,
    knob: dict[str, Array],
) -> tuple[Array, dict[str, Array]]:
    """Reward and components of one step; drones that already ended (not active) get zero.

    Args:
        cfg: Coefficients.
        active: Drone was flying before the step.
        before: Gates passed before the step.
        passed: Gates passed after the step.
        crashed: Drone crashed on this step (including contact with the other drone).
        collided: The drones touched on this step.
        timeout: The race deadline ended this drone's race.
        finish_times: Completion time in seconds, infinite before completion.
        n_seq: Number of gate passes of the course.
        ang_vel: Norm of the measured body rates.
        speed: Norm of the velocity.
        previous_distance: Distance to the target gate before the step.
        distance: Distance to the same gate after the step.
        next_distance: Distance to the current target gate after the step.
        separation: Distance between the drones.
        motor_cost: Rotor requests above the free fraction, before weighting.
        knob: Interpolated knob values of each drone.
    """
    flying = active & ~crashed
    gates = jnp.where(flying, passed - before, 0)
    finished = flying & (before < n_seq) & (passed >= n_seq)
    other, other_gained = passed[:, ::-1], (passed - before)[:, ::-1] > 0
    first = jnp.where(passed > other, 1.0, jnp.where((passed == other) & other_gained, 0.5, 0.0))
    rival = active[:, ::-1] & ~crashed[:, ::-1] & (other < n_seq)
    gap = next_distance[:, ::-1] - next_distance
    rank = jnp.where(passed != other, jnp.sign(passed - other), jnp.sign(gap))
    close = jnp.maximum((separation - cfg.collision_distance) / cfg.collision_distance, 0.0)
    proximity = (1 + speed / cfg.proximity_speed_scale) * jnp.exp(-cfg.proximity_exponent * close)
    proximity *= rival & (separation < cfg.proximity_distance)
    parts = dict(
        gate=cfg.gate * gates,
        lead=cfg.lead * gates * first,
        finish=cfg.finish * finished,
        win=cfg.win * finished * (finish_times < finish_times[:, ::-1]),
        time=-cfg.time * knob["time_scale"] * flying,
        ang_vel=-cfg.ang_vel * ang_vel * flying,
        motor=-knob["motor_penalty"] * motor_cost * active,
        crash=-cfg.crash * (active & crashed & ~collided),
        collision=-cfg.collision * knob["collision_scale"] * (active & crashed & collided),
        timeout=-cfg.timeout * (flying & timeout),
        progress=cfg.progress * (previous_distance - distance) * flying,
        ranking=0.5 * cfg.ranking * rank * rival * flying,
        proximity=-cfg.proximity * knob["proximity_scale"] * proximity * flying,
    )
    return sum(parts.values()).astype(jnp.float32), parts
