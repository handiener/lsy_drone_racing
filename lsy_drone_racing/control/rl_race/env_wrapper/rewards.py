"""Reward functions: semi-sparse ``race`` and its pre-training variant ``dense_path``.

    r = gate * gates_passed + lap * finished - time - ang_vel * |omega_measured|
        - crash * crashed + progress * delta(arc - path_lateral * distance to the path)
        + lap_bonus * finished * (lap_ref - lap seconds)

``lap_bonus`` (per second under ``lap_ref``) pays only on laps flown from the official start; the
env passes ``lap_ref`` as the lap time of other starts, so their bonus is zero.

``race`` has progress = 0. ``dense_path`` adds the progress term for pre-training; the switch to
``race`` happens once the policy finishes the course often enough (see train.py). Gate and lap
events come from the simulator's ``n_gates_passed``; a crash step pays no gate reward.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax.numpy as jnp
from jax import Array

COMPONENTS = ("gate", "lap", "time", "ang_vel", "crash", "progress", "lap_bonus")


@dataclass(frozen=True)
class RewardConfig:
    """Reward coefficients (per event, per step or per metre); static jit argument."""

    gate: float = 10.0
    lap: float = 50.0
    time: float = 0.05
    ang_vel: float = 0.005
    crash: float = 20.0
    progress: float = 0.0
    path_lateral: float = 1.0  # Weight of the distance-to-path term in the path potential.
    lap_bonus: float = 0.0  # Per second the lap is faster than lap_ref (negative if slower).
    lap_ref: float = 4.0  # Reference lap time of the lap bonus, in seconds.


REWARD_PRESETS = {"race": RewardConfig(), "dense_path": RewardConfig(progress=15.0)}


def preset(name: str, **overrides: float) -> RewardConfig:
    """Return a named preset with optional coefficient overrides."""
    if name not in REWARD_PRESETS:
        raise ValueError(f"reward must be one of {sorted(REWARD_PRESETS)}")
    return replace(REWARD_PRESETS[name], **overrides)


def events(prev_passed: Array, passed: Array, terminated: Array, n_seq: int) -> dict[str, Array]:
    """Gate passes, lap completion and crashes of one transition, each (n,)."""
    finished = (prev_passed < n_seq) & (passed >= n_seq)
    crashed = terminated & ~finished & (prev_passed < n_seq)
    gates = jnp.where(crashed, 0, jnp.maximum(passed - prev_passed, 0))
    return {"gates": gates, "finished": finished, "crashed": crashed}


def compute(
    cfg: RewardConfig,
    event: dict[str, Array],
    ang_vel: Array,
    progress: Array,
    lap_seconds: Array | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Total reward and its components, each (n,).

    Args:
        cfg: Coefficients.
        event: Output of ``events``.
        ang_vel: (n, 3) measured body rates after the step.
        progress: (n,) change of the path potential (see ``path.arc_progress``); zeroed on
            crash steps.
        lap_seconds: (n,) episode time in seconds, used on the finishing step for the lap bonus;
            ``None`` means no bonus.
    """
    if lap_seconds is None:
        lap_seconds = jnp.full(event["gates"].shape, cfg.lap_ref, dtype=jnp.float32)
    components = {
        "gate": cfg.gate * event["gates"].astype(jnp.float32),
        "lap": cfg.lap * event["finished"].astype(jnp.float32),
        "time": jnp.full(event["gates"].shape, -cfg.time, dtype=jnp.float32),
        "ang_vel": -cfg.ang_vel * jnp.linalg.norm(ang_vel, axis=-1),
        "crash": -cfg.crash * event["crashed"].astype(jnp.float32),
        "progress": cfg.progress * jnp.where(event["crashed"], 0.0, progress),
        "lap_bonus": cfg.lap_bonus
        * event["finished"].astype(jnp.float32)
        * (cfg.lap_ref - lap_seconds),
    }
    total = sum(components.values())
    return total.astype(jnp.float32), components


# Multi-drone races ---------------------------------------------------------------------------
#
# The solo terms above stay unchanged (progress stays 0: no dense reward). Three sparse terms add
# the race against the opponent:
#
#     r_multi = lead * (gate passed before a still racing opponent)
#               + win * (finished before the opponent)
#               - collision * (crashed by touching the opponent; on top of the crash cost)
#
# Same-step ties pay half of ``lead`` and ``win``. An opponent that crashes does not hand the
# learner lead bonuses for the rest of the course, but finishing after it crashed still wins
# (as in the official race). Touching the opponent disables both drones (official rule).

MULTI_COMPONENTS = ("lead", "win", "collision")


@dataclass(frozen=True)
class MultiRewardConfig:
    """Coefficients of the multi-drone terms; static jit argument."""

    lead: float = 5.0
    win: float = 50.0
    collision: float = 20.0

    def __post_init__(self) -> None:
        """All coefficients are magnitudes; the sign is fixed by the term."""
        if min(self.lead, self.win, self.collision) < 0:
            raise ValueError("Multi reward coefficients must be nonnegative")


def multi_compute(
    cfg: MultiRewardConfig,
    event: dict[str, Array],
    passed: Array,
    opponent_before: Array,
    opponent_passed: Array,
    opponent_racing: Array,
    pair_contact: Array,
    n_seq: int,
) -> dict[str, Array]:
    """Multi-drone reward components, each (n,).

    Args:
        cfg: Coefficients.
        event: The learner's ``events`` of this transition.
        passed: (n,) learner gates passed after the step.
        opponent_before: (n,) opponent gates passed before the step.
        opponent_passed: (n,) opponent gates passed after the step.
        opponent_racing: (n,) True if the opponent was racing (alive, not finished) before the step.
        pair_contact: (n,) True if the drones touched each other in this step.
        n_seq: Number of gates in the course.
    """
    gate = event["gates"] > 0
    # Gate ``passed`` was taken first if the opponent had not reached it before this step.
    first = jnp.where(
        opponent_before >= passed, 0.0, jnp.where(opponent_passed >= passed, 0.5, 1.0)
    )
    lead = cfg.lead * (gate & opponent_racing) * first
    opponent_done_before = opponent_before >= n_seq
    win_share = jnp.where(opponent_done_before, 0.0, jnp.where(opponent_passed >= n_seq, 0.5, 1.0))
    win = cfg.win * event["finished"] * win_share
    collision = -cfg.collision * (event["crashed"] & pair_contact)
    return {
        "lead": lead.astype(jnp.float32),
        "win": win.astype(jnp.float32),
        "collision": collision.astype(jnp.float32),
    }
