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

import math
from dataclasses import dataclass, replace

import jax.numpy as jnp
from jax import Array

COMPONENTS = (
    "gate",
    "lap",
    "time",
    "ang_vel",
    "crash",
    "progress",
    "lap_bonus",
    "competition_progress",
    "ranking",
    "proximity",
    "inter_collision",
    "outcome",
    "motor_speed",
)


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
    competition_progress: float = 0.1
    ranking: float = 0.1
    proximity: float = 0.02
    proximity_distance: float = 0.4
    inter_collision: float = 25.0
    outcome: float = 1.0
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
    *,
    motor_penalty: Array | None = None,
    time_scale: Array | float = 1.0,
    progress_cap: Array | None = None,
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
        motor_penalty: Already weighted cost (residual wrapper or knob), or zero.
        time_scale: (n,) knob factor of the time cost.
        progress_cap: (n,) knob cap of the per-step progress in metres, or no cap.
    """
    if progress_cap is not None:
        progress = jnp.minimum(progress, progress_cap)
    if lap_seconds is None:
        lap_seconds = jnp.full(event["gates"].shape, cfg.lap_ref, dtype=jnp.float32)
    components = {
        "gate": cfg.gate * event["gates"].astype(jnp.float32),
        "lap": cfg.lap * event["finished"].astype(jnp.float32),
        "time": -cfg.time * jnp.broadcast_to(time_scale, event["gates"].shape).astype(jnp.float32),
        "ang_vel": -cfg.ang_vel * jnp.linalg.norm(ang_vel, axis=-1),
        "crash": -cfg.crash * event["crashed"].astype(jnp.float32),
        "progress": cfg.progress * jnp.where(event["crashed"], 0.0, progress),
        "lap_bonus": cfg.lap_bonus
        * event["finished"].astype(jnp.float32)
        * (cfg.lap_ref - lap_seconds),
        "motor_speed": (
            jnp.zeros_like(ang_vel[..., 0]) if motor_penalty is None else motor_penalty
        ),
    }
    components.update(
        {
            name: jnp.zeros_like(event["gates"], dtype=jnp.float32)
            for name in (
                "competition_progress",
                "ranking",
                "proximity",
                "inter_collision",
                "outcome",
            )
        }
    )
    total = sum(components.values())
    return total.astype(jnp.float32), components


def competitive(
    cfg: RewardConfig,
    components: dict[str, Array],
    ego_delta: Array,
    lead_delta: Array,
    distance: Array,
    pair_collision: Array,
    win: Array,
    loss: Array,
    draw: Array,
) -> tuple[Array, dict[str, Array]]:
    """Conservative competitive terms; inter-collision replaces, never doubles, crash cost."""
    components = dict(components)
    components.update(
        competition_progress=cfg.competition_progress * ego_delta,
        ranking=cfg.ranking * lead_delta,
        proximity=-cfg.proximity
        * jnp.maximum(1 - distance / max(cfg.proximity_distance, 1e-6), 0.0),
        inter_collision=-max(cfg.inter_collision - cfg.crash, 0.0) * pair_collision,
        outcome=cfg.outcome * (win - loss) - 0.5 * cfg.outcome * pair_collision,
    )
    return sum(components.values()), components


@dataclass(frozen=True)
class MultiRewardConfig:
    """Multi-only task rewards; coefficients never change the two solo stages.

    ``competitive_sparse`` retains gate/finish rewards and rewards beating an
    opponent to each gate. ``safe_progress`` uses next-gate distance reduction,
    centered ranking and speed-dependent proximity shaping. Both require actual
    completion for a win bonus, and penalize failure to finish by the deadline.
    """

    mode: str = "competitive_sparse"
    gate: float = 5.0
    lap: float = 10.0
    time: float = 0.05
    ang_vel: float = 0.005
    crash: float = 20.0
    inter_collision: float = 40.0
    timeout: float = 20.0
    lead_bonus: float = 5.0
    win_bonus: float = 50.0
    progress: float = 0.0
    ranking: float = 0.0
    proximity: float = 0.0
    collision_distance: float = 0.2
    proximity_distance: float = 0.4
    proximity_exponent: float = 7.0
    proximity_speed_scale: float = 5.0

    def __post_init__(self) -> None:
        """Reject invalid scales, unsafe positive waiting rewards and unknown families."""
        if self.mode not in {"competitive_sparse", "safe_progress"}:
            raise ValueError("Unknown multi reward mode")
        values = [v for k, v in vars(self).items() if k != "mode"]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Multi reward coefficients must be finite and nonnegative")
        if self.ranking and self.time <= self.ranking / 2:
            raise ValueError("Time cost must exceed the maximum stationary ranking reward")
        if min(self.collision_distance, self.proximity_speed_scale) <= 0:
            raise ValueError("Multi reward distance/speed scales must be positive")
        if self.proximity_distance <= self.collision_distance:
            raise ValueError("Proximity distance must exceed collision distance")
        if self.inter_collision < self.crash:
            raise ValueError("Inter-agent collision cost must not be below ordinary crash cost")


def multi_preset(name: str, **overrides: float) -> MultiRewardConfig | None:
    """Select one explicit reward family, or retain the archived legacy behavior."""
    if "mode" in overrides:
        raise ValueError("Select the reward family using multi_reward, not an override")
    if name == "legacy":
        if overrides:
            raise ValueError("Legacy multi rewards use the existing legacy scalar flags")
        return None
    if name == "competitive_sparse":
        cfg = MultiRewardConfig()
    elif name == "safe_progress":
        cfg = MultiRewardConfig(
            mode=name,
            gate=0.0,
            lead_bonus=0.0,
            time=0.02,
            progress=1.0,
            ranking=0.01,
            proximity=0.02,
        )
    else:
        raise ValueError("multi_reward must be competitive_sparse, safe_progress or legacy")
    return replace(cfg, **overrides)


def race_geometry(
    gates: Array,
    sequence: Array,
    before: Array,
    passed: Array,
    previous_pos: Array,
    pos: Array,
    delta: Array,
) -> tuple[Array, Array, Array]:
    """Distance progress, gate-first fraction and signed rank, with no target-switch jump."""
    rows = jnp.arange(pos.shape[0])[:, None]
    n_seq = sequence.shape[0]
    previous_target = gates[rows, sequence[jnp.clip(before, 0, n_seq - 1)]]
    # Use the SAME target on both ends of a transition, including a gate crossing.
    progress = (
        jnp.linalg.norm(previous_pos - previous_target, axis=-1)
        - jnp.linalg.norm(pos - previous_target, axis=-1)
    )[:, 0]
    target = gates[rows, sequence[jnp.clip(passed, 0, n_seq - 1)]]
    distances = jnp.linalg.norm(pos - target, axis=-1)
    signed_rank = jnp.where(
        passed[:, 0] != passed[:, 1],
        jnp.sign(passed[:, 0] - passed[:, 1]),
        jnp.where(
            jnp.abs(distances[:, 1] - distances[:, 0]) < 1e-3,
            0.0,
            jnp.sign(distances[:, 1] - distances[:, 0]),
        ),
    )
    gate_first = jnp.where(
        passed[:, 0] > passed[:, 1],
        1.0,
        jnp.where((passed[:, 0] == passed[:, 1]) & (delta[:, 1] > 0), 0.5, 0.0),
    )
    return progress, gate_first, signed_rank


def multi_compute(
    cfg: MultiRewardConfig,
    event: dict[str, Array],
    ang_vel: Array,
    progress: Array,
    gate_first: Array,
    signed_rank: Array,
    distance: Array,
    speed: Array,
    pair_collision: Array,
    win_on_finish: Array,
    timeout: Array,
    active: Array,
    opponent_active: Array,
    time_scale: Array | float = 1.0,
    collision_scale: Array | float = 1.0,
) -> tuple[Array, dict[str, Array]]:
    """Reward only the learner's active trajectory; opponent failure alone pays nothing."""
    ordinary = active & ~event["crashed"]
    gap = jnp.maximum((distance - cfg.collision_distance) / cfg.collision_distance, 0.0)
    proximity = (
        cfg.proximity
        * (1 + speed / cfg.proximity_speed_scale)
        * jnp.exp(-cfg.proximity_exponent * gap)
    )
    proximity = jnp.where(opponent_active & (distance < cfg.proximity_distance), proximity, 0.0)
    parts = dict(
        gate=cfg.gate * event["gates"],
        lap=cfg.lap * event["finished"],
        time=-cfg.time * time_scale * jnp.ones_like(progress),
        ang_vel=-cfg.ang_vel * jnp.linalg.norm(ang_vel, axis=-1),
        progress=cfg.progress * progress,
        competition_progress=cfg.lead_bonus * event["gates"] * gate_first,
        ranking=cfg.ranking * 0.5 * signed_rank * opponent_active,
        proximity=-proximity,
        outcome=cfg.win_bonus * event["finished"] * win_on_finish,
        lap_bonus=jnp.zeros_like(progress),
        motor_speed=jnp.zeros_like(progress),
    )
    parts = {k: jnp.where(ordinary, v, 0.0) for k, v in parts.items()}
    parts.update(
        crash=-cfg.crash * event["crashed"] * active,
        inter_collision=-(cfg.inter_collision * collision_scale - cfg.crash)
        * pair_collision
        * event["crashed"]
        * active,
        timeout=-cfg.timeout * timeout * ordinary,
    )
    return sum(parts.values()).astype(jnp.float32), parts
