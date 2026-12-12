"""Policy features computed from the course simulator's own observation fields.

Only fields returned by ``race_core.obs`` are used (sensor-masked gate and obstacle poses). The
configured next gates are given by center and passing normal, and the nearest obstacles
by position; all relative to the drone and expressed in its body frame.

Layout: 49 ego features, 8 opponent features (zero in solo stages), then, only for knob
policies (``knob_frequencies`` not None), the aggressiveness knob ``a`` as
``[a, sin(2^k pi a), cos(2^k pi a)]`` for k < ``knob_frequencies`` (as in ``rl_race``).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ObsConfig:
    """Feature layout; frozen so it can be a static jit argument."""

    n_gates: int = 2
    n_obstacles: int = 4
    knob_frequencies: int | None = None  # None: no knob (league-compatible 57D policy)

    def __post_init__(self) -> None:
        if self.n_gates != 2 or self.n_obstacles != 4:
            raise ValueError("Recurrent league requires two gates and four obstacles (57D)")
        if self.knob_frequencies is not None and self.knob_frequencies < 0:
            raise ValueError("knob_frequencies must be nonnegative")

    @property
    def knob_size(self) -> int:
        """Features of the aggressiveness knob, stored last."""
        return 0 if self.knob_frequencies is None else 1 + 2 * self.knob_frequencies

    @property
    def size(self) -> int:
        """Flattened feature dimension for a ``action_dim``-free layout plus 4 previous actions."""
        # pos 3, rotation 9, body vel 3, ang vel 3, previous action 4, progress 1,
        # per gate: center 3 + normal 3 + valid 1, per obstacle: relative position 3,
        # opponent 8, knob last.
        return 57 + self.knob_size


def squeeze_drone_axis(raw: dict[str, Array]) -> dict[str, Array]:
    """Select drone 0 of each world from ``race_core.obs`` (single-agent training)."""
    return {key: value[:, 0] for key, value in raw.items()}


def encode_ego(raw: dict[str, Array], previous_action: Array, cfg: ObsConfig) -> Array:
    """Encode one batch of squeezed observations into features of shape (n, cfg.size).

    Args:
        raw: Output of ``race_core.obs`` after ``squeeze_drone_axis``.
        previous_action: (n, 4) last policy action in [-1, 1].
        cfg: Feature layout.
    """
    pos = raw["pos"]
    count = pos.shape[0]
    rows = jnp.arange(count)
    rotation = Rotation.from_quat(raw["quat"]).as_matrix()
    world_to_body = jnp.swapaxes(rotation, 1, 2)

    def body(vectors: Array) -> Array:
        return jnp.einsum("bij,b...j->b...i", world_to_body, vectors)

    sequence = raw["gate_sequence"].astype(jnp.int32)
    n_seq = sequence.shape[1]
    passed = raw["n_gates_passed"].astype(jnp.int32).reshape(count)
    features = [
        pos,
        rotation.reshape(count, 9),
        body(raw["vel"]),
        raw["ang_vel"],
        previous_action,
        (passed / n_seq)[:, None],
    ]
    for offset in range(cfg.n_gates):
        slot = passed + offset
        valid = slot < n_seq
        index = jnp.minimum(slot, n_seq - 1)
        gate_ids = sequence[rows, index]
        center = raw["gates_pos"][rows, gate_ids] - pos
        normal = Rotation.from_quat(raw["gates_quat"][rows, gate_ids]).apply(
            jnp.array([1.0, 0.0, 0.0])
        )
        normal = normal * raw["gate_sequence_direction"][rows, index][:, None]
        gate = jnp.concatenate([body(center), body(normal), jnp.ones((count, 1))], axis=1)
        features.append(jnp.where(valid[:, None], gate, 0.0))
    if cfg.n_obstacles:
        relative = raw["obstacles_pos"] - pos[:, None]
        # Obstacles are vertical poles: rank them by horizontal distance.
        order = jnp.argsort(jnp.linalg.norm(relative[..., :2], axis=-1), axis=1)
        nearest = jnp.take_along_axis(relative, order[..., None], axis=1)[:, : cfg.n_obstacles]
        nearest = body(nearest)
        missing = cfg.n_obstacles - nearest.shape[1]
        if missing > 0:
            nearest = jnp.concatenate([nearest, jnp.zeros((count, missing, 3))], axis=1)
        features.append(nearest.reshape(count, -1))
    return jnp.concatenate(features, axis=1).astype(jnp.float32)


def knob_features(a: Array, cfg: ObsConfig) -> Array:
    """(n, knob_size) encoding of the (n,) aggressiveness knob."""
    phase = jnp.pi * a[:, None] * 2.0 ** jnp.arange(cfg.knob_frequencies)
    return jnp.concatenate([a[:, None], jnp.sin(phase), jnp.cos(phase)], axis=1)


def encode(
    raw: dict[str, Array],
    previous_action: Array,
    cfg: ObsConfig,
    opponent: dict[str, Array] | None = None,
    presence: Array | None = None,
    aggressiveness: Array | None = None,
) -> Array:
    """49 ego features, 8 body-relative opponent features, then the knob (if configured)."""
    ego = encode_ego(raw, previous_action, cfg)
    if opponent is None:
        features = jnp.concatenate([ego, jnp.zeros((*ego.shape[:-1], 8))], axis=-1)
    else:
        rotation = Rotation.from_quat(raw["quat"]).as_matrix()
        world_to_body = jnp.swapaxes(rotation, -1, -2)
        relative_pos = jnp.einsum("bij,bj->bi", world_to_body, opponent["pos"] - raw["pos"])
        relative_vel = jnp.einsum("bij,bj->bi", world_to_body, opponent["vel"] - raw["vel"])
        n_seq = raw["gate_sequence"].shape[-1]
        delta = (opponent["n_gates_passed"] - raw["n_gates_passed"]) / n_seq
        mask = jnp.ones_like(delta) if presence is None else presence.astype(jnp.float32)
        extra = jnp.concatenate([relative_pos, relative_vel, delta[:, None], mask[:, None]], -1)
        features = jnp.concatenate([ego, jnp.where(mask[:, None] > 0, extra, 0.0)], -1)
    if cfg.knob_frequencies is None:
        return features
    if aggressiveness is None:
        raise ValueError("A knob observation layout needs the aggressiveness value")
    a = jnp.asarray(aggressiveness, jnp.float32).reshape(features.shape[0])
    return jnp.concatenate([features, knob_features(a, cfg)], axis=-1)
