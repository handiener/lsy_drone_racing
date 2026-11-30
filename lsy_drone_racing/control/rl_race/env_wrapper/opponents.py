"""Frozen opponent policies, loaded from exports and run inside the jitted multi-drone env.

An opponent is an exported model directory (``config.json`` + ``policy.msgpack``, the format the
competition controller deploys). Each opponent keeps its own observation layout, normalizer,
network and action limits and encodes the official observation itself, exactly as its deployed
controller would. Policies with different layouts (solo 49 features, battery, opponent features)
or network sizes can therefore race in one pool.

Every world draws one opponent per episode. All opponents are evaluated for all worlds and the
drawn one is selected; for a handful of small MLPs this costs little next to the physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.rl_race.controller import load_policy, policy_mean_action
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ActionConfig, to_command
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, encode


@dataclass(frozen=True, eq=False)
class Opponent:
    """One deterministic exported policy."""

    path: Path
    obs: ObsConfig
    action: ActionConfig
    activation: str
    policy: dict[str, Any]
    freq: int

    def act(
        self,
        own: dict[str, Array],
        other: dict[str, Array],
        other_present: Array,
        previous: Array,
        battery: Array | None,
    ) -> tuple[Array, Array]:
        """Normalized actions (n, 4) and attitude commands (n, 4) for squeezed observations."""
        features = encode(
            own,
            previous,
            self.obs,
            battery if self.obs.battery else None,
            other if self.obs.opponent else None,
            other_present if self.obs.opponent else None,
        )
        action = policy_mean_action(self.policy, features, self.activation)
        return action, to_command(action, self.action)


def load(model_dir: str | Path) -> Opponent:
    """Load an export directory as a frozen opponent."""
    path = Path(model_dir).expanduser().resolve()
    config, arrays = load_policy(path)
    return Opponent(
        path=path,
        obs=ObsConfig(**config["obs"]),
        action=ActionConfig(**config["action"]),
        activation=config["network"]["activation"],
        policy=jax.tree.map(jnp.asarray, arrays),
        freq=int(config["freq"]),
    )


class OpponentPool:
    """A fixed set of frozen opponents with per-episode sampling weights."""

    def __init__(
        self, model_dirs: Sequence[str | Path], freq: int, weights: Sequence[float] | None = None
    ) -> None:
        """Load all opponents; they must run at the env's control frequency."""
        if not model_dirs:
            raise ValueError("The multi-drone env needs at least one opponent")
        self.opponents = [load(d) for d in model_dirs]
        for opponent in self.opponents:
            if opponent.freq != freq:
                raise ValueError(f"{opponent.path} runs at {opponent.freq} Hz, the env at {freq}")
        weights = [1.0] * len(self.opponents) if weights is None else list(weights)
        if len(weights) != len(self.opponents) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Need one nonnegative weight per opponent with a positive sum")
        self.probs = jnp.asarray(weights, jnp.float32) / sum(weights)

    def __len__(self) -> int:
        """Number of opponents."""
        return len(self.opponents)

    @property
    def needs_battery(self) -> bool:
        """True if any opponent observes the battery voltage."""
        return any(o.obs.battery for o in self.opponents)

    def sample(self, key: Array, n: int) -> Array:
        """Draw one opponent index per world, shape (n,)."""
        return jax.random.choice(key, len(self.opponents), (n,), p=self.probs)

    def act(
        self,
        index: Array,
        own: dict[str, Array],
        other: dict[str, Array],
        other_present: Array,
        previous: Array,
        battery: Array | None,
    ) -> tuple[Array, Array]:
        """Actions and commands (n, 4) of each world's drawn opponent."""
        action = jnp.zeros_like(previous)
        command = jnp.zeros_like(previous)
        for i, opponent in enumerate(self.opponents):
            a, c = opponent.act(own, other, other_present, previous, battery)
            chosen = (index == i)[:, None]
            action = jnp.where(chosen, a, action)
            command = jnp.where(chosen, c, command)
        return action, command
