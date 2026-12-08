"""Frozen opponent policies, loaded from exports and run inside the jitted multi-drone env.

An opponent is an exported model directory (``config.json`` + ``policy.msgpack``, the format the
competition controller deploys). Each opponent keeps its own observation layout, normalizer,
network and action limits and encodes the official observation itself, exactly as its deployed
controller would. Policies with different layouts (solo 49 features, battery, opponent features)
or network sizes can therefore race in one pool.

A pool entry ``"pid:LOW-HIGH"`` (or ``"pid:SPEED"``) is the scripted PID racer of ``rl_race/pid.py``
instead, ``"mpc:LOW-HIGH"`` the MPC racer of ``rl_race/mpc.py``; their cruise speed is drawn
uniformly from [LOW, HIGH] m/s per episode.

Every world draws one opponent per episode (categorical over the pool weights). All opponents
are evaluated for all worlds and the drawn one is selected; for a handful of small MLPs and the
scripted racers this costs little next to the physics. Their memory (integral, path progress,
start, speed, MPC plan) lives in the pool state, which the env carries in ``State.info``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.rl_race import mpc, pid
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


SCRIPTED = {"pid": (pid, pid.PIDConfig()), "mpc": (mpc, mpc.MPCConfig())}


@dataclass(frozen=True)
class ScriptedOpponent:
    """A scripted racer (``kind`` "pid" or "mpc") with a per-episode speed in [low, high] m/s."""

    kind: str
    low: float
    high: float

    @property
    def path(self) -> str:
        """Pool entry name (in place of an export path)."""
        return f"{self.kind}:{self.low:g}-{self.high:g}"


def parse_scripted(entry: str) -> ScriptedOpponent | None:
    """``"pid:1.6-2.0"``, ``"mpc:2.0-2.5"`` or ``"pid:1.8"``; None for anything else."""
    kind, sep, speeds = str(entry).partition(":")
    if not sep or kind not in SCRIPTED:
        return None
    low, _, high = speeds.partition("-")
    low, high = float(low), float(high or low)
    if not 0 < low <= high:
        raise ValueError(f"Bad speed range in {entry!r}")
    return ScriptedOpponent(kind, low, high)


def load(model_dir: str | Path) -> Opponent | ScriptedOpponent:
    """Load an export directory (or parse a ``pid:``/``mpc:`` entry) as a frozen opponent."""
    scripted = parse_scripted(str(model_dir))
    if scripted is not None:
        return scripted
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
        self,
        model_dirs: Sequence[str | Path],
        freq: int,
        weights: Sequence[float] | None = None,
        mass: float = 0.0,
        command_low: Array | None = None,
        command_high: Array | None = None,
    ) -> None:
        """Load all opponents; policies must run at the env's control frequency.

        ``mass`` (nominal drone mass) and the command limits are needed for scripted opponents.
        """
        if not model_dirs:
            raise ValueError("The multi-drone env needs at least one opponent")
        self.opponents = [load(d) for d in model_dirs]
        for opponent in self.opponents:
            if isinstance(opponent, Opponent) and opponent.freq != freq:
                raise ValueError(f"{opponent.path} runs at {opponent.freq} Hz, the env at {freq}")
        weights = [1.0] * len(self.opponents) if weights is None else list(weights)
        if len(weights) != len(self.opponents) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Need one nonnegative weight per opponent with a positive sum")
        self.probs = jnp.asarray(weights, jnp.float32) / sum(weights)
        self.freq = freq
        self.scripted = {
            kind: [
                i
                for i, o in enumerate(self.opponents)
                if isinstance(o, ScriptedOpponent) and o.kind == kind
            ]
            for kind in SCRIPTED
        }
        self.scripted = {kind: ids for kind, ids in self.scripted.items() if ids}
        if self.scripted and (mass <= 0 or command_low is None or command_high is None):
            raise ValueError("Scripted opponents need the drone mass and the command limits")
        self.mass = mass
        self.command_low, self.command_high = command_low, command_high

    def __len__(self) -> int:
        """Number of opponents."""
        return len(self.opponents)

    @property
    def needs_battery(self) -> bool:
        """True if any opponent observes the battery voltage."""
        return any(isinstance(o, Opponent) and o.obs.battery for o in self.opponents)

    def sample(self, key: Array, n: int) -> Array:
        """Draw one opponent index per world, shape (n,)."""
        return jax.random.choice(key, len(self.opponents), (n,), p=self.probs)

    def init_state(self, key: Array, index: Array, own: dict[str, Array]) -> dict[str, Array]:
        """Opponent memory for fresh episodes: scripted racers' state with the drawn speeds."""
        u = jax.random.uniform(key, index.shape)
        state = {}
        for kind, ids in self.scripted.items():
            speed = jnp.ones(index.shape, jnp.float32)  # worlds without this kind: unused
            for i in ids:
                o = self.opponents[i]
                speed = jnp.where(index == i, o.low + u * (o.high - o.low), speed)
            module, cfg = SCRIPTED[kind]
            state[kind] = module.init_state(own, speed, cfg)
        return state

    def reset_state(
        self, state: dict[str, Array], fresh: dict[str, Array], mask: Array
    ) -> dict[str, Array]:
        """Take ``fresh`` (from ``init_state``) for the worlds in ``mask``."""

        def pick(old: Array, new: Array) -> Array:
            m = mask.reshape(mask.shape + (1,) * (old.ndim - mask.ndim))
            return jnp.where(m, new, old)

        return jax.tree.map(pick, state, fresh)

    def act(
        self,
        index: Array,
        own: dict[str, Array],
        other: dict[str, Array],
        other_present: Array,
        previous: Array,
        battery: Array | None,
        state: dict[str, Array] | None = None,
    ) -> tuple[Array, Array, dict[str, Array]]:
        """Actions, commands (n, 4) and the new state of each world's drawn opponent.

        Scripted opponents report zero actions (only exported policies observe their last action).
        """
        state = state or {}
        action = jnp.zeros_like(previous)
        command = jnp.zeros_like(previous)
        for i, opponent in enumerate(self.opponents):
            if isinstance(opponent, ScriptedOpponent):
                continue
            a, c = opponent.act(own, other, other_present, previous, battery)
            chosen = (index == i)[:, None]
            action = jnp.where(chosen, a, action)
            command = jnp.where(chosen, c, command)
        for kind, ids in self.scripted.items():
            # Entries of one kind share the gains; they differ only by the speed in the state.
            module, cfg = SCRIPTED[kind]
            c, new = module.control(cfg, self.mass, self.freq, own, state[kind])
            c = jnp.clip(c, self.command_low, self.command_high)
            command = jnp.where(jnp.isin(index, jnp.asarray(ids))[:, None], c, command)
            state = {**state, kind: new}
        return action, command, state
