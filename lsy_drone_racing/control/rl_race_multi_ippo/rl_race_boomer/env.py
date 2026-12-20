"""The two-drone race of IPPO with a boomer as agent 0."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import jax
import jax.numpy as jnp

from ..env_wrapper.env import FREQ, IPPORaceEnv
from . import rewards


class BoomerRaceEnv(IPPORaceEnv):
    """Same world, rules and observations; agent 0 has its own reward and starts late."""

    def __init__(self, *args: Any, boomer: rewards.BoomerConfig, **kwargs: Any) -> None:
        """Take the arguments of the race and the hunting terms."""
        self.boomer = boomer
        super().__init__(*args, **kwargs)

    def _draw_delay(self, key: Any) -> Any:
        """Late in a share of the races, so that the boomer is often behind and learns to hunt."""
        late_key, key = jax.random.split(key)
        low, high = self.boomer.delay_s
        late = jax.random.bernoulli(late_key, self.boomer.late_share, (self.n_envs,))
        return late * jax.random.uniform(key, (self.n_envs,), minval=low, maxval=high)

    def _hold(self, prev: Any, data: Any, a: Any, delay: Any) -> Any:
        """Keep the waiting boomer at its start place; its takeoff rule starts with its flight."""
        held = (prev.steps < delay * FREQ)[:, None] & jnp.array([True, False])
        held &= ~data.disabled_drones
        states = jax.tree.map(
            lambda old, new: jnp.where(held.reshape(*held.shape, *[1] * (new.ndim - 2)), old, new),
            prev.sim_data.states,
            data.sim_data.states,
        )
        return self._arm(data.replace(sim_data=data.sim_data.replace(states=states)), held, a)

    def _reward(self, prev: Any, a: Any, **event: Any) -> tuple:
        position = prev.sim_data.states.pos
        return rewards.compute(
            self.boomer,
            self.cfg.reward,
            seconds=prev.steps / FREQ,
            a=a[:, 0],
            previous_separation=jnp.linalg.norm(position[:, 0] - position[:, 1], axis=-1),
            **event,
        )

    def env_record(self) -> dict:
        """Problem description; ``ippo.boomer`` marks the opponent kind for the league."""
        record = super().env_record()
        record["ippo"]["boomer"] = asdict(self.boomer)
        return record
