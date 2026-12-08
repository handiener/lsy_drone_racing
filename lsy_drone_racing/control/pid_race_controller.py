"""Slow gate-following PID racer (see ``rl_race/pid.py``) for the official sim and deploy loops.

Settings in ``[controller]`` (or the rank's ``[[controller]]`` entry): ``speed`` and any other
``PIDConfig`` field. In multi-drone races it flies ``info["rank"]``'s drone and ignores the others.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.rl_race import pid
from lsy_drone_racing.control.rl_race.controller import controller_settings, env_setting


class PIDRaceController(Controller):
    """Gate-following PID with obstacle repulsion; attitude commands at the env frequency."""

    planner: Any = pid  # module with control(cfg, mass, freq, obs, state) and init_state
    config_class: Any = pid.PIDConfig

    def __init__(self, obs: dict, info: dict, config: Any) -> None:
        """Read the settings and compile the control step before the timed loop."""
        super().__init__(obs, info, config)
        self.rank = info.get("rank") if info else None
        multi = np.ndim(obs["pos"]) == 2
        if multi and self.rank is None:
            raise RuntimeError("Multi-drone observation without info['rank']")
        if env_setting(config, self.rank, "control_mode") != "attitude":
            raise ValueError("PIDRaceController requires env.control_mode = 'attitude'")
        settings = controller_settings(config, self.rank)
        names = {f.name for f in fields(self.config_class)}
        values = {k: v for k, v in dict(settings).items() if k in names}
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
        self.cfg = self.config_class(**values)
        mass = float(load_dynamics_params(config.sim.dynamics, config.sim.drone)["mass"])
        freq = float(env_setting(config, self.rank, "freq"))
        rank, cfg, planner = self.rank, self.cfg, self.planner

        def own(observation: dict) -> dict:
            return {
                k: jnp.asarray(v)[rank] if multi else jnp.asarray(v) for k, v in observation.items()
            }

        def step(observation: dict, state: dict) -> tuple[jax.Array, dict]:
            return planner.control(cfg, mass, freq, own(observation), state)

        self._step = jax.jit(step)
        self._own = own
        self._state = None
        start = planner.init_state(own(obs), cfg.speed, cfg)
        self._step(obs, start)[0].block_until_ready()  # compile outside the timed loop

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Return [roll, pitch, yaw, thrust]."""
        if self._state is None:  # first step of an episode: the path starts here
            self._state = self.planner.init_state(self._own(obs), self.cfg.speed, self.cfg)
        command, self._state = self._step(obs, self._state)
        return np.asarray(command, dtype=np.float32)

    def step_callback(self, *args: Any, **kwargs: Any) -> bool:
        """Never end the episode early."""
        return False

    def episode_reset(self) -> None:
        """Forget the integral, path progress and start position between episodes."""
        self._state = None
