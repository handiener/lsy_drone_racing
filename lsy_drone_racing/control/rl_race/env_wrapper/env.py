"""Batched Brax environment over the course's functional race core (attitude mode).

The adapter is natively batched: ``reset`` takes (n, 2) keys and ``step`` (n, 4) actions, so it is
used with ``wrap_env=False`` in Brax PPO. It performs its own auto-reset (official reset, then path
starts for a share of the done worlds) and maintains the fields Brax expects in ``State.info``:
``truncation``, ``steps``, ``episode_done`` and ``episode_metrics``.

With ``EnvConfig.limits`` enabled, each episode draws an aggressiveness input a (policy input),
the applied command is rate-limited and floored, and exceeding the speed limit ends the episode
as a crash (see ``limits.py``).

With ``EnvConfig.takeoff_timeout_s`` set, an episode that has not risen ``takeoff_height_m``
above its start height within that time ends as a crash (official starts begin on the pad; path
starts are airborne from the first step).

Episode ends: crash/out of bounds/over speed/no takeoff (terminated), lap finished (on the step the last gate is
passed) or the time limit (truncation, bootstrapped by Brax's truncation masking).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import Env, State
from jax import Array

from lsy_drone_racing.control.rl_race.env_wrapper import limits, path, rewards
from lsy_drone_racing.control.rl_race.env_wrapper.actions import (
    ActionConfig,
    to_action,
    to_command,
)
from lsy_drone_racing.control.rl_race.env_wrapper.observations import (
    ObsConfig,
    encode,
    squeeze_drone_axis,
)
from lsy_drone_racing.control.rl_race.env_wrapper.starts import StartConfig, build_path_start

CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"
DEFAULT_CONFIG = CONFIG_DIR / "level2.toml"


def resolve_config(config: str | Path | None) -> Path:
    """Resolve a track config: an existing path, or a file name in the repository's ``config/``."""
    if config is None:
        return DEFAULT_CONFIG
    path = Path(config).expanduser()
    if path.exists():
        return path.resolve()
    if (CONFIG_DIR / path).exists():
        return (CONFIG_DIR / path).resolve()
    raise FileNotFoundError(f"Track config {config} not found (also not in {CONFIG_DIR})")


# Per-step metrics; Brax sums them over an episode (training logs and evaluation).
METRICS = (
    "gates",
    "finished",
    "crashed",
    "overspeed",
    "no_takeoff",
    "timeout",
    "official_done",
    "success",
    "lap_time",
    *(f"r_{name}" for name in rewards.COMPONENTS),
)


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the training problem besides the track config file."""

    max_episode_steps: int = 750
    # End episodes at the config's [env.track.safety_limits] (the real arena) instead of the
    # simulator's fixed +-3 m box. Off by default to keep earlier runs reproducible.
    track_bounds: bool = False
    action: ActionConfig = field(default_factory=ActionConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    reward: rewards.RewardConfig = field(default_factory=rewards.RewardConfig)
    start: StartConfig = field(default_factory=StartConfig)
    # Training-only safety margin [m]: the drone's collision box grows by this much on every side,
    # so policies keep clear of gate frames and poles. 0 keeps the real size (earlier runs).
    collision_margin: float = 0.0
    limits: limits.LimitConfig = field(default_factory=limits.LimitConfig)
    # End an episode as a crash if the drone has not climbed ``takeoff_height_m`` above its start
    # height within this many seconds. None disables the check (earlier runs).
    takeoff_timeout_s: float | None = None
    takeoff_height_m: float = 0.1


class RaceEnv(Env):
    """Single-drone Level 2 race as a batched Brax environment."""

    def __init__(
        self,
        n_envs: int,
        cfg: EnvConfig | None = None,
        config_path: str | Path | None = None,
        device: str = "gpu",
        seed: int = 0,
    ) -> None:
        """Build the course simulator for ``n_envs`` parallel worlds."""
        from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
        from lsy_drone_racing.utils import load_config

        self.cfg = cfg or EnvConfig()
        self.n_envs = int(n_envs)
        self.config_path = resolve_config(config_path)
        config = load_config(self.config_path)
        config.sim.render = False
        self.freq = int(config.env.freq)
        core = VecDroneRaceEnv(
            num_envs=self.n_envs,
            freq=config.env.freq,
            sim_config=config.sim,
            track=config.env.track,
            sensor_range=config.env.sensor_range,
            control_mode="attitude",
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=seed,
            max_episode_steps=self.cfg.max_episode_steps,
            device=device,
            collision_margin=self.cfg.collision_margin,
        )
        if self.cfg.track_bounds:
            limits = config.env.track.safety_limits
            device_of = core.data.pos_limit_low.device
            core.data = core.data.replace(
                pos_limit_low=jax.device_put(
                    jnp.asarray(limits.pos_limit_low, jnp.float32), device_of
                ),
                pos_limit_high=jax.device_put(
                    jnp.asarray(limits.pos_limit_high, jnp.float32), device_of
                ),
            )
        # Resets are done here (with path starts), not by the core.
        core.settings = core.settings.replace(autoreset=False)
        core._step = core.build_step_fn()
        self._core = core
        self._template = core.data
        low, high = core.single_action_space.low, core.single_action_space.high
        action_cfg = self.cfg.action
        thrust_max = float(low[3] + (high[3] - low[3]) * action_cfg.thrust_max_fraction)
        if action_cfg.thrust_cap is not None:
            thrust_max = min(thrust_max, float(action_cfg.thrust_cap))
        self.action_cfg = ActionConfig(
            roll_limit_deg=action_cfg.roll_limit_deg,
            pitch_limit_deg=action_cfg.pitch_limit_deg,
            yaw_limit_deg=action_cfg.yaw_limit_deg,
            thrust_min=float(low[3] + (high[3] - low[3]) * action_cfg.thrust_min_fraction),
            thrust_max=thrust_max,
            hold_yaw=action_cfg.hold_yaw,
            hover_centered=action_cfg.hover_centered,
            thrust_hover=hover_thrust(config, float(np.mean(core.drone_mass))) if action_cfg.hover_centered else None,
        )
        if self.cfg.obs.action_dim != self.action_cfg.size:
            raise ValueError("ObsConfig.action_dim must match the number of actions")
        if self.cfg.obs.aggressiveness and not self.cfg.limits.enabled:
            raise ValueError("The aggressiveness input needs the limits enabled")
        self.start_pos = jnp.asarray(np.asarray(config.env.track.drones[0]["pos"], np.float32))
        self._path_start = build_path_start(
            self.cfg.start, core.build_contact_check_fn(), self.start_pos
        )
        self.n_seq = int(core.data.gate_sequence.shape[0])

    # Brax Env interface -------------------------------------------------------------------------

    @property
    def observation_size(self) -> int:
        """Feature dimension."""
        return self.cfg.obs.size

    @property
    def action_size(self) -> int:
        """[roll, pitch, yaw, thrust], or [roll, pitch, thrust] with a held yaw."""
        return self.action_cfg.size

    @property
    def backend(self) -> str:
        """Physics comes from crazyflow, not a Brax pipeline."""
        return "crazyflow"

    def reset(self, rng: Array) -> State:
        """Reset all worlds; ``rng`` has shape (n_envs, 2)."""
        from lsy_drone_racing.envs.race_core import obs as race_obs

        key = rng[0]
        key, sim_key, start_key, aggr_key = jax.random.split(key, 4)
        data = self._template
        # Brax passes raw uint32 keys; crazyflow stores typed keys (jax.random.key).
        sim_key = jax.random.wrap_key_data(sim_key)
        data = data.replace(
            sim_data=data.sim_data.replace(core=data.sim_data.core.replace(rng_key=sim_key))
        )
        data, _ = self._core._reset(data, None, None)
        everyone = jnp.ones(self.n_envs, dtype=bool)
        aggr = limits.sample(self.cfg.limits, aggr_key, self.n_envs)
        data, official = self._apply_starts(data, everyone, start_key, aggr)
        applied = self._initial_command()
        previous_action = to_action(applied, self.action_cfg)
        raw = squeeze_drone_axis(race_obs(data))
        zeros = jnp.zeros(self.n_envs, jnp.float32)
        start_z = raw["pos"][:, 2]
        metrics = {name: zeros for name in METRICS}
        info = {
            "rng": key,
            "previous_action": previous_action,
            "applied": applied,
            "aggressiveness": aggr,
            "official": official.astype(jnp.float32),
            "start_z": start_z,
            "airborne": (~official).astype(jnp.float32),
            "truncation": zeros,
            "steps": zeros,
            "episode_done": zeros,
            "episode_metrics": {"sum_reward": zeros, "length": zeros, **metrics},
        }
        return State(
            pipeline_state=data,
            obs=encode(raw, previous_action, self.cfg.obs, aggr),
            reward=zeros,
            done=zeros,
            metrics=metrics,
            info=info,
        )

    def step(self, state: State, action: Array) -> State:
        """Advance all worlds by one control step and auto-reset finished episodes."""
        from lsy_drone_racing.envs.race_core import obs as race_obs

        data = state.pipeline_state
        prev = squeeze_drone_axis(race_obs(data))
        prev_passed = prev["n_gates_passed"].astype(jnp.int32)
        aggr = state.info["aggressiveness"]
        command = limits.apply(
            self.cfg.limits,
            to_command(action, self.action_cfg),
            state.info["applied"],
            aggr,
            self.freq,
        )
        data, (raw, _, terminated, truncated, _) = self._core._step(data, command)
        raw = squeeze_drone_axis(raw)
        terminated, truncated = terminated[:, 0], truncated[:, 0]
        overspeed = jnp.linalg.norm(raw["vel"], axis=-1) > limits.max_speed(self.cfg.limits, aggr)
        overspeed = overspeed & ~terminated
        airborne = (state.info["airborne"] > 0) | (
            raw["pos"][:, 2] > state.info["start_z"] + self.cfg.takeoff_height_m
        )
        if self.cfg.takeoff_timeout_s is None:
            no_takeoff = jnp.zeros_like(terminated)
        else:
            late = data.steps >= round(self.cfg.takeoff_timeout_s * self.freq)
            no_takeoff = late.reshape(-1) & ~airborne & ~terminated & ~overspeed
        terminated = terminated | overspeed | no_takeoff
        passed = raw["n_gates_passed"].astype(jnp.int32)
        event = rewards.events(prev_passed, passed, terminated, self.n_seq)
        progress = path.arc_progress(
            data.gates_pos,
            data.gates_quat,
            data.gate_sequence,
            data.gate_sequence_direction,
            prev_passed,
            self.start_pos,
            prev["pos"],
            raw["pos"],
            lateral_weight=self.cfg.reward.path_lateral,
            obstacles_pos=data.obstacles_pos,
        )
        official = state.info["official"]
        seconds = data.steps.astype(jnp.float32) / self.freq
        lap_seconds = jnp.where(official > 0, seconds, self.cfg.reward.lap_ref)
        cmd_rate_sq = jnp.sum(
            ((command[:, :2] - state.info["applied"][:, :2]) * self.freq) ** 2, axis=-1
        )
        reward, components = rewards.compute(
            self.cfg.reward, event, raw["ang_vel"], progress, lap_seconds, cmd_rate_sq
        )

        done = terminated | truncated | event["finished"]
        timeout = truncated & ~terminated & ~event["finished"]
        donef = done.astype(jnp.float32)
        finishedf = event["finished"].astype(jnp.float32)
        steps_taken = data.steps.astype(jnp.float32)
        metrics = {
            "gates": event["gates"].astype(jnp.float32),
            "finished": finishedf,
            "crashed": event["crashed"].astype(jnp.float32),
            "overspeed": overspeed.astype(jnp.float32),
            "no_takeoff": no_takeoff.astype(jnp.float32),
            "timeout": timeout.astype(jnp.float32),
            "official_done": donef * official,
            "success": finishedf * official,
            "lap_time": finishedf * official * seconds,
            **{f"r_{name}": value for name, value in components.items()},
        }
        episode = state.info["episode_metrics"]
        keep = 1.0 - state.info["episode_done"]
        episode = {name: value * keep for name, value in episode.items()}
        episode["sum_reward"] = episode["sum_reward"] + reward
        episode["length"] = episode["length"] + 1.0
        for name, value in metrics.items():
            episode[name] = episode[name] + value

        # Auto-reset finished worlds: official reset, then path starts for a share of them.
        key, start_key, aggr_key = jax.random.split(state.info["rng"], 3)
        aggr = jnp.where(done, limits.sample(self.cfg.limits, aggr_key, self.n_envs), aggr)
        data, _ = self._core._reset(data, None, done)
        data, new_official = self._apply_starts(data, done, start_key, aggr)
        official = jnp.where(done, new_official.astype(jnp.float32), official)
        applied = jnp.where(done[:, None], self._initial_command(), command)
        previous_action = jnp.clip(to_action(applied, self.action_cfg), -1.0, 1.0)
        next_raw = squeeze_drone_axis(race_obs(data))
        start_z = jnp.where(done, next_raw["pos"][:, 2], state.info["start_z"])
        airborne = jnp.where(done, official == 0, airborne)
        info = {
            "rng": key,
            "previous_action": previous_action,
            "applied": applied,
            "aggressiveness": aggr,
            "official": official,
            "start_z": start_z,
            "airborne": airborne.astype(jnp.float32),
            "truncation": timeout.astype(jnp.float32),
            "steps": steps_taken,  # episode length including this step (read by Brax eval)
            "episode_done": donef,
            "episode_metrics": episode,
        }
        return State(
            pipeline_state=data,
            obs=encode(next_raw, previous_action, self.cfg.obs, aggr),
            reward=reward,
            done=donef,
            metrics=metrics,
            info=info,
        )

    # Helpers ------------------------------------------------------------------------------------

    def _initial_command(self) -> Array:
        """(n, 4) command an episode starts from: level, zero yaw, mid thrust (action 0)."""
        zero = jnp.zeros((self.n_envs, self.action_cfg.size), jnp.float32)
        return to_command(zero, self.action_cfg)

    def _apply_starts(
        self, data: Any, mask: Array, key: Array, aggr: Array
    ) -> tuple[Any, Array]:
        """Turn a share of the freshly reset worlds in ``mask`` into path starts.

        Path starts fly at most 90 % of the episode's speed limit. Returns the data and a (n,)
        flag that is True where the world uses an official start.
        """
        choose_key, path_key = jax.random.split(key)
        want_path = mask & (
            jax.random.uniform(choose_key, (self.n_envs,)) >= self.cfg.start.official_prob
        )
        speed_cap = 0.9 * limits.max_speed(self.cfg.limits, aggr)
        data, accepted = self._path_start(data, want_path, path_key, speed_cap)
        return data, ~accepted


def hover_thrust(config: Any, nominal_mass: float) -> float:
    """Commanded collective thrust [N] that holds the track config's mean drone in hover.

    Uses the mean of the ``drone_mass_total`` randomization (else ``nominal_mass``, the sim's)
    divided by the mean ``thrust_gain`` (else 1), since the gain scales the achieved thrust.
    """
    rand = config.env.get("randomizations") or {}
    mass = nominal_mass
    if "drone_mass_total" in rand:
        mass = float(np.mean(rand["drone_mass_total"]["kwargs"]["means"]))
    gain = 1.0
    if "thrust_gain" in rand:
        kwargs = rand["thrust_gain"]["kwargs"]
        gain = 0.5 * (float(kwargs["minval"]) + float(kwargs["maxval"]))
    return mass * 9.81 / gain
