"""Batched Brax environment over the course's functional race core (attitude mode).

The adapter is natively batched: ``reset`` takes (n, 2) keys and ``step`` (n, 4) actions, so it is
used with ``wrap_env=False`` in Brax PPO. It performs its own auto-reset (official reset, then path
starts for a share of the done worlds) and maintains the fields Brax expects in ``State.info``:
``truncation``, ``steps``, ``episode_done`` and ``episode_metrics``.

Episode ends: crash/out of bounds/flight-rule failure (terminated), lap finished (on the step
the last gate is passed) or the time limit (truncation, bootstrapped by Brax's truncation masking).

Every episode draws an aggressiveness knob ``a`` (``aggressiveness.py``). It is part of the
observation and sets the episode's tilt limit, motor penalty, time cost and progress cap. The
tilt rule runs at 500 Hz in every preset; the 10 cm floor and takeoff grace only with
``residual``. With ``eval_levels``, world i uses level i mod len and the metrics
``a{j}_*`` separate the levels.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import Env, State
from jax import Array

from lsy_drone_racing.control.rl_race.env_wrapper import aggressiveness, path, rewards, rules
from lsy_drone_racing.control.rl_race.env_wrapper.actions import (
    ACTION_SIZE,
    ActionConfig,
    to_command,
)
from lsy_drone_racing.control.rl_race.env_wrapper.aggressiveness import AggressivenessConfig
from lsy_drone_racing.control.rl_race.env_wrapper.observations import (
    ObsConfig,
    encode,
    squeeze_drone_axis,
)
from lsy_drone_racing.control.rl_race.env_wrapper.starts import StartConfig, build_path_start

from .sim_to_real_wrapper import SimToReal, SimToRealConfig
from .sim_to_real_wrapper.config import environment_options

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config" / "level2.toml"

# Per-step metrics; Brax sums them over an episode (training logs and evaluation).
METRICS = (
    "gates",
    "finished",
    "crashed",
    "timeout",
    "official_done",
    "success",
    "lap_time",
    "low_height_failure",
    "tilt_failure",
    "takeoff_failure",
    "motor_peak_fraction_sum",
    "aggressiveness_sum",
    *(f"r_{name}" for name in rewards.COMPONENTS),
)
# Per-level evaluation metrics, named a{level index}_{name}.
LEVEL_METRICS = (
    "official_done",
    "success",
    "lap_time",
    "crashed",
    "tilt_failure",
    "motor_peak_fraction_sum",
    "speed_sum",
    "steps",
)


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the training problem besides the track config file."""

    max_episode_steps: int = 1250
    action: ActionConfig = field(default_factory=ActionConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    reward: rewards.RewardConfig = field(default_factory=rewards.RewardConfig)
    start: StartConfig = field(default_factory=StartConfig)
    reference_path: str = "hermite"
    sim_to_real: SimToRealConfig = field(default_factory=SimToRealConfig)
    aggressiveness: AggressivenessConfig = field(default_factory=AggressivenessConfig)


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
        if self.cfg.reference_path not in {"hermite", "dynamic"}:
            raise ValueError("reference_path must be hermite or dynamic")
        self.n_envs = int(n_envs)
        self.config_path = Path(config_path or DEFAULT_CONFIG).expanduser().resolve()
        config = load_config(self.config_path)
        config.sim.render = False
        self.freq = int(config.env.freq)
        profile = self.cfg.sim_to_real
        core = VecDroneRaceEnv(
            num_envs=self.n_envs,
            freq=config.env.freq,
            sim_config=config.sim,
            track=config.env.track,
            sensor_range=config.env.sensor_range,
            control_mode="attitude",
            **environment_options(profile, config.env),
            seed=seed,
            max_episode_steps=self.cfg.max_episode_steps,
            device=device,
            gate_margin=profile.gate_margin if profile.preset != "none" else 0.0,
        )
        # Resets are done here (with path starts), not by the core.
        core.settings = core.settings.replace(autoreset=False)
        self._s2r = SimToReal(core, profile) if profile.preset != "none" else None
        # The 10 cm floor and takeoff grace belong to the residual sim-to-real stage;
        # pure simulation keeps only the knob rules (min_height_m = 0 disables both).
        knob_cfg = self.cfg.aggressiveness
        if profile.preset != "residual":
            knob_cfg = replace(knob_cfg, min_height_m=0.0)
        self._rule_cfg = knob_cfg
        core.sim.data = core.data.sim_data
        rules.install(core.sim, knob_cfg)
        core.data = core.data.replace(sim_data=core.sim.data)
        core._reset = core.build_reset_fn()
        core._step = core.build_step_fn()
        self._core = core
        self._template = core.data
        low, high = core.single_action_space.low, core.single_action_space.high
        action_cfg = self.cfg.action
        self.action_cfg = ActionConfig(
            roll_limit_deg=action_cfg.roll_limit_deg,
            pitch_limit_deg=action_cfg.pitch_limit_deg,
            yaw_limit_deg=action_cfg.yaw_limit_deg,
            thrust_min=float(low[3] + (high[3] - low[3]) * action_cfg.thrust_min_fraction),
            thrust_max=float(low[3] + (high[3] - low[3]) * action_cfg.thrust_max_fraction),
        )
        self.start_pos = jnp.asarray(np.asarray(config.env.track.drones[0]["pos"], np.float32))
        self._reference_polyline = (
            path.build_dynamic_polyline(config.env.track)
            if self.cfg.reference_path == "dynamic"
            else None
        )
        self._path_start = build_path_start(
            self.cfg.start, core.build_contact_check_fn(), self.start_pos, self._reference_polyline
        )
        self.n_seq = int(core.data.gate_sequence.shape[0])
        levels = self.cfg.aggressiveness.eval_levels
        self.metric_names = METRICS + tuple(
            f"a{j}_{name}" for j in range(len(levels)) for name in LEVEL_METRICS
        )
        self._level = jnp.arange(self.n_envs) % max(len(levels), 1)

    # Brax Env interface -------------------------------------------------------------------------

    @property
    def observation_size(self) -> int:
        """Feature dimension."""
        return self.cfg.obs.size

    @property
    def action_size(self) -> int:
        """[roll, pitch, yaw, thrust]."""
        return ACTION_SIZE

    @property
    def backend(self) -> str:
        """Physics comes from crazyflow, not a Brax pipeline."""
        return "crazyflow"

    def reset(self, rng: Array) -> State:
        """Reset all worlds; ``rng`` has shape (n_envs, 2)."""
        from lsy_drone_racing.envs.race_core import obs as race_obs

        key = rng[0]
        key, sim_key, start_key = jax.random.split(key, 3)
        data = self._template
        # Brax passes raw uint32 keys; crazyflow stores typed keys (jax.random.key).
        sim_key = jax.random.wrap_key_data(sim_key)
        data = data.replace(
            sim_data=data.sim_data.replace(core=data.sim_data.core.replace(rng_key=sim_key))
        )
        data, _ = self._core._reset(data, None, None)
        everyone = jnp.ones(self.n_envs, dtype=bool)
        data, official = self._apply_starts(data, everyone, start_key)
        previous_action = jnp.zeros((self.n_envs, ACTION_SIZE), jnp.float32)
        key, knob_key = jax.random.split(key)
        a = aggressiveness.sample(self.cfg.aggressiveness, knob_key, self.n_envs)
        raw = squeeze_drone_axis(race_obs(data))
        s2r = None
        if self._s2r is not None:
            key, perturb_key = jax.random.split(key)
            s2r = self._s2r.update(None, raw, everyone, perturb_key)
            data = self._s2r.apply(data, s2r)
            raw = self._s2r.observe(raw, s2r)
        data = self._reset_rules(data, everyone, a)
        zeros = jnp.zeros(self.n_envs, jnp.float32)
        metrics = {name: zeros for name in self.metric_names}
        info = {
            "rng": key,
            "aggressiveness": a,
            "previous_action": previous_action,
            "official": official.astype(jnp.float32),
            "truncation": zeros,
            "steps": zeros,
            "episode_done": zeros,
            "episode_metrics": {"sum_reward": zeros, "length": zeros, **metrics},
        }
        if s2r is not None:
            info["sim_to_real"] = s2r
        return State(
            pipeline_state=data,
            obs=encode(raw, previous_action, a, self.cfg.obs),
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
        perturb = state.info.get("sim_to_real")
        command = to_command(action, self.action_cfg)
        if self._s2r is not None:
            command, perturb = self._s2r.command(command, perturb)
        data, (raw, _, terminated, truncated, _) = self._core._step(data, command)
        if self._s2r is not None:
            terminated = terminated | self._s2r.guard(data, perturb)
        raw = squeeze_drone_axis(raw)
        a = state.info["aggressiveness"]
        knob = aggressiveness.knobs(self.cfg.aggressiveness, a)
        p = data.sim_data.plugins[rules.PLUGIN]
        # A rule failure ends the episode and voids a gate crossed on the same step.
        failed = rules.failed(data.sim_data)[:, 0]
        terminated, truncated = terminated[:, 0] | failed, truncated[:, 0]
        passed = jnp.where(failed, prev_passed, raw["n_gates_passed"].astype(jnp.int32))
        motor_cost = (p.motor_cost_sum / jnp.maximum(p.motor_samples, 1))[:, 0]
        rule_metrics = {
            "low_height_failure": p.height_failed[:, 0].astype(jnp.float32),
            "tilt_failure": p.tilt_failed[:, 0].astype(jnp.float32),
            "takeoff_failure": p.takeoff_failed[:, 0].astype(jnp.float32),
            "motor_peak_fraction_sum": p.peak_motor_fraction[:, 0],
        }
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
            polyline_fn=self._reference_polyline,
        )
        official = state.info["official"]
        seconds = data.steps.astype(jnp.float32) / self.freq
        lap_seconds = jnp.where(official > 0, seconds, self.cfg.reward.lap_ref)
        reward, components = rewards.compute(
            self.cfg.reward,
            event,
            raw["ang_vel"],
            progress,
            lap_seconds,
            time_scale=knob["time_scale"],
            progress_cap=knob["progress_speed"] / self.freq,
            motor_penalty=knob["motor_penalty"] * motor_cost,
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
            "timeout": timeout.astype(jnp.float32),
            "official_done": donef * official,
            "success": finishedf * official,
            "lap_time": finishedf * official * seconds,
            **rule_metrics,
            "aggressiveness_sum": a,
            **{f"r_{name}": value for name, value in components.items()},
        }
        per_level = dict(
            metrics, speed_sum=jnp.linalg.norm(raw["vel"], axis=-1), steps=jnp.ones(self.n_envs)
        )
        for j in range(len(self.cfg.aggressiveness.eval_levels)):
            mine = (self._level == j).astype(jnp.float32)
            metrics.update({f"a{j}_{n}": per_level[n] * mine for n in LEVEL_METRICS})
        episode = state.info["episode_metrics"]
        keep = 1.0 - state.info["episode_done"]
        episode = {name: value * keep for name, value in episode.items()}
        episode["sum_reward"] = episode["sum_reward"] + reward
        episode["length"] = episode["length"] + 1.0
        for name, value in metrics.items():
            episode[name] = episode[name] + value

        # Auto-reset finished worlds: official reset, then path starts for a share of them.
        key, start_key = jax.random.split(state.info["rng"])
        data, _ = self._core._reset(data, None, done)
        data, new_official = self._apply_starts(data, done, start_key)
        official = jnp.where(done, new_official.astype(jnp.float32), official)
        previous_action = jnp.where(done[:, None], 0.0, jnp.clip(action, -1.0, 1.0))
        key, knob_key = jax.random.split(key)
        new_a = aggressiveness.sample(self.cfg.aggressiveness, knob_key, self.n_envs)
        a = jnp.where(done, new_a, a)
        next_raw = squeeze_drone_axis(race_obs(data))
        s2r = None
        if self._s2r is not None:
            key, perturb_key = jax.random.split(key)
            s2r = self._s2r.update(perturb, next_raw, done, perturb_key)
            data = self._s2r.apply(data, s2r)
            next_raw = self._s2r.observe(next_raw, s2r)
        data = self._reset_rules(data, done, a)
        info = {
            "rng": key,
            "aggressiveness": a,
            "previous_action": previous_action,
            "official": official,
            "truncation": timeout.astype(jnp.float32),
            "steps": steps_taken,  # episode length including this step (read by Brax eval)
            "episode_done": donef,
            "episode_metrics": episode,
        }
        if s2r is not None:
            info["sim_to_real"] = s2r
        return State(
            pipeline_state=data,
            obs=encode(next_raw, previous_action, a, self.cfg.obs),
            reward=reward,
            done=donef,
            metrics=metrics,
            info=info,
        )

    # Helpers ------------------------------------------------------------------------------------

    def _reset_rules(self, data: Any, mask: Array, a: Array) -> Any:
        """Re-arm the flight rules of the worlds in ``mask`` with their episode tilt limit."""
        cos_tilt = aggressiveness.knobs(self.cfg.aggressiveness, a)["cos_tilt"]
        sim_data = rules.reset(data.sim_data, mask[:, None], self._rule_cfg, cos_tilt[:, None])
        return data.replace(sim_data=sim_data)

    def _apply_starts(self, data: Any, mask: Array, key: Array) -> tuple[Any, Array]:
        """Turn a share of the freshly reset worlds in ``mask`` into path starts.

        Returns the data and a (n,) flag that is True where the world uses an official start.
        """
        choose_key, path_key = jax.random.split(key)
        want_path = mask & (
            jax.random.uniform(choose_key, (self.n_envs,)) >= self.cfg.start.official_prob
        )
        data, accepted = self._path_start(data, want_path, path_key)
        return data, ~accepted
