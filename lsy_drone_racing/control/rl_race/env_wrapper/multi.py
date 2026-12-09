"""Two-drone race as a batched Brax environment: one learner against frozen opponents.

Drone 0 is the learner, drone 1 a frozen opponent drawn per episode from an ``OpponentPool``
(exported policies). Both fly in one physical world under the official race rules: touching
each other, a gate or an obstacle disables a drone, and touching the other drone disables both.
The step mirrors the official ``RaceCoreEnv`` step and additionally reports drone-drone contact,
so that collisions can be told apart from other crashes.

The learner's episode ends at its own crash, finish or the time limit (truncation, bootstrapped
like the solo env). The opponent crashing or finishing does not end it. Starts are the official
ones (no path starts); worlds whose drones start closer than ``min_start_distance`` are reset
again, and ``swap_starts`` swaps the two drones' starts in half of the worlds.

Arena bounds, the 5 cm crash margin and the thrust curve apply to both drones; with the thrust
curve every drone gets its own pack per episode. ``max_speed`` > 0 disables the learner (a crash)
whenever it flies faster, to train deliberately slower opponents. ``opponent_hold`` gives the
opponent a head start: per pool entry the longest time (s) the learner waits on the ground,
drawn uniformly per episode, so that the learner has to overtake. ``overtake`` counts gates the
learner reaches first after having reached the previous gate second.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

import jax
import jax.numpy as jnp
from brax.envs.base import Env, State
from crazyflow.sim.sim import sync_sim2mjx
from jax import Array

from lsy_drone_racing.control.rl_race.env_wrapper import rewards, thrust_curve
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ACTION_SIZE, to_command
from lsy_drone_racing.control.rl_race.env_wrapper.env import (
    METRICS,
    EnvConfig,
    apply_track_bounds,
    near_bounds,
    physical_action_config,
    resolve_config,
)
from lsy_drone_racing.control.rl_race.env_wrapper.observations import (
    ObsConfig,
    encode,
    select_drone,
)
from lsy_drone_racing.control.rl_race.env_wrapper.opponents import OpponentPool

if TYPE_CHECKING:
    from pathlib import Path

LEARNER, OPPONENT = 0, 1
MAX_START_RESETS = 64  # resets per world to separate the drones (each try is independent)

MULTI_METRICS = (
    *METRICS,
    *(f"r_{name}" for name in rewards.MULTI_COMPONENTS),
    "win",
    "loss",
    "tie",
    "collision",
    "opponent_finished",
    "opponent_crashed",
    "overtake",
)


@dataclass(frozen=True)
class MultiEnvConfig(EnvConfig):
    """The solo problem definition plus the race against an opponent.

    ``start`` (path starts) is not used: both drones start from the official start.
    """

    max_episode_steps: int = 1500
    track_bounds: bool = True
    obs: ObsConfig = field(default_factory=lambda: ObsConfig(opponent=True))
    multi_reward: rewards.MultiRewardConfig = field(default_factory=rewards.MultiRewardConfig)
    min_start_distance: float = 0.22  # m, horizontal; the cf21B frame diagonal is about 0.2 m
    swap_starts: bool = True
    max_speed: float = 0.0  # m/s; > 0: the learner is disabled (a crash) when it flies faster
    opponent_hold: tuple[float, ...] = ()  # s per opponent; longest learner wait (head start)


class MultiRaceEnv(Env):
    """Learner (drone 0) against a frozen opponent (drone 1) in shared physics."""

    def __init__(
        self,
        n_envs: int,
        opponents: Sequence[str | Path],
        cfg: MultiEnvConfig | None = None,
        config_path: str | Path | None = None,
        device: str = "gpu",
        seed: int = 0,
        opponent_weights: Sequence[float] | None = None,
    ) -> None:
        """Build the two-drone simulator for ``n_envs`` worlds and load the opponents."""
        from lsy_drone_racing.envs import race_core
        from lsy_drone_racing.envs.multi_drone_race import VecMultiDroneRaceEnv
        from lsy_drone_racing.utils import load_config

        self.cfg = cfg or MultiEnvConfig()
        if not self.cfg.obs.opponent:
            raise ValueError("The learner of the multi-drone env needs the opponent features")
        if self.cfg.reward.progress != 0:
            raise ValueError("Multi-drone races use sparse rewards only (progress = 0)")
        self.n_envs = int(n_envs)
        self.config_path = resolve_config(config_path)
        config = load_config(self.config_path)
        config.sim.render = False
        if len(config.env.track.drones) != 2:
            raise ValueError(f"{self.config_path.name} must define exactly two drones")
        # Multi configs list per-controller settings in [[env.kwargs]], solo ones in [env].
        env_kw = config.env.kwargs[0] if "kwargs" in config.env else config.env
        self.freq = int(env_kw["freq"])
        core = VecMultiDroneRaceEnv(
            num_envs=self.n_envs,
            freq=self.freq,
            sim_config=config.sim,
            track=config.env.track,
            sensor_range=env_kw["sensor_range"],
            control_mode="attitude",
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=seed,
            max_episode_steps=self.cfg.max_episode_steps,
            device=device,
        )
        self._bounds = apply_track_bounds(core, config, self.cfg) if self.cfg.track_bounds else None
        if self.cfg.thrust_curve.enabled:
            thrust_curve.install(core)
        core.settings = core.settings.replace(autoreset=False)
        self._core = core
        self._race_core = race_core
        self._template = core.data
        self._physics = self._build_physics()
        low, high = core.single_action_space.low[0], core.single_action_space.high[0]
        self.action_cfg = physical_action_config(self.cfg.action, low, high)
        self.n_seq = int(core.data.gate_sequence.shape[0])
        from crazyflow.dynamics import load_params as load_dynamics_params

        mass = float(load_dynamics_params(config.sim.dynamics, config.sim.drone)["mass"])
        self.opponents = OpponentPool(
            opponents, self.freq, opponent_weights, mass, jnp.asarray(low), jnp.asarray(high)
        )
        hold = tuple(self.cfg.opponent_hold) or (0.0,) * len(self.opponents.opponents)
        if len(hold) != len(self.opponents.opponents):
            raise ValueError(f"opponent_hold needs one entry per opponent ({len(hold)} given)")
        self._hold_max = jnp.asarray(hold, jnp.float32) * self.freq  # steps
        self._hold_command = jnp.asarray([0.0, 0.0, 0.0, low[3]], jnp.float32)
        needs_battery = self.cfg.obs.battery or self.opponents.needs_battery
        if needs_battery and not self.cfg.thrust_curve.enabled:
            raise ValueError("A battery observation needs the thrust curve (rest voltage)")

    # Brax Env interface -------------------------------------------------------------------------

    @property
    def observation_size(self) -> int:
        """Learner feature dimension."""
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
        key, sim_key, start_key, opp_key, pid_key = jax.random.split(rng[0], 5)
        data = self._template
        data = data.replace(
            sim_data=data.sim_data.replace(
                core=data.sim_data.core.replace(rng_key=jax.random.wrap_key_data(sim_key))
            )
        )
        everyone = jnp.ones(self.n_envs, dtype=bool)
        data = self._reset_worlds(data, everyone, start_key)
        tc = None
        if self.cfg.thrust_curve.enabled:
            key, tc_key = jax.random.split(key)
            tc = thrust_curve.sample(tc_key, self.n_envs, self.cfg.thrust_curve, n_drones=2)
            data = thrust_curve.inject(data, tc)
        previous = jnp.zeros((self.n_envs, 2, ACTION_SIZE), jnp.float32)
        zeros = jnp.zeros(self.n_envs, jnp.float32)
        index = self.opponents.sample(opp_key, self.n_envs)
        opp_state = self.opponents.init_state(
            pid_key, index, select_drone(self._race_core.obs(data), OPPONENT)
        )
        metrics = {name: zeros for name in MULTI_METRICS}
        key, hold_key = jax.random.split(key)
        info = {
            "rng": key,
            "hold_steps": self._sample_hold(hold_key, index),
            "learner_ahead": -jnp.ones(self.n_envs, jnp.float32),
            "previous_action": previous[:, LEARNER],
            "opponent_previous_action": previous[:, OPPONENT],
            "opponent_index": index,
            "opponent_state": opp_state,
            "truncation": zeros,
            "steps": zeros,
            "episode_done": zeros,
            "episode_metrics": {"sum_reward": zeros, "length": zeros, **metrics},
        }
        if tc is not None:
            info["thrust_curve"] = tc
        return State(
            pipeline_state=data,
            obs=self._learner_obs(data, previous[:, LEARNER], tc),
            reward=zeros,
            done=zeros,
            metrics=metrics,
            info=info,
        )

    def step(self, state: State, action: Array) -> State:
        """Advance all worlds by one control step and auto-reset the learner's finished episodes."""
        info = state.info
        data = state.pipeline_state
        tc = info.get("thrust_curve")
        if tc is not None:
            data = thrust_curve.inject(data, tc)
        before = self._race_core.obs(data)
        passed_before = before["n_gates_passed"].astype(jnp.int32)
        disabled_before = data.disabled_drones
        racing_before = ~disabled_before & (passed_before < self.n_seq)

        # Both policies act on the same (pre-step) observation, as in the official sim loop.
        opp_action, opp_command, opp_state = self.opponents.act(
            info["opponent_index"],
            select_drone(before, OPPONENT),
            select_drone(before, LEARNER),
            racing_before[:, LEARNER],
            info["opponent_previous_action"],
            self._battery(tc, OPPONENT),
            info["opponent_state"],
        )
        held = data.steps < info["hold_steps"]
        learner_command = jnp.where(
            held[:, None], self._hold_command, to_command(action, self.action_cfg)
        )
        commands = jnp.stack([learner_command, opp_command], axis=1)
        data, contact = self._physics(data, commands, info["hold_steps"])
        # Two disabled drones are both parked at (-1, -1, -1): only contacts in flight count.
        pair_contact = contact & jnp.all(~disabled_before, axis=1)

        raw = self._race_core.obs(data)
        passed = raw["n_gates_passed"].astype(jnp.int32)
        disabled = data.disabled_drones
        truncated = data.steps >= self.cfg.max_episode_steps
        event = rewards.events(
            passed_before[:, LEARNER], passed[:, LEARNER], disabled[:, LEARNER], self.n_seq
        )
        seconds = data.steps.astype(jnp.float32) / self.freq
        reward, components = rewards.compute(
            self.cfg.reward,
            event,
            raw["ang_vel"][:, LEARNER],
            jnp.zeros(self.n_envs, jnp.float32),
            seconds,
        )
        multi = rewards.multi_compute(
            self.cfg.multi_reward,
            event,
            passed[:, LEARNER],
            passed_before[:, OPPONENT],
            passed[:, OPPONENT],
            racing_before[:, OPPONENT],
            pair_contact,
            self.n_seq,
        )
        reward = reward + sum(multi.values())

        done = disabled[:, LEARNER] | truncated | event["finished"]
        timeout = truncated & ~disabled[:, LEARNER] & ~event["finished"]
        opp_finished = (passed[:, OPPONENT] >= self.n_seq) & (
            passed_before[:, OPPONENT] < self.n_seq
        )
        opp_crashed = disabled[:, OPPONENT] & racing_before[:, OPPONENT] & ~opp_finished
        opponent_done = passed[:, OPPONENT] >= self.n_seq
        win = event["finished"] & ~opponent_done
        tie = event["finished"] & opp_finished
        loss = done & opponent_done & ~tie
        f32 = lambda x: x.astype(jnp.float32)  # noqa: E731
        finished = f32(event["finished"])
        # Gate order: on a learner gate, was the (still racing) opponent not there yet?
        learner_gate = (event["gates"] > 0) & racing_before[:, OPPONENT]
        first = passed_before[:, OPPONENT] < passed[:, LEARNER]
        overtake = learner_gate & first & (info["learner_ahead"] == 0)
        opponent_gate = (passed[:, OPPONENT] > passed_before[:, OPPONENT]) & racing_before[:, LEARNER]
        opponent_first = passed_before[:, LEARNER] < passed[:, OPPONENT]
        ahead = jnp.where(learner_gate, f32(first), info["learner_ahead"])
        ahead = jnp.where(opponent_gate & opponent_first & ~learner_gate, 0.0, ahead)
        metrics = {
            "gates": f32(event["gates"]),
            "finished": finished,
            "crashed": f32(event["crashed"]),
            "timeout": f32(timeout),
            "official_done": f32(done),
            "success": finished,
            "lap_time": finished * seconds,
            **{f"r_{name}": value for name, value in components.items()},
            **{f"r_{name}": value for name, value in multi.items()},
            "win": f32(win),
            "loss": f32(loss),
            "tie": f32(tie),
            "collision": f32(pair_contact),
            "opponent_finished": f32(opp_finished),
            "opponent_crashed": f32(opp_crashed),
            "overtake": f32(overtake),
        }
        keep = 1.0 - info["episode_done"]
        episode = {name: value * keep for name, value in info["episode_metrics"].items()}
        episode["sum_reward"] = episode["sum_reward"] + reward
        episode["length"] = episode["length"] + 1.0
        for name, value in metrics.items():
            episode[name] = episode[name] + value

        # Auto-reset the worlds whose learner episode ended.
        key, start_key, opp_key, pid_key = jax.random.split(info["rng"], 4)
        steps_taken = data.steps.astype(jnp.float32)
        data = self._reset_worlds(data, done, start_key)
        if tc is not None:
            key, tc_key = jax.random.split(key)
            fresh = thrust_curve.sample(tc_key, self.n_envs, self.cfg.thrust_curve, n_drones=2)
            tc = thrust_curve.resample(tc, fresh, done)
            data = thrust_curve.inject(data, tc)
        index = jnp.where(done, self.opponents.sample(opp_key, self.n_envs), info["opponent_index"])
        key, hold_key = jax.random.split(key)
        hold_steps = jnp.where(done, self._sample_hold(hold_key, index), info["hold_steps"])
        if opp_state:
            fresh = self.opponents.init_state(
                pid_key, index, select_drone(self._race_core.obs(data), OPPONENT)
            )
            opp_state = self.opponents.reset_state(opp_state, fresh, done)
        previous = jnp.where((done | held)[:, None], 0.0, jnp.clip(action, -1.0, 1.0))
        opp_previous = jnp.where(done[:, None], 0.0, jnp.clip(opp_action, -1.0, 1.0))
        next_info = {
            **info,
            "rng": key,
            "previous_action": previous,
            "opponent_previous_action": opp_previous,
            "opponent_index": index,
            "opponent_state": opp_state,
            "hold_steps": hold_steps,
            "learner_ahead": jnp.where(done, -1.0, ahead),
            "truncation": f32(timeout),
            "steps": steps_taken,
            "episode_done": f32(done),
            "episode_metrics": episode,
        }
        if tc is not None:
            next_info["thrust_curve"] = tc
        return State(
            pipeline_state=data,
            obs=self._learner_obs(data, previous, tc),
            reward=reward,
            done=f32(done),
            metrics=metrics,
            info=next_info,
        )

    # Helpers ------------------------------------------------------------------------------------

    def _sample_hold(self, key: Array, index: Array) -> Array:
        """(n,) learner waiting steps, uniform up to the drawn opponent's ``opponent_hold``."""
        return jnp.floor(jax.random.uniform(key, (self.n_envs,)) * self._hold_max[index])

    def _build_physics(self) -> Any:
        """The official step (no autoreset) that also reports drone-drone contact per world.

        Mirrors ``RaceCoreEnv.build_step_fn``; the crash margin to the arena limits is added to
        the official disabled flags before disabled drones are parked, for both drones.
        """
        rc, core = self._race_core, self._core
        apply_action = core.build_apply_action_fn()
        sim_step = core.sim.build_step_fn()
        mjx_template, mjx_model = core.sim.mjx_data, core.sim.mjx_model
        masks = jnp.asarray(rc._load_contact_masks(core.sim))  # (worlds, drones, contacts)
        pair_mask = masks[:, LEARNER] & masks[:, OPPONENT]
        gate_ids, obstacle_ids = core.mocap_ids
        bounds, grace = self._bounds, self.cfg.floor_grace_s * self.freq
        max_speed = self.cfg.max_speed

        @jax.jit
        def physics(data: Any, commands: Array, hold_steps: Array) -> tuple[Any, Array]:
            data = apply_action(commands, data)
            n_steps = data.sim_data.core.freq // self.freq
            data = data.replace(sim_data=sim_step(data.sim_data, n_steps))
            mocap_pos = mjx_template.mocap_pos.at[..., gate_ids, :].set(data.gates_pos)
            mocap_pos = mocap_pos.at[..., obstacle_ids, :].set(data.obstacles_pos)
            mocap_quat = mjx_template.mocap_quat.at[..., gate_ids, :].set(
                jnp.roll(data.gates_quat, 1, axis=-1)
            )
            mjx = mjx_template.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat)
            _, mjx = sync_sim2mjx(data.sim_data, mjx, mjx_model)
            touching = mjx._impl.contact.dist < 0  # (worlds, contacts)
            per_drone = jnp.any(touching[:, None, :] & masks, axis=-1)
            pair = jnp.any(touching & pair_mask, axis=-1)
            data = rc._update_disabled_drones(data, per_drone)
            if bounds is not None:
                # A held learner sits on the floor: its floor grace starts when it may fly.
                drone_grace = grace + jnp.stack([hold_steps, jnp.zeros_like(hold_steps)], axis=1)
                margin = near_bounds(bounds, data.sim_data.states.pos, data.steps, drone_grace)
                data = data.replace(disabled_drones=data.disabled_drones | margin)
            if max_speed > 0:
                speed = jnp.linalg.norm(data.sim_data.states.vel[:, LEARNER], axis=-1)
                too_fast = data.disabled_drones.at[:, LEARNER].set(speed > max_speed)
                data = data.replace(disabled_drones=data.disabled_drones | too_fast)
            data = rc._warp_disabled_drones(data)
            data = rc._update_visited_objects(data)
            data = rc._update_target_gates(data)
            data = rc._mark_drones_for_reset(data)
            return data.replace(steps=data.steps + 1), pair

        return physics

    def _reset_worlds(self, data: Any, mask: Array, key: Array) -> Any:
        """Official reset of the worlds in ``mask``; separate and optionally swap the starts."""
        rc, reset = self._race_core, self._core._reset
        min_sq = self.cfg.min_start_distance**2

        def too_close(d: Any) -> Array:
            xy = d.sim_data.states.pos[..., :2]
            return mask & (jnp.sum((xy[:, LEARNER] - xy[:, OPPONENT]) ** 2, axis=-1) < min_sq)

        data, _ = reset(data, None, mask)
        if self.cfg.min_start_distance > 0:
            data, _ = jax.lax.while_loop(
                lambda c: jnp.any(too_close(c[0])) & (c[1] < MAX_START_RESETS),
                lambda c: (reset(c[0], None, too_close(c[0]))[0], c[1] + 1),
                (data, 0),
            )
        if self.cfg.swap_starts:
            swap = mask & jax.random.bernoulli(key, 0.5, (self.n_envs,))
            states = data.sim_data.states
            flipped = {
                name: jnp.where(
                    swap[:, None, None], getattr(states, name)[:, ::-1], getattr(states, name)
                )
                for name in ("pos", "quat", "vel", "ang_vel")
            }
            sim_data = data.sim_data.replace(
                states=states.replace(**flipped), core=data.sim_data.core.replace(mjx_synced=False)
            )
            # Recompute takeoff spots, visited objects and last positions for the new starts.
            data = rc._reset_env_data(data.replace(sim_data=sim_data), mask)
        return data

    def _learner_obs(self, data: Any, previous: Array, tc: dict[str, Array] | None) -> Array:
        raw = self._race_core.obs(data)
        passed = raw["n_gates_passed"]
        present = ~data.disabled_drones[:, OPPONENT] & (passed[:, OPPONENT] < self.n_seq)
        return encode(
            select_drone(raw, LEARNER),
            previous,
            self.cfg.obs,
            self._battery(tc, LEARNER) if self.cfg.obs.battery else None,
            select_drone(raw, OPPONENT),
            present,
        )

    @staticmethod
    def _battery(tc: dict[str, Array] | None, drone: int) -> Array | None:
        """(n, 1) battery feature of one drone, or None without the thrust curve."""
        if tc is None:
            return None
        return thrust_curve.battery_feature({"v_measured": tc["v_measured"][:, drone]})
