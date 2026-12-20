"""Two learning drones in one world, batched over worlds; pure Crazyflow simulation.

Each drone has its own episode: it ends with its crash, finish or the race deadline and then waits,
warped out of the course, until the other one ended as well. Only then the world resets. Steps of
waiting drones are marked inactive and never enter the PPO loss.

Both drones fly under the rules of their own aggressiveness ``a`` (tilt limit checked at 500 Hz,
motor cost), start in randomly swapped places and feel each other's downwash.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
from crazyflow.sim.sim import sync_sim2mjx
from flax import struct

from lsy_drone_racing.envs import race_core
from lsy_drone_racing.envs.multi_drone_race import VecMultiDroneRaceEnv
from lsy_drone_racing.utils import load_config

from . import aggressiveness, rewards, rules
from .actions import ActionConfig, to_command
from .downwash import ACTIVE_KEY, integrate_with_downwash
from .observations import ObsConfig, encode

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config/multi_level2_RL.toml"
MIN_START_DISTANCE_M = 0.22  # Horizontal center separation; the drone's box diagonal is 0.20 m.
START_HALF_WIDTH_M = 0.13  # Shared start square, as in the sibling packages.
FREQ = 50


@dataclass(frozen=True)
class EnvConfig:
    """The race besides the track file; saved with every checkpoint."""

    max_episode_steps: int = 1250
    hidden_size: int = 256
    action: ActionConfig = field(default_factory=lambda: ActionConfig(80, 80, 70))
    obs: ObsConfig = field(default_factory=lambda: ObsConfig(knob_frequencies=3))
    reward: rewards.RewardConfig = field(default_factory=rewards.RewardConfig)
    aggressiveness: aggressiveness.AggressivenessConfig = field(
        default_factory=aggressiveness.AggressivenessConfig
    )
    downwash: bool = True


def config_from_record(record: dict) -> EnvConfig:
    """Rebuild the problem of a checkpoint written by this package."""
    if "ippo" not in record:
        raise ValueError("Expected an IPPO checkpoint")
    knob = dict(record["aggressiveness"], proximity_scale=record["ippo"]["proximity_scale"])
    return EnvConfig(
        max_episode_steps=record["max_episode_steps"],
        hidden_size=record["hidden_size"],
        action=ActionConfig(**record["action"]),
        obs=ObsConfig(**record["obs"]),
        reward=rewards.RewardConfig(**record["ippo"]["reward"]),
        aggressiveness=aggressiveness.AggressivenessConfig(
            **{k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in knob.items()}
        ),
        downwash=record["multi_downwash"],
    )


@struct.dataclass
class EnvState:
    """Simulator data and the per-drone race state; leading axes (n, 2) except ``data``, ``key``."""

    data: Any
    obs: jax.Array
    previous_action: jax.Array
    a: jax.Array
    finish_times: jax.Array
    key: jax.Array
    delay: jax.Array  # (n,) seconds that agent 0 is held at its start place.


@struct.dataclass
class StepResult:
    """What one step tells the learner; all arrays (n, 2) except ``reset`` (n,)."""

    reward: jax.Array
    active: jax.Array  # The drone was flying before the step: its transition is valid.
    ended: jax.Array  # The drone's episode ended on this step.
    reset: jax.Array  # The world was reset after this step.
    metrics: dict


class IPPORaceEnv:
    """Vectorized two-drone race; ``reset`` and ``step`` are pure and jittable."""

    def __init__(
        self,
        n_envs: int,
        cfg: EnvConfig | None = None,
        config_path: str | Path | None = None,
        device: str = "gpu",
        seed: int = 0,
        levels: Any = None,
    ) -> None:
        """Build the simulator; ``levels`` (n_envs, 2) fixes both knobs for evaluation."""
        cfg = cfg or EnvConfig()
        self.cfg, self.n_envs = cfg, int(n_envs)
        self.levels = None if levels is None else jnp.asarray(levels, jnp.float32)
        config = load_config(Path(config_path or DEFAULT_CONFIG).expanduser().resolve())
        agents = config.env.kwargs
        if len(config.env.track.drones) != 2 or any(
            a["freq"] != FREQ or a["control_mode"] != "attitude" for a in agents
        ):
            raise ValueError("IPPO needs a two-drone track with 50 Hz attitude control")
        config.sim.render = False
        randomizations = dict(config.env.randomizations)
        position = randomizations["drone_pos"]["kwargs"]
        randomizations["drone_pos"] = dict(
            fn="uniform",
            kwargs=dict(
                minval=[-START_HALF_WIDTH_M] * 2 + [position["minval"][2]],
                maxval=[START_HALF_WIDTH_M] * 2 + [position["maxval"][2]],
            ),
        )
        core = VecMultiDroneRaceEnv(
            num_envs=self.n_envs,
            freq=FREQ,
            sim_config=config.sim,
            track=config.env.track,
            sensor_range=agents[0]["sensor_range"],
            control_mode="attitude",
            disturbances=config.env.disturbances,
            randomizations=randomizations,
            seed=seed,
            max_episode_steps=cfg.max_episode_steps,
            device=device,
        )
        core.settings = core.settings.replace(autoreset=False)
        if cfg.downwash:
            pipeline = core.sim.step_pipeline
            pipeline["integration"] = integrate_with_downwash(pipeline["integration"])
        knob = cfg.aggressiveness
        # Tilt and motor rules follow the knob; leaving the ground within a second is compulsory,
        # otherwise a policy that stays on it avoids every collision.
        self._rules = SimpleNamespace(
            min_height_m=0.10,
            takeoff_grace_s=1.0,
            max_tilt_deg=max(knob.tilt_deg),
            motor_free_fraction=knob.motor_free_fraction,
        )
        core.sim.data = core.data.sim_data
        rules.install(core.sim, self._rules)
        core.data = core.data.replace(sim_data=core.sim.data)
        core._reset = core.build_reset_fn()
        self._core, self._template = core, core.data
        low, high = core.single_action_space.low[0], core.single_action_space.high[0]
        self.action_cfg = cfg.action.with_thrust_bounds(float(low[3]), float(high[3]))
        self.n_seq = int(core.data.gate_sequence.shape[0])
        self._physics = self._build_physics()

    def _build_physics(self) -> Any:
        """Official core step, also returning drone-drone contact and the physical positions."""
        core = self._core
        apply, sim_step = core.build_apply_action_fn(), core.sim.build_step_fn()
        template, model = core.sim.mjx_data, core.sim.mjx_model
        masks = race_core._load_contact_masks(core.sim)
        pair_mask = jnp.asarray(masks[:, 0] & masks[:, 1])
        gate_ids, obstacle_ids = core.mocap_ids

        def step(data: Any, action: Any) -> tuple:
            data = apply(action, data)
            sd = data.sim_data
            if self.cfg.downwash:
                sd = sd.replace(plugins={**sd.plugins, ACTIVE_KEY: ~data.disabled_drones})
            sd = sim_step(sd, sd.core.freq // FREQ)
            if self.cfg.downwash:
                sd = sd.replace(plugins={k: v for k, v in sd.plugins.items() if k != ACTIVE_KEY})
            data = data.replace(sim_data=sd)
            positions = sd.states.pos
            mocap_pos = template.mocap_pos.at[..., gate_ids, :].set(data.gates_pos)
            mocap_pos = mocap_pos.at[..., obstacle_ids, :].set(data.obstacles_pos)
            mocap_quat = template.mocap_quat.at[..., gate_ids, :].set(
                jnp.roll(data.gates_quat, 1, axis=-1)
            )
            _, mjx = sync_sim2mjx(
                sd, template.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat), model
            )
            contacts = mjx._impl.contact.dist < 0
            per_drone = jnp.any(contacts[:, None, :] & jnp.asarray(masks), axis=-1)
            pair = jnp.any(contacts & pair_mask, axis=-1)
            data = race_core._update_disabled_drones(data, per_drone)
            data = race_core._warp_disabled_drones(data)
            data = race_core._update_visited_objects(data)
            data = race_core._update_target_gates(data)
            return data.replace(steps=data.steps + 1), pair, positions

        return step

    def _reset_worlds(self, data: Any, mask: Any, key: Any) -> Any:
        """Reset the worlds in ``mask`` with separated, randomly swapped start places."""
        data, _ = self._core._reset(data, None, mask)
        states = data.sim_data.states

        def too_close(pos: Any) -> Any:
            return mask & (
                jnp.linalg.norm(pos[:, 0, :2] - pos[:, 1, :2], axis=-1) < MIN_START_DISTANCE_M
            )

        def resample(carry: tuple) -> tuple:
            pos, rng = carry
            rng, sample_key = jax.random.split(rng)
            offset = self._core.settings.randomizations["drone_pos"](sample_key, shape=pos.shape)
            proposed = self._core.sim.default_data.states.pos + offset
            return jnp.where(too_close(pos)[:, None, None], proposed, pos), rng

        pos, key = jax.lax.while_loop(
            lambda carry: jnp.any(too_close(carry[0])), resample, (states.pos, key)
        )
        swap = (mask & jax.random.bernoulli(key, 0.5, (self.n_envs,)))[:, None, None]
        states = states.replace(pos=pos)
        states = states.replace(
            **{
                name: jnp.where(swap, getattr(states, name)[:, ::-1], getattr(states, name))
                for name in ("pos", "vel", "quat", "ang_vel")
            }
        )
        data = data.replace(
            sim_data=data.sim_data.replace(
                states=states, core=data.sim_data.core.replace(mjx_synced=False)
            ),
            takeoff_pos=jnp.where(swap, data.takeoff_pos[:, ::-1], data.takeoff_pos),
        )
        return race_core._reset_env_data(data, mask)

    def _arm(self, data: Any, mask: Any, a: Any) -> Any:
        """Re-arm the rules of the drones in ``mask``; every drone gets the tilt limit of its a."""
        cos_tilt = aggressiveness.knobs(self.cfg.aggressiveness, a)["cos_tilt"]
        return data.replace(sim_data=rules.reset(data.sim_data, mask, self._rules, cos_tilt))

    def _draw(self, key: Any) -> Any:
        if self.levels is not None:
            return self.levels
        return aggressiveness.sample(self.cfg.aggressiveness, key, (self.n_envs, 2))

    def _observe(self, data: Any, previous: Any, a: Any) -> Any:
        """(n, 2, d) features of both drones, each seeing the other one while it flies."""
        raw = race_core.obs(data)
        flying = ~data.disabled_drones & (data.n_gates_passed < self.n_seq)
        drones = [{k: v[:, i] for k, v in raw.items()} for i in (0, 1)]
        return jnp.stack(
            [
                encode(
                    drones[i],
                    previous[:, i],
                    self.cfg.obs,
                    drones[1 - i],
                    flying[:, 1 - i],
                    a[:, i],
                )
                for i in (0, 1)
            ],
            axis=1,
        )

    def reset(self, key: Any) -> EnvState:
        """Start a race in every world."""
        key, sim_key, start_key, knob_key = jax.random.split(key, 4)
        data = self._template
        core = data.sim_data.core.replace(rng_key=jax.random.wrap_key_data(sim_key))
        data = data.replace(sim_data=data.sim_data.replace(core=core))
        everyone = jnp.ones(self.n_envs, bool)
        a = self._draw(knob_key)
        data = self._arm(self._reset_worlds(data, everyone, start_key), everyone[:, None], a)
        previous = jnp.zeros((self.n_envs, 2, 4))
        key, delay_key = jax.random.split(key)
        return EnvState(
            data=data,
            obs=self._observe(data, previous, a),
            previous_action=previous,
            a=a,
            finish_times=jnp.full((self.n_envs, 2), jnp.inf),
            key=key,
            delay=self._draw_delay(delay_key),
        )

    def step(self, state: EnvState, action: Any) -> tuple[EnvState, StepResult]:
        """Apply the (n, 2, 4) actions of both policies and reset worlds whose race is over."""
        key, reset_key, knob_key, redraw_key, delay_key = jax.random.split(state.key, 5)
        prev, a = state.data, state.a
        before = prev.n_gates_passed
        active = ~prev.disabled_drones & (before < self.n_seq)
        data, pair, positions = self._physics(prev, to_command(action, self.action_cfg))
        data = self._hold(prev, data, a, state.delay)
        # A rule failure ends the episode and voids a gate crossed on the same step.
        rule = data.sim_data.plugins[rules.PLUGIN]
        failed = rules.failed(data.sim_data) & active
        passed = jnp.where(failed, before, data.n_gates_passed)
        data = data.replace(n_gates_passed=passed, disabled_drones=data.disabled_drones | failed)
        finished = active & (passed >= self.n_seq)
        crashed = active & data.disabled_drones & ~finished
        over = data.steps >= self.cfg.max_episode_steps
        timeout = active & over[:, None] & ~finished & ~crashed
        finish_times = jnp.where(finished, data.steps[:, None] / FREQ, state.finish_times)
        ended = finished | crashed | timeout
        done = ~jnp.any(active & ~ended, axis=1)

        rows, columns = jnp.arange(self.n_envs)[:, None], data.gate_sequence

        def distance(pos: Any, count: Any) -> Any:
            target = data.gates_pos[rows, columns[jnp.minimum(count, self.n_seq - 1)]]
            return jnp.linalg.norm(pos - target, axis=-1)

        knob = aggressiveness.knobs(self.cfg.aggressiveness, a)
        speed = jnp.linalg.norm(data.sim_data.states.vel, axis=-1)
        separation = jnp.linalg.norm(positions[:, 0] - positions[:, 1], axis=-1)[:, None]
        reward, parts = self._reward(
            prev,
            a,
            active=active,
            before=before,
            passed=passed,
            crashed=crashed,
            collided=pair[:, None],
            timeout=timeout,
            finish_times=finish_times,
            n_seq=self.n_seq,
            ang_vel=jnp.linalg.norm(data.sim_data.states.ang_vel, axis=-1),
            speed=speed,
            previous_distance=distance(prev.sim_data.states.pos, before),
            distance=distance(positions, before),
            next_distance=distance(positions, passed),
            separation=separation,
            motor_cost=rule.motor_cost_sum / jnp.maximum(rule.motor_samples, 1),
            knob=knob,
        )
        both = jnp.all(active, axis=1, keepdims=True)
        metrics = dict(
            ended=ended,
            success=finished,
            crashed=crashed,
            tilt_failure=active & rule.tilt_failed,
            collision=active & crashed & pair[:, None],
            timeout=timeout,
            # A win needs completion; finish_times of a drone still flying are infinite.
            win=finished & (finish_times < finish_times[:, ::-1]),
            gates=jnp.where(active & ~crashed, passed - before, 0),
            lead_gates=jnp.where(
                active & ~crashed & (passed > passed[:, ::-1]), passed - before, 0
            ),
            lap_time=jnp.where(finished, finish_times, 0.0),
            speed=active * speed,
            close=active & both & (separation < 0.5),
            low=active & (positions[..., 2] < 0.05) & (before > 0),
            steps=active,
            **{f"r_{k}": v for k, v in parts.items()},
        )
        metrics = {k: v.astype(jnp.float32) for k, v in metrics.items()}

        reset = self._reset_worlds(data, done, reset_key)
        previous = jnp.where(done[:, None, None], 0.0, jnp.clip(action, -1.0, 1.0))
        redraw = jax.random.uniform(redraw_key, (self.n_envs, 2))
        redraw = done[:, None] | (redraw < self.cfg.aggressiveness.redraw_prob)
        a = jnp.where(redraw, self._draw(knob_key), a)
        reset = self._arm(reset, done[:, None], a)
        state = EnvState(
            data=reset,
            obs=self._observe(reset, previous, a),
            previous_action=previous,
            a=a,
            finish_times=jnp.where(done[:, None], jnp.inf, finish_times),
            key=key,
            delay=jnp.where(done, self._draw_delay(delay_key), state.delay),
        )
        return state, StepResult(reward, active, ended, done, metrics)

    def _draw_delay(self, key: Any) -> Any:
        """Both drones of an ordinary race start together."""
        return jnp.zeros(self.n_envs)

    def _hold(self, prev: Any, data: Any, a: Any, delay: Any) -> Any:
        return data

    def _reward(self, prev: Any, a: Any, **event: Any) -> tuple:
        """Reward and components of both drones; ``prev`` is the simulator data before the step."""
        return rewards.compute(self.cfg.reward, **event)

    def env_record(self) -> dict:
        """Problem description of a checkpoint; also a valid learner record of rl_race_multi.

        ``ippo`` holds what only this package knows; the other keys follow the sibling's schema,
        whose solo reward is not used here and stays at its defaults.
        """
        record = asdict(replace(self.cfg, action=self.action_cfg))
        knob = record["aggressiveness"]
        return dict(
            max_episode_steps=record["max_episode_steps"],
            hidden_size=record["hidden_size"],
            action=record["action"],
            obs=record["obs"],
            reward={},
            multi_downwash=record["downwash"],
            aggressiveness={k: v for k, v in knob.items() if k != "proximity_scale"},
            ippo=dict(reward=record["reward"], proximity_scale=knob["proximity_scale"]),
        )

    def close(self) -> None:
        """Release the simulator."""
        self._core.close()
