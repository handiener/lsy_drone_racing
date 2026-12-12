"""Two physical drones, one learner, frozen opponents; no official environment changes.

New reward profiles end training at the learner's own terminal event or deadline;
opponent failure never interrupts a live learner. Official evaluation waits for
both agents. Archived profiles retain their first-event training rules.
"""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import State
from crazyflow.sim.sim import sync_sim2mjx

from lsy_drone_racing.envs import race_core
from lsy_drone_racing.envs.multi_drone_race import VecMultiDroneRaceEnv

from ..network import reset_carry, zeros
from . import rewards
from .actions import to_command
from .downwash import ACTIVE_KEY, integrate_with_downwash
from .env import METRICS, EnvConfig, RaceEnv, load_track
from .observations import encode
from .sim_to_real_wrapper import SimToReal, SimToRealConfig
from .sim_to_real_wrapper.config import environment_options

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config/multi_level2_RL.toml"
MIN_START_DISTANCE_M = 0.22  # Horizontal center separation; cf21B box diagonal is about 0.20 m.
MULTI_METRICS = (
    "win",
    "loss",
    "draw",
    "opponent_finished",
    "opponent_crashed",
    "collision",
    "ego_out_of_bounds",
    "opponent_out_of_bounds",
    "opponent_solo",
    "outcome_done",
    "unresolved",
    "r_timeout",
    "opponent_low_height_failure",
    "opponent_tilt_failure",
    "opponent_takeoff_failure",
)


def outcome(finished: Any, crashed: Any, timeout: Any) -> tuple:
    """Completion determines wins; both crash, an interrupted race, or timeout is a draw."""
    done = jnp.any(finished | crashed, axis=1) | timeout
    win = finished[:, 0] & ~finished[:, 1] & ~crashed[:, 0]
    loss = finished[:, 1] & ~finished[:, 0] & ~crashed[:, 1]
    draw = done & ~win & ~loss
    return done, win, loss, draw


def completion_outcome(finish_times: Any, crashed: Any, timeout: Any, full_race: bool) -> tuple:
    """Complete to win; a learner crash before the opponent ends has an unresolved outcome."""
    ended = jnp.isfinite(finish_times) | crashed
    done = (jnp.all(ended, axis=1) if full_race else ended[:, 0]) | timeout
    win = done & jnp.isfinite(finish_times[:, 0]) & (finish_times[:, 0] < finish_times[:, 1])
    loss = done & jnp.isfinite(finish_times[:, 1]) & (finish_times[:, 1] < finish_times[:, 0])
    unresolved = done & crashed[:, 0] & ~ended[:, 1] & ~timeout
    draw = done & ~win & ~loss & ~unresolved
    return done, win, loss, draw, unresolved


class MultiRaceEnv(RaceEnv):
    """Shared two-drone physics with frozen opponents and per-drone sim-to-real profiles."""

    def __init__(
        self,
        n_envs: int,
        cfg: EnvConfig,
        league: Any,
        network: Any,
        config_path: str | Path | None = None,
        device: str = "gpu",
        seed: int = 1,
        swap_starts: bool = True,
        snapshot_interval: int = 100,
        transitions: int = 1,
        full_race: bool = False,
        fixed_opponent: int | None = None,
        deterministic_opponent: bool = True,
    ):
        """Construct both drones with the same profile distribution and independent samples."""
        if cfg.aggressiveness is not None:
            raise ValueError("The aggressiveness knob is solo-only for now")
        if cfg.sim_to_real is None:
            cfg = replace(cfg, sim_to_real=SimToRealConfig("residual"))
        # train() defaults to the residual plant for Multi; preserve explicit
        # profiles here so nominal evaluation can still request clean physics.
        self.cfg, self.n_envs, self.league, self.network = cfg, int(n_envs), league, network
        self.seed = seed
        self.config_path = Path(config_path or DEFAULT_CONFIG).resolve()
        config = load_track(self.config_path, 2)
        if cfg.multi_downwash and config.sim.dynamics != "first_principles":
            raise ValueError("Multi downwash requires first_principles dynamics")
        self.freq = int(config.env.kwargs[0]["freq"])
        self.full_race, self.fixed_opponent = full_race, fixed_opponent
        self.deterministic_opponent = deterministic_opponent
        self.swap_starts = swap_starts
        self.snapshot_interval, self.transitions = snapshot_interval, transitions
        self.last_snapshot = 0
        self._core = VecMultiDroneRaceEnv(
            num_envs=n_envs,
            freq=self.freq,
            sim_config=config.sim,
            track=config.env.track,
            sensor_range=config.env.kwargs[0]["sensor_range"],
            control_mode=config.env.kwargs[0]["control_mode"],
            **environment_options(cfg.sim_to_real, config.env),
            seed=seed,
            max_episode_steps=cfg.max_episode_steps,
            device=device,
            gate_margin=cfg.sim_to_real.gate_margin if cfg.sim_to_real.preset != "none" else 0.0,
        )
        self._core.settings = self._core.settings.replace(autoreset=False)
        self._s2r = (
            SimToReal(self._core, cfg.sim_to_real) if cfg.sim_to_real.preset != "none" else None
        )
        if cfg.multi_downwash:
            pipeline = self._core.sim.step_pipeline
            pipeline["integration"] = integrate_with_downwash(pipeline["integration"])
        self._template = self._core.data
        low, high = self._core.single_action_space.low[0], self._core.single_action_space.high[0]
        self.action_cfg = cfg.action.with_thrust_bounds(float(low[3]), float(high[3]))
        if asdict(self.action_cfg) != league.action:
            raise ValueError("Frozen opponents must use the same action scaling as learner")
        self.n_seq = int(self._template.gate_sequence.shape[0])
        self._physics = self._build_physics()

    def _build_physics(self) -> Any:
        """Reuse the official core helpers, observing contacts before disabled drones warp.

        This mirrors RaceCore's orchestration, not Crazyflow integration or gate logic.
        The extra pair mask identifies inter-agent contact rather than guessing from distance.
        """
        core = self._core
        apply = core.build_apply_action_fn()
        sim_step = core.sim.build_step_fn()
        template = core.sim.mjx_data
        model = core.sim.mjx_model
        masks = race_core._load_contact_masks(core.sim)
        pair_mask = jnp.asarray(masks[:, 0] & masks[:, 1])
        gate_ids, obstacle_ids = core.mocap_ids

        def step(data: Any, action: Any) -> tuple:
            data = apply(action, data)
            sd = data.sim_data
            if self.cfg.multi_downwash:
                # Finished drones stop producing wake before the core warps them away.
                active = ~data.disabled_drones & (data.n_gates_passed < self.n_seq)
                sd = sd.replace(plugins={**sd.plugins, ACTIVE_KEY: active})
            sd = sim_step(sd, sd.core.freq // self.freq)
            if self.cfg.multi_downwash:
                plugins = dict(sd.plugins)
                del plugins[ACTIVE_KEY]
                sd = sd.replace(plugins=plugins)
            data = data.replace(sim_data=sd)
            physical_pos = data.sim_data.states.pos
            mocap_pos = template.mocap_pos.at[..., gate_ids, :].set(data.gates_pos)
            mocap_pos = mocap_pos.at[..., obstacle_ids, :].set(data.obstacles_pos)
            mocap_quat = template.mocap_quat.at[..., gate_ids, :].set(
                jnp.roll(data.gates_quat, 1, axis=-1)
            )
            _, mjx = sync_sim2mjx(
                data.sim_data, template.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat), model
            )
            contacts = mjx._impl.contact.dist < 0
            per_drone = jnp.any(contacts[:, None, :] & jnp.asarray(masks), axis=-1)
            pair = jnp.any(contacts & pair_mask, axis=-1)
            data = race_core._update_disabled_drones(data, per_drone)
            data = race_core._warp_disabled_drones(data)
            data = race_core._update_visited_objects(data)
            data = race_core._update_target_gates(data)
            data = race_core._mark_drones_for_reset(data)
            return data.replace(steps=data.steps + 1), pair, physical_pos

        return jax.jit(step)

    def _reset_worlds(self, data: Any, mask: Any, key: Any) -> Any:
        data, _ = self._core._reset(data, None, mask)
        states = data.sim_data.states

        def too_close(pos: Any) -> Any:
            distance_sq = jnp.sum((pos[:, 0, :2] - pos[:, 1, :2]) ** 2, axis=-1)
            return mask & (distance_sq < MIN_START_DISTANCE_M**2)

        def resample(carry: tuple) -> tuple:
            pos, rng = carry
            rng, sample_key = jax.random.split(rng)
            proposed = self._core.sim.default_data.states.pos + self._core.settings.randomizations[
                "drone_pos"
            ](sample_key, shape=pos.shape)
            return jnp.where(too_close(pos)[:, None, None], proposed, pos), rng

        pos, key = jax.lax.while_loop(
            lambda carry: jnp.any(too_close(carry[0])), resample, (states.pos, key)
        )
        data = data.replace(
            sim_data=data.sim_data.replace(
                states=states.replace(pos=pos), core=data.sim_data.core.replace(mjx_synced=False)
            )
        )
        if self.swap_starts:
            swap = mask & jax.random.bernoulli(key, 0.5, (self.n_envs,))
            states = data.sim_data.states
            changed = {}
            for name in ("pos", "vel", "quat", "ang_vel"):
                value = getattr(states, name)
                changed[name] = jnp.where(swap[:, None, None], value[:, ::-1], value)
            states = states.replace(**changed)
            takeoff = jnp.where(swap[:, None, None], data.takeoff_pos[:, ::-1], data.takeoff_pos)
            data = data.replace(
                sim_data=data.sim_data.replace(
                    states=states, core=data.sim_data.core.replace(mjx_synced=False)
                ),
                takeoff_pos=takeoff,
            )
        return race_core._reset_env_data(data, mask)

    def _features(self, data: Any, previous: Any, solo_opponent: Any, perturb: Any = None) -> tuple:
        raw = race_core.obs(data)
        if perturb is not None:
            raw = self._s2r.observe(raw, perturb)
        a = {k: v[:, 0] for k, v in raw.items()}
        b = {k: v[:, 1] for k, v in raw.items()}
        alive = ~data.disabled_drones
        if self.cfg.multi_reward is not None:
            alive &= data.n_gates_passed < self.n_seq
        ego = encode(a, previous[:, 0], self.cfg.obs, b, alive[:, 1])
        opponent = encode(b, previous[:, 1], self.cfg.obs, a, alive[:, 0] & ~solo_opponent)
        return ego, opponent

    def _sample(self, key: Any, pool: Any) -> Any:
        if self.fixed_opponent is not None:
            return jnp.full((self.n_envs,), self.fixed_opponent, jnp.int32)
        p = self.league.probabilities(pool)
        return jax.random.choice(key, self.league.capacity, (self.n_envs,), p=p)

    def reset(self, rng: Any, fixed_opponent: Any = None) -> State:
        """Reset all worlds, opponent memory and each drone's observation history."""
        key, sim_key, swap_key, opp_key = jax.random.split(rng[0], 4)
        data = self._template
        data = data.replace(
            sim_data=data.sim_data.replace(
                core=data.sim_data.core.replace(rng_key=jax.random.wrap_key_data(sim_key))
            )
        )
        data = self._reset_worlds(data, jnp.ones(self.n_envs, bool), swap_key)
        perturb = None
        if self._s2r is not None:
            key, perturb_key = jax.random.split(key)
            perturb = self._s2r.update(
                None, race_core.obs(data), jnp.ones(self.n_envs, bool), perturb_key
            )
            data = self._s2r.apply(data, perturb)
        pool = self.league.packed()
        index = (
            self._sample(opp_key, pool)
            if fixed_opponent is None
            else jnp.full((self.n_envs,), fixed_opponent, jnp.int32)
        )
        prev = jnp.zeros((self.n_envs, 2, 4))
        obs, opp = self._features(data, prev, pool["solo"][index], perturb)
        z = jnp.zeros(self.n_envs)
        metrics = {k: z for k in (*METRICS, *MULTI_METRICS)}
        info = dict(
            rng=key,
            previous_action=prev,
            official=jnp.ones(self.n_envs),
            truncation=z,
            steps=z,
            episode_done=z,
            terminal_obs=obs,
            learner_reset=z,
            finish_times=jnp.full((self.n_envs, 2), jnp.inf),
            recurrent=(
                zeros((self.n_envs,), self.cfg.hidden_size),
                zeros((self.n_envs,), self.cfg.hidden_size),
            ),
            opponent_carry=zeros((self.n_envs,), self.league.hidden_size),
            opponent_obs=opp,
            opponent_index=index,
            league=pool,
            episode_metrics=dict(sum_reward=z, length=z, **metrics),
        )
        if perturb is not None:
            info["sim_to_real"] = perturb
        if fixed_opponent is not None:
            info["evaluation_opponent"] = fixed_opponent
        return State(pipeline_state=data, obs=obs, reward=z, done=z, metrics=metrics, info=info)

    def step(self, state: State, action: Any) -> State:
        """Apply both policies in one physical world and reset finished worlds only."""
        info = state.info
        pool, index = info["league"], info["opponent_index"]
        key, opp_key, swap_key, sample_key = jax.random.split(info["rng"], 4)
        opponent_carry, opponent_action, opponent_command = self.league.predict(
            pool,
            index,
            info["opponent_obs"],
            info["opponent_carry"],
            opp_key,
            self.deterministic_opponent,
        )
        opponent_carry, opponent_action, opponent_command = jax.tree.map(
            jax.lax.stop_gradient, (opponent_carry, opponent_action, opponent_command)
        )
        joint = jnp.stack([action, opponent_action], axis=1)
        prev = state.pipeline_state
        commands = jnp.stack([to_command(action, self.action_cfg), opponent_command], axis=1)
        perturb = info.get("sim_to_real")
        if self._s2r is not None:
            commands, perturb = self._s2r.command(commands, perturb)
        data, pair, positions = self._physics(prev, commands)
        if self._s2r is not None:
            data = data.replace(
                disabled_drones=data.disabled_drones | self._s2r.guard(data, perturb)
            )
        passed = data.n_gates_passed
        before = prev.n_gates_passed
        motor_penalty = jnp.zeros(self.n_envs)
        rule_metrics = {
            name: jnp.zeros(self.n_envs)
            for name in (
                "low_height_failure",
                "tilt_failure",
                "takeoff_failure",
                "motor_peak_fraction_sum",
                "opponent_low_height_failure",
                "opponent_tilt_failure",
                "opponent_takeoff_failure",
            )
        }
        active = ~prev.disabled_drones[:, 0] & (before[:, 0] < self.n_seq)
        if self.cfg.sim_to_real.preset == "residual":
            failed = self._s2r.rule_failure(data) & ~prev.disabled_drones
            passed = jnp.where(failed, before, passed)
            data = data.replace(n_gates_passed=passed)
            motor_penalty = jnp.where(active, self._s2r.motor_penalty(data)[:, 0], 0.0)
            for name, value in self._s2r.rule_metrics(data).items():
                rule_metrics[name] = jnp.where(active, value[:, 0], 0.0)
                if name != "motor_peak_fraction_sum":
                    rule_metrics[f"opponent_{name}"] = jnp.where(
                        ~prev.disabled_drones[:, 1], value[:, 1], 0.0
                    )
        finished = (passed >= self.n_seq) & (before < self.n_seq)
        crashed = data.disabled_drones & ~(passed >= self.n_seq)
        timeout = data.steps >= self.cfg.max_episode_steps
        finish_times = jnp.where(finished, data.steps[:, None] / self.freq, info["finish_times"])
        if self.cfg.multi_reward is not None:
            done, win, loss, draw, unresolved = completion_outcome(
                finish_times, crashed, timeout, self.full_race
            )
        else:
            done, win, loss, draw = outcome(finished, crashed, timeout)
            if self.full_race:
                ended = data.disabled_drones | (passed >= self.n_seq)
                done = jnp.all(ended, axis=1) | timeout
                win = (
                    done
                    & jnp.isfinite(finish_times[:, 0])
                    & (finish_times[:, 0] < finish_times[:, 1])
                )
                loss = (
                    done
                    & jnp.isfinite(finish_times[:, 1])
                    & (finish_times[:, 1] < finish_times[:, 0])
                )
                draw = done & ~win & ~loss
            unresolved = jnp.zeros_like(done)
        crash_event = crashed & ~prev.disabled_drones
        # Archived profiles bootstrap a time-limit cut; new profiles have a hard deadline.
        trunc = timeout & ~jnp.any(finished | crashed, axis=1)
        timed_out = timeout & ~finished[:, 0] & ~crashed[:, 0] & (before[:, 0] < self.n_seq)
        event = rewards.events(before[:, 0], passed[:, 0], crash_event[:, 0], self.n_seq)
        seconds = data.steps.astype(jnp.float32) / self.freq
        delta = (passed - before).astype(jnp.float32)
        if self.cfg.multi_reward is not None:
            progress, first, rank = rewards.race_geometry(
                data.gates_pos,
                data.gate_sequence,
                before,
                passed,
                prev.sim_data.states.pos,
                positions,
                delta,
            )
            opponent_active = ~data.disabled_drones[:, 1] & (passed[:, 1] < self.n_seq)
            win_on_finish = finish_times[:, 0] < finish_times[:, 1]
            reward, parts = rewards.multi_compute(
                self.cfg.multi_reward,
                event,
                data.sim_data.states.ang_vel[:, 0],
                progress,
                first,
                rank,
                jnp.linalg.norm(positions[:, 1] - positions[:, 0], axis=-1),
                jnp.linalg.norm(data.sim_data.states.vel[:, 0], axis=-1),
                pair,
                win_on_finish,
                timed_out,
                active,
                opponent_active,
            )
            # The 25 s race deadline is a terminal failure, not an artificial rollout cut.
            trunc = jnp.zeros_like(done)
        else:
            _, parts = rewards.compute(
                self.cfg.reward,
                event,
                data.sim_data.states.ang_vel[:, 0],
                jnp.zeros(self.n_envs),
                seconds,
            )
            reward, parts = rewards.competitive(
                self.cfg.reward,
                parts,
                delta[:, 0],
                (delta[:, 0] - delta[:, 1]) / self.n_seq,
                jnp.linalg.norm(positions[:, 1] - positions[:, 0], axis=-1),
                pair.astype(jnp.float32),
                win.astype(float),
                loss.astype(float),
                draw.astype(float),
            )
        parts["motor_speed"] = motor_penalty
        reward = reward + motor_penalty
        if self._s2r is not None:
            key, perturb_key = jax.random.split(key)
            perturb = self._s2r.update(
                perturb, race_core.obs(data), jnp.zeros_like(done), perturb_key
            )
        terminal, _ = self._features(data, joint, pool["solo"][index], perturb)
        outside = (
            jnp.any((positions < data.pos_limit_low) | (positions > data.pos_limit_high), axis=-1)
            & crash_event
        )
        metrics = dict(
            gates=event["gates"].astype(float),
            finished=finished[:, 0].astype(float),
            crashed=crash_event[:, 0].astype(float),
            timeout=(timed_out if self.cfg.multi_reward is not None else trunc).astype(float),
            official_done=done.astype(float),
            success=finished[:, 0].astype(float),
            lap_time=finished[:, 0] * seconds,
            **rule_metrics,
            **{f"r_{k}": parts[k] for k in rewards.COMPONENTS},
            r_timeout=parts.get("timeout", jnp.zeros(self.n_envs)),
            win=win.astype(float),
            loss=loss.astype(float),
            draw=draw.astype(float),
            opponent_finished=finished[:, 1].astype(float),
            opponent_crashed=crash_event[:, 1].astype(float),
            collision=pair.astype(float),
            ego_out_of_bounds=outside[:, 0].astype(float),
            opponent_out_of_bounds=outside[:, 1].astype(float),
            opponent_solo=done.astype(float) * pool["solo"][index],
            outcome_done=done.astype(float),
            unresolved=unresolved.astype(float),
        )
        keep = 1 - info["episode_done"]
        episode = {k: v * keep for k, v in info["episode_metrics"].items()}
        episode["sum_reward"] += reward
        episode["length"] += 1
        for k, v in metrics.items():
            episode[k] += v
        reset = self._reset_worlds(data, done, swap_key)
        if self._s2r is not None:
            key, perturb_key = jax.random.split(key)
            perturb = self._s2r.update(
                perturb, race_core.obs(reset), done, perturb_key, advance=False
            )
            reset = self._s2r.apply(reset, perturb)
        sampled = (
            jnp.full((self.n_envs,), info["evaluation_opponent"], jnp.int32)
            if "evaluation_opponent" in info
            else self._sample(sample_key, pool)
        )
        next_index = jnp.where(done, sampled, index)
        previous = jnp.where(done[:, None, None], 0.0, jnp.clip(joint, -1.0, 1.0))
        obs, opponent_obs = self._features(reset, previous, pool["solo"][next_index], perturb)
        next_info = dict(
            info,
            rng=key,
            previous_action=previous,
            opponent_index=next_index,
            opponent_carry=reset_carry(opponent_carry, done | finished[:, 1] | crashed[:, 1]),
            opponent_obs=opponent_obs,
            finish_times=jnp.where(done[:, None], jnp.inf, finish_times),
            learner_reset=(done | finished[:, 0] | crashed[:, 0]).astype(float),
            terminal_obs=terminal,
            truncation=trunc.astype(float),
            steps=data.steps.astype(float),
            episode_done=done.astype(float),
            episode_metrics=episode,
        )
        if perturb is not None:
            next_info["sim_to_real"] = perturb
        return State(
            pipeline_state=reset,
            obs=obs,
            reward=reward,
            done=done.astype(float),
            metrics=metrics,
            info=next_info,
        )

    def update_league_state(self, state: State, params: Any, steps: int) -> State:
        """Install a frozen learner snapshot without replacing active opponent slots."""
        iteration = steps // self.transitions
        if iteration - self.last_snapshot < self.snapshot_interval:
            return state
        self.last_snapshot = iteration
        from ..checkpoint import save

        file = self.league.directory / f"iteration_{iteration:08d}.pkl"
        config = asdict(self.cfg)
        config["action"] = asdict(self.action_cfg)
        save(
            params,
            file,
            network=self.league.network,
            env=config,
            stage="multi",
            steps=getattr(self, "step_offset", 0) + steps,
            league=self.league.metadata(),
            metadata=dict(
                seed=self.seed,
                run_id=self.league.directory.parent.name,
                **(
                    dict(opponent_input_schedule=self.opponent_input_schedule.record(iteration))
                    if hasattr(self, "opponent_input_schedule")
                    else {}
                ),
            ),
        )
        active = set(np.asarray(state.info["opponent_index"]).ravel().tolist())
        installed = self.league.add(file, solo=False, active_slots=active)
        import json

        with (self.league.directory / "snapshots.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(iteration=iteration, checkpoint=str(file), installed=installed))
                + "\n"
            )
        if not installed:
            return state
        pool = self.league.packed()
        devices = state.obs.shape[0]
        packed = jax.tree.map(lambda x: jnp.broadcast_to(x, (devices, *x.shape)), pool)
        return state.replace(info=dict(state.info, league=packed))
