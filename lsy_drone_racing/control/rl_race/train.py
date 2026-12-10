r"""Train the racing policy with Brax PPO in two stages (see README.md).

Every episode samples an aggressiveness knob a in [0, 1] that is part of the observation and
sets the tilt limit, motor penalty, time cost and pretrain progress cap (``aggr_*`` arguments,
see env_wrapper/aggressiveness.py). Evaluation runs fixed levels ``aggr_eval_levels``.

Stage ``pretrain``: reward ``dense_path`` (race reward + arc-length progress along the nominal
path), until the deterministic evaluation from the official start reaches ``switch_success``
(averaged over the evaluation levels).
Stage ``race``: reward ``race``; the critic is re-initialized and trained alone for
``critic_only_iterations`` PPO iterations, then the policy resumes with ``policy_lr_after_switch``.
Stage ``anneal`` (optional, ``anneal_steps > 0``): continues the race stage with the same reward and
both learning rates decaying linearly to ``anneal_to`` of their full value, after a short warmup.
The race stage's ``race_final.pkl`` keeps the full-learning-rate policy as a branch point; the
annealed policy is ``anneal_final.pkl`` (export with ``--stage=anneal``). ``--start_stage=anneal``
anneals an existing full-learning-rate checkpoint.

Usage::

    python -m lsy_drone_racing.control.rl_race.train --run_name=race_s1 --seed=1 \
        --wandb_project=lsy-drone-racing --wandb_group=rl-race
"""

from __future__ import annotations

import json
import math
import pickle
import shutil
import sys
import time
import tomllib
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import fire
import jax
import numpy as np

from lsy_drone_racing.control.rl_race import brax_ppo_train as ppo
from lsy_drone_racing.control.rl_race.env_wrapper import rewards
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ActionConfig
from lsy_drone_racing.control.rl_race.env_wrapper.aggressiveness import AggressivenessConfig
from lsy_drone_racing.control.rl_race.env_wrapper.env import DEFAULT_CONFIG, EnvConfig, RaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig
from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import SimToRealConfig
from lsy_drone_racing.control.rl_race.env_wrapper.starts import StartConfig
from lsy_drone_racing.control.rl_race.network import NetworkConfig, reset_policy_std
from lsy_drone_racing.control.rl_race.optim import iteration_updates, lr_schedules, separate_lr

RL_DIR = Path(__file__).resolve().parent
ACTIVATIONS = ("swish", "elu", "relu", "tanh")


class _SwitchReward(Exception):
    """Raised from progress_fn to end pre-training once the success threshold is met."""


def env_config(
    stage: str,
    roll_limit_deg: float,
    pitch_limit_deg: float,
    yaw_limit_deg: float,
    official_prob: float,
    max_steps: int,
    pretrain_reward: dict[str, float] | None = None,
    race_reward: dict[str, float] | None = None,
    n_gates: int = 2,
    thrust_min_fraction: float = 0.0,
    thrust_max_fraction: float = 1.0,
    reference_path: str = "hermite",
    aggressiveness: AggressivenessConfig | None = None,
    knob_frequencies: int = 3,
) -> EnvConfig:
    """Environment configuration of a stage (``pretrain`` or ``race``).

    ``pretrain_reward`` overrides coefficients of the ``dense_path`` shaping reward; the race
    reward always uses the ``race`` preset.
    """
    if stage == "pretrain":
        reward = rewards.preset("dense_path", **(pretrain_reward or {}))
    else:
        reward = rewards.preset("race", **(race_reward or {}))
    return EnvConfig(
        max_episode_steps=max_steps,
        action=ActionConfig(
            roll_limit_deg=roll_limit_deg,
            pitch_limit_deg=pitch_limit_deg,
            yaw_limit_deg=yaw_limit_deg,
            thrust_min_fraction=thrust_min_fraction,
            thrust_max_fraction=thrust_max_fraction,
        ),
        obs=ObsConfig(n_gates=n_gates, knob_frequencies=knob_frequencies),
        reward=reward,
        start=StartConfig(official_prob=official_prob),
        reference_path=reference_path,
        aggressiveness=aggressiveness or AggressivenessConfig(),
    )


def eval_summary(metrics: dict[str, Any], levels: tuple[float, ...] = ()) -> dict[str, float]:
    """Success rate and lap time of official starts, overall and per aggressiveness level.

    The per-level curves show whether the policy uses the knob.
    """

    def get(name: str) -> float:
        return float(metrics.get(f"eval/episode_{name}", 0.0))

    def ratio(a: float, b: float, empty: float = float("nan")) -> float:
        return a / b if b > 0 else empty

    summary = {
        "eval/success_rate": ratio(get("success"), get("official_done"), 0.0),
        "eval/lap_time": ratio(get("lap_time"), get("success")),
        "eval/gates_passed": get("gates"),
        "eval/crash_rate": get("crashed"),
    }
    for j, level in enumerate(levels):
        done, steps = get(f"a{j}_official_done"), get(f"a{j}_steps")
        summary.update(
            {
                f"eval/a{level:g}/success_rate": ratio(get(f"a{j}_success"), done, 0.0),
                f"eval/a{level:g}/lap_time": ratio(get(f"a{j}_lap_time"), get(f"a{j}_success")),
                f"eval/a{level:g}/crash_rate": ratio(get(f"a{j}_crashed"), done, 0.0),
                f"eval/a{level:g}/tilt_failure_rate": ratio(get(f"a{j}_tilt_failure"), done, 0.0),
                f"eval/a{level:g}/mean_speed": ratio(get(f"a{j}_speed_sum"), steps),
                f"eval/a{level:g}/motor_peak": ratio(get(f"a{j}_motor_peak_fraction_sum"), steps),
            }
        )
    return summary


def save_params(params: Any, target: Path) -> None:
    """Atomically pickle (normalizer, policy, value) parameters on the host."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(jax.device_get(params)))
    temporary.replace(target)


def load_params(source: str | Path) -> Any:
    """Load parameters written by ``save_params`` (trusted local files only)."""
    return pickle.loads(Path(source).read_bytes())


def train(
    run_name: str | None = None,
    output_root: str | None = None,
    seed: int = 0,
    device: str = "gpu",
    # Problem.
    roll_limit_deg: float = 70.0,
    pitch_limit_deg: float = 70.0,
    yaw_limit_deg: float = 70.0,
    thrust_min_fraction: float = 0.0,
    thrust_max_fraction: float = 1.0,
    n_gates: int = 2,
    official_start_prob: float = 0.5,
    max_episode_steps: int = 1250,
    reference_path: str = "hermite",
    sim_to_real: str = "none",
    sim_to_real_nominal_prob: float | None = None,
    sim_to_real_nominal_decay_fraction: float = 0.0,
    sim_to_real_nominal_final_prob: float | None = None,
    sim_to_real_inference_delay_ms: float | None = None,
    sim_to_real_boundary_margin_x: float = 0.10,
    sim_to_real_boundary_margin_y: float = 0.08,
    # Schedule.
    pretrain_max_steps: int = 2_000_000_000,
    pretrain_crash: float | None = 20.0,
    pretrain_time: float | None = 0.2,
    pretrain_progress: float | None = None,
    pretrain_path_lateral: float | None = None,
    race_steps: int = 12_000_000_000,
    switch_success: float = 0.3,
    critic_only_iterations: int = 10,
    start_params: str | None = None,
    start_stage: str = "pretrain",
    continue_race: bool = False,
    start_step: int = 0,
    lr_decay_to: float = 1.0,
    warmup_iterations: int = 0,
    anneal_steps: int = 0,
    anneal_to: float = 0.1,
    anneal_warmup_iterations: int = 5,
    race_time: float | None = 0.05,
    race_crash: float | None = 20.0,
    race_gate: float | None = 5.0,
    race_lap: float | None = 10.0,
    race_lap_bonus: float | None = None,
    race_lap_ref: float | None = None,
    # PPO (Brax): one iteration = num_envs * unroll_length * (batch * minibatches / num_envs).
    num_envs: int = 16384,
    unroll_length: int = 32,
    batch_size: int = 4096,
    num_minibatches: int = 32,
    num_updates_per_batch: int = 4,
    learning_rate: float = 3e-4,
    policy_lr_after_switch: float = 1e-4,
    entropy_cost: float = 5e-3,
    noise_scale: float = 1.0,
    discounting: float = 0.99,
    gae_lambda: float = 0.95,
    clipping_epsilon: float = 0.2,
    max_grad_norm: float = 1.0,
    policy_layers: tuple[int, ...] = (256, 256, 256),
    value_layers: tuple[int, ...] = (256, 256, 256, 256),
    activation: str = "swish",
    # Evaluation and logging.
    intermediate_eval: bool = True,
    eval_every_steps: int = 80_000_000,
    pretrain_eval_every_steps: int | None = None,
    race_eval_every_steps: int | None = None,
    num_eval_envs: int = 512,
    final_eval_episodes: int = 1024,
    final_eval_seeds: tuple[int, ...] = (100000, 200000, 300000),
    final_eval_batch_size: int = 256,
    save_step_checkpoints: bool = False,
    final_eval: bool = True,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_group: str | None = None,
    initial_std: float | None = None,
    sim_to_real_gate_margin: float = 0.015,
    sim_to_real_weights_path: str | None = None,
    sim_to_real_warmup_steps: int = 20,
    sim_to_real_gain_min: float = 0.9,
    sim_to_real_gain_max: float = 1.1,
    sim_to_real_start_xy_half_width_m: float | None = 0.13,
    race_ang_vel: float | None = None,
    track_config: str | None = None,
    upload_checkpoint: bool = True,
    # Aggressiveness knob: (a=0, a=1) value pairs, interpolated linearly per episode.
    aggr_tilt_deg: tuple[float, float] = (70.0, 90.0),
    aggr_motor_penalty: tuple[float, float] = (0.10, 0.0),
    aggr_time_scale: tuple[float, float] = (0.0, 1.0),
    aggr_progress_speed: tuple[float, float] = (3.0, 8.3),
    aggr_endpoint_prob: float = 2 / 3,
    aggr_eval_levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    min_height_m: float = 0.10,
    takeoff_grace_s: float = 1.0,
    motor_free_fraction: float = 0.80,
    knob_frequencies: int = 3,
    film: bool = True,
) -> str:
    """Run the staged training and return the run directory."""
    if not 0 <= sim_to_real_nominal_decay_fraction <= 1:
        raise ValueError("sim_to_real_nominal_decay_fraction must lie in [0, 1]")
    s2r_config = SimToRealConfig(
        sim_to_real,
        sim_to_real_nominal_prob,
        sim_to_real_inference_delay_ms,
        boundary_margin_xy=(sim_to_real_boundary_margin_x, sim_to_real_boundary_margin_y),
        nominal_final_prob=sim_to_real_nominal_final_prob,
        gate_margin=sim_to_real_gate_margin if sim_to_real != "none" else 0.0,
        weights_path=sim_to_real_weights_path,
        warmup_steps=sim_to_real_warmup_steps,
        gain_range=(sim_to_real_gain_min, sim_to_real_gain_max),
        start_xy_half_width_m=sim_to_real_start_xy_half_width_m,
    )
    sim_to_real_nominal_prob = s2r_config.nominal_prob
    sim_to_real_nominal_final_prob = s2r_config.nominal_final_prob
    if eval_every_steps <= 0:
        raise ValueError("eval_every_steps must be positive")
    if reference_path not in {"hermite", "dynamic"}:
        raise ValueError("reference_path must be hermite or dynamic")
    if pretrain_eval_every_steps is not None and pretrain_eval_every_steps <= 0:
        raise ValueError("pretrain_eval_every_steps must be positive or None")
    if race_eval_every_steps is not None and race_eval_every_steps <= 0:
        raise ValueError("race_eval_every_steps must be positive or None")
    if final_eval_episodes < 1 or final_eval_batch_size < 1 or not final_eval_seeds:
        raise ValueError("Final evaluation needs positive episodes, batch size and seeds")
    if start_stage not in {"pretrain", "race", "anneal"}:
        raise ValueError("start_stage must be pretrain, race or anneal")
    if start_stage != "pretrain" and start_params is None:
        raise ValueError(f"start_stage={start_stage} needs start_params")
    if initial_std is not None:
        if start_params is None:
            raise ValueError("initial_std requires start_params")
        if not math.isfinite(initial_std) or initial_std <= 0.001 * noise_scale:
            raise ValueError("initial_std must be finite and exceed 0.001 * noise_scale")
    if start_stage == "anneal" and anneal_steps <= 0:
        raise ValueError("start_stage=anneal needs anneal_steps > 0")
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}")
    if (batch_size * num_minibatches) % num_envs:
        raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")
    if knob_frequencies < 0:
        raise ValueError("knob_frequencies must be nonnegative")
    knob_cfg = AggressivenessConfig(
        tilt_deg=tuple(aggr_tilt_deg),
        motor_penalty=tuple(aggr_motor_penalty),
        time_scale=tuple(aggr_time_scale),
        progress_speed=tuple(aggr_progress_speed),
        endpoint_prob=aggr_endpoint_prob,
        min_height_m=min_height_m,
        takeoff_grace_s=takeoff_grace_s,
        motor_free_fraction=motor_free_fraction,
    )
    eval_knob_cfg = replace(knob_cfg, eval_levels=tuple(float(v) for v in aggr_eval_levels))

    source_track = Path(track_config or DEFAULT_CONFIG).expanduser().resolve()
    track_record = tomllib.loads(source_track.read_text())["env"]["track"]
    run_name = run_name or datetime.now().strftime("race_%Y%m%d_%H%M%S")
    root = Path(output_root).expanduser().resolve() if output_root else RL_DIR / "outputs"
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source_track, run_dir / "track.toml")
    track_config = str(run_dir / "track.toml")
    settings = {
        key: value
        for key, value in locals().copy().items()
        if key not in ("s2r_config", "source_track", "track_record", "knob_cfg", "eval_knob_cfg")
    }
    settings["policy_layers"], settings["value_layers"] = list(policy_layers), list(value_layers)
    network_config = NetworkConfig(
        tuple(policy_layers), tuple(value_layers), activation, noise_scale, film
    )
    network = network_config.metadata()
    network_factory = network_config.factory(ObsConfig(knob_frequencies=knob_frequencies).knob_size)
    import wandb

    wandb_run = wandb.run
    if wandb_project:
        wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=wandb_group,
            name=run_name,
            dir=str(run_dir),
            config={
                key: str(value) if isinstance(value, Path) else value
                for key, value in settings.items()
            },
        )

    overrides = {
        "crash": pretrain_crash,
        "time": pretrain_time,
        "progress": pretrain_progress,
        "path_lateral": pretrain_path_lateral,
    }
    pretrain_reward = {key: value for key, value in overrides.items() if value is not None}
    race_reward = {
        key: value
        for key, value in {
            "time": race_time,
            "crash": race_crash,
            "gate": race_gate,
            "lap": race_lap,
            "lap_bonus": race_lap_bonus,
            "lap_ref": race_lap_ref,
            "ang_vel": race_ang_vel,
        }.items()
        if value is not None
    }
    step_offset = start_step
    params = load_params(start_params) if start_params else None
    if initial_std is not None:
        params = reset_policy_std(params, initial_std, noise_scale)
        print(f"Initial pre-tanh std reset to {initial_std:g}", flush=True)
    stage_log: list[dict[str, Any]] = []
    stages = {"pretrain": ["pretrain", "race"], "race": ["race"], "anneal": []}[start_stage]
    if anneal_steps > 0:
        stages.append("anneal")
    try:
        for stage in stages:
            cfg = env_config(
                stage,
                roll_limit_deg,
                pitch_limit_deg,
                yaw_limit_deg,
                official_start_prob,
                max_episode_steps,
                pretrain_reward,
                race_reward,
                n_gates,
                thrust_min_fraction,
                thrust_max_fraction,
                reference_path,
                knob_cfg,
                knob_frequencies,
            )
            eval_cfg = env_config(
                stage,
                roll_limit_deg,
                pitch_limit_deg,
                yaw_limit_deg,
                1.0,
                max_episode_steps,
                pretrain_reward,
                race_reward,
                n_gates,
                thrust_min_fraction,
                thrust_max_fraction,
                reference_path,
                eval_knob_cfg,
                knob_frequencies,
            )
            stage_budget = {
                "pretrain": pretrain_max_steps,
                "race": race_steps,
                "anneal": anneal_steps,
            }[stage]
            profile = replace(
                s2r_config,
                nominal_decay_steps=(
                    max(1, int(stage_budget * sim_to_real_nominal_decay_fraction / num_envs))
                    if sim_to_real_nominal_decay_fraction
                    else 0
                ),
            )
            cfg = replace(cfg, sim_to_real=profile)
            eval_cfg = replace(eval_cfg, sim_to_real=profile.for_evaluation())
            env = RaceEnv(num_envs, cfg, config_path=track_config, device=device, seed=seed)
            eval_env = RaceEnv(
                num_eval_envs, eval_cfg, config_path=track_config, device=device, seed=seed + 10_000
            )
            steps = {"pretrain": pretrain_max_steps, "race": race_steps, "anneal": anneal_steps}[
                stage
            ]
            (run_dir / f"{stage}_config.json").write_text(
                json.dumps(
                    {
                        "stage": stage,
                        "env": asdict(cfg),
                        "network": network,
                        "freq": env.freq,
                        "config_path": track_config,
                        "track_gate_order": track_record["gate_order"],
                        "thrust_min": env.action_cfg.thrust_min,
                        "thrust_max": env.action_cfg.thrust_max,
                        "settings": {
                            k: str(v) if isinstance(v, Path) else v for k, v in settings.items()
                        },
                    },
                    indent=2,
                )
                + "\n"
            )
            latest: dict[str, Any] = {}
            started = time.time()
            # Actual learning rates (Brax's training/learning_rate logs the constant argument only).
            schedule: dict[str, Any] = {
                "policy": lambda _: learning_rate,
                "value": lambda _: learning_rate,
            }

            def keep_params(step: int, _make_policy: Any, current: Any, stage: str = stage) -> None:
                latest["step"], latest["params"] = step, current
                save_params(current, run_dir / "checkpoints" / f"{stage}_latest.pkl")
                if save_step_checkpoints:
                    save_params(current, run_dir / "checkpoints" / f"{stage}_step_{step:012d}.pkl")

            def progress(step: int, metrics: dict[str, Any], stage: str = stage) -> None:
                values = {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}
                if profile.preset != "none":
                    duration = profile.nominal_decay_steps * num_envs
                    values["train/nominal_sampling_prob"] = (
                        profile.nominal_final_prob
                        + (profile.nominal_prob - profile.nominal_final_prob)
                        * max(0.0, 1.0 - step / duration)
                        if duration
                        else profile.nominal_prob
                    )
                is_eval = "eval/episode_reward" in values
                if is_eval:
                    values.update(eval_summary(values, eval_knob_cfg.eval_levels))
                values["stage"] = {"pretrain": 0.0, "race": 1.0, "anneal": 2.0}[stage]
                opt_step = (step // transitions) * updates
                values["lr/policy"] = float(schedule["policy"](opt_step))
                values["lr/value"] = float(schedule["value"](opt_step))
                with (run_dir / "training_metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                step=step_offset + step,
                                wall_seconds=time.time() - started,
                                is_eval=is_eval,
                                metrics=values,
                            )
                        )
                        + "\n"
                    )
                if wandb_run is not None:
                    wandb_run.log(values, step=step_offset + step)
                if not is_eval:
                    if not intermediate_eval:
                        print(
                            f"[{stage}] step {step_offset + step:,d} | "
                            f"{(time.time() - started) / 60:.1f} min (evaluation disabled)",
                            flush=True,
                        )
                    return
                rate, lap = values["eval/success_rate"], values["eval/lap_time"]
                elapsed = time.time() - started
                levels = " | ".join(
                    f"a{v:g}: {values[f'eval/a{v:g}/success_rate']:4.0%} "
                    f"{values[f'eval/a{v:g}/lap_time']:5.2f}s "
                    f"{values[f'eval/a{v:g}/mean_speed']:4.2f}m/s"
                    for v in eval_knob_cfg.eval_levels
                )
                print(
                    f"[{stage}] step {step_offset + step:>13,d} | success {rate:5.1%} | "
                    f"lap {lap:5.2f}s | gates {values['eval/gates_passed']:4.2f} | "
                    f"{elapsed / 60:6.1f} min | {levels}",
                    flush=True,
                )
                if stage == "pretrain" and step > 0 and rate >= switch_success:
                    raise _SwitchReward

            kwargs: dict[str, Any] = {}
            if params is not None:
                kwargs["restore_params"] = params
            updates = iteration_updates(num_updates_per_batch, num_minibatches)
            transitions = batch_size * num_minibatches * unroll_length
            # Pretrain checks determine reward switching. Race/anneal keep the existing host
            # chunks and budget rounding; their eval spacing only skips observation rollouts.
            pretrain_interval = pretrain_eval_every_steps or eval_every_steps
            chunk_interval = pretrain_interval if stage == "pretrain" else eval_every_steps
            observation_interval = (
                pretrain_interval
                if stage == "pretrain"
                else race_eval_every_steps or 20 * pretrain_interval
            )
            eval_intervals = max(steps // chunk_interval, 1)
            iterations_per_eval = -(-steps // (eval_intervals * transitions))
            decay = eval_intervals * iterations_per_eval * updates
            lr_args: dict[str, Any] | None = None
            if stage == "anneal":
                # Same reward, critic kept: short warmup (fresh Adam), then decay to anneal_to.
                warm = anneal_warmup_iterations * updates
                lr_args = {
                    "policy_lr": policy_lr_after_switch,
                    "value_lr": learning_rate,
                    "warmup_steps": warm,
                    "decay_steps": max(decay - warm, 1),
                    "final_lr_factor": anneal_to,
                }
            elif stage == "race" and params is not None and continue_race:
                # Continue a race-stage run: keep the critic, no freeze.
                warm = warmup_iterations * updates
                lr_args = {
                    "policy_lr": policy_lr_after_switch,
                    "value_lr": learning_rate,
                    "warmup_steps": warm,
                    "decay_steps": max(decay - warm, 0),
                    "final_lr_factor": lr_decay_to,
                }
            elif stage == "race" and params is not None:
                kwargs["restore_value_fn"] = False  # critic re-initialized for the new reward
                freeze = critic_only_iterations * updates
                lr_args = {
                    "policy_lr": policy_lr_after_switch,
                    "value_lr": learning_rate,
                    "freeze_policy_steps": freeze,
                    "decay_steps": max(decay - freeze, 0),
                    "final_lr_factor": lr_decay_to,
                }
            if lr_args is not None:
                kwargs["optimizer_override"] = separate_lr(max_grad_norm=max_grad_norm, **lr_args)
                schedule["policy"], schedule["value"] = lr_schedules(**lr_args)
            switched = False
            try:
                _, params, _ = ppo.train(
                    environment=env,
                    eval_env=eval_env,
                    wrap_env=False,
                    num_timesteps=steps,
                    episode_length=max_episode_steps,
                    num_envs=num_envs,
                    num_eval_envs=num_eval_envs,
                    unroll_length=unroll_length,
                    batch_size=batch_size,
                    num_minibatches=num_minibatches,
                    num_updates_per_batch=num_updates_per_batch,
                    learning_rate=learning_rate,
                    entropy_cost=entropy_cost,
                    discounting=discounting,
                    gae_lambda=gae_lambda,
                    clipping_epsilon=clipping_epsilon,
                    max_grad_norm=max_grad_norm,
                    normalize_observations=True,
                    network_factory=network_factory,
                    num_evals=eval_intervals + 1,
                    deterministic_eval=True,
                    # Pretrain needs success measurements to switch to the race reward.
                    run_evals=stage == "pretrain" or intermediate_eval,
                    eval_every_steps=observation_interval,
                    log_training_metrics=True,
                    seed=seed,
                    progress_fn=progress,
                    policy_params_fn=keep_params,
                    **kwargs,
                )
                end_step = latest["step"]  # Brax rounds up to whole iterations
            except _SwitchReward:
                switched = True
                params, end_step = latest["params"], latest["step"]
            path = run_dir / "checkpoints" / f"{stage}_final.pkl"
            save_params(params, path)
            stage_log.append(
                {
                    "stage": stage,
                    "steps": end_step,
                    "switched_on_success": switched,
                    "ppo_iterations": end_step // transitions,
                    "optimizer_updates": (end_step // transitions) * updates,
                }
            )
            step_offset += end_step
            if wandb_run is not None and wandb_project and upload_checkpoint:
                (run_dir / "stages.json").write_text(json.dumps(stage_log, indent=2) + "\n")
                artifact = wandb.Artifact(f"final-{wandb_run.id}", type="model")
                for file in (
                    path,
                    run_dir / f"{stage}_config.json",
                    run_dir / "stages.json",
                    run_dir / "track.toml",
                ):
                    artifact.add_file(str(file))
                wandb_run.log_artifact(artifact)
                wandb_run.summary.update({"checkpoint": str(path), "checkpoint_uploaded": True})
            if stage == "pretrain" and not switched:
                print(
                    f"Pre-training did not reach {switch_success:.0%} success within "
                    f"{steps:,d} steps; stopping before the race stage.",
                    flush=True,
                )
                break
        if final_eval and stage_log and stage_log[-1]["stage"] in {"race", "anneal"}:
            from lsy_drone_racing.control.rl_race.evaluation import evaluate, flat_metrics

            report = evaluate(
                str(run_dir),
                stage=stage_log[-1]["stage"],
                episodes=final_eval_episodes,
                seeds=final_eval_seeds,
                batch_size=final_eval_batch_size,
                device=device,
                levels=eval_knob_cfg.eval_levels,
            )
            if wandb_run is not None:
                wandb_run.log(flat_metrics(report), step=step_offset)
                wandb_run.summary["final_checkpoint"] = report["checkpoint"]
    finally:
        (run_dir / "stages.json").write_text(json.dumps(stage_log, indent=2) + "\n")
        if wandb_run is not None and wandb_project:
            wandb_run.finish(exit_code=1 if sys.exc_info()[0] is not None else 0)
    return str(run_dir)


if __name__ == "__main__":
    fire.Fire(train)
