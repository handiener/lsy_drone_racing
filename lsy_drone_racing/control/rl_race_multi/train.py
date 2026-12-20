"""Solo dense -> solo sparse -> frozen-opponent league, using the vendored Brax PPO.

``knob`` other than ``none`` trains an aggressiveness-knob LSTM (no sim-to-real wrapper yet):
every episode draws a in [0, 1], appended to the observation, which sets the tilt limit, motor
penalty, time cost and pretrain progress cap (``aggr_*`` arguments, see
env_wrapper/aggressiveness.py). ``knob`` picks how the network reads it (network.py). Evaluation
runs the fixed levels ``aggr_eval_levels``. In Multi every knob opponent flies at its own a, drawn
from ``aggr_opponent_range``; ``league_mix`` sets the share of each opponent kind.
"""

import inspect
import json
import math
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

import fire
import numpy as np

from . import brax_ppo_train as ppo
from . import checkpoint
from .env_wrapper import rewards
from .env_wrapper.actions import ActionConfig
from .env_wrapper.aggressiveness import AggressivenessConfig
from .env_wrapper.env import DEFAULT_CONFIG as SOLO_DEFAULT_CONFIG
from .env_wrapper.env import EnvConfig, RaceEnv
from .env_wrapper.multi import DEFAULT_CONFIG as MULTI_DEFAULT_CONFIG
from .env_wrapper.multi import MultiRaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.sim_to_real_wrapper import SimToRealConfig
from .env_wrapper.sim_to_real_wrapper.finetune_profiles import run_profiles
from .env_wrapper.starts import StartConfig
from .league import League
from .network import NetworkConfig, OpponentInputSchedule, reset_policy_std, scale_opponent_inputs
from .optim import iteration_updates, lr_at_step, separate_lr

RL_DIR = Path(__file__).resolve().parent


class _SwitchReward(Exception):
    """Stop at a successfully evaluated stage boundary, preserving latest actor weights."""


def eval_summary(metrics: dict, levels: tuple[float, ...] = ()) -> dict:
    """Convert summed official-start episode metrics to success rate and successful lap time.

    Knob runs add the same per aggressiveness level, plus crash/tilt-failure rates and speed.
    """

    def get(name: str) -> float:
        return float(metrics.get(f"eval/episode_{name}", 0))

    def ratio(a: float, b: float) -> float:
        return a / b if b else 0.0

    summary = {
        "eval/success_rate": ratio(get("success"), get("official_done")),
        "eval/lap_time": ratio(get("lap_time"), get("success")),
    }
    for j, level in enumerate(levels):
        done, steps = get(f"a{j}_official_done"), get(f"a{j}_steps")
        summary.update(
            {
                f"eval/a{level:g}/success_rate": ratio(get(f"a{j}_success"), done),
                f"eval/a{level:g}/lap_time": ratio(get(f"a{j}_lap_time"), get(f"a{j}_success")),
                f"eval/a{level:g}/crash_rate": ratio(get(f"a{j}_crashed"), done),
                f"eval/a{level:g}/tilt_failure_rate": ratio(get(f"a{j}_tilt_failure"), done),
                f"eval/a{level:g}/mean_speed": ratio(get(f"a{j}_speed_sum"), steps),
                f"eval/a{level:g}/motor_peak": ratio(get(f"a{j}_motor_peak_fraction_sum"), steps),
            }
        )
    return summary


def _finetune_options(source: str, overrides: dict) -> dict:
    """Resolve a selected sparse LSTM and express its continuation as ordinary train kwargs."""
    selected = Path(source).expanduser().resolve()
    path = selected / "checkpoints/race_final.pkl" if selected.is_dir() else selected
    model = checkpoint.load(path)
    if model["stage"] != "race":
        raise ValueError("Solo sim-to-real fine-tuning requires a sparse race checkpoint")
    source_run = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    record_path = source_run / "race_config.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    allowed = inspect.signature(train).parameters
    saved = model.get("metadata", {}).get("settings", record.get("settings", {}))
    options = {k: v.default for k, v in allowed.items()}
    options.update({k: v for k, v in saved.items() if k in allowed})
    env, net = model["env"], model["network"]
    if "knob" in net:
        raise ValueError("Knob checkpoints cannot be sim-to-real fine-tuned yet")
    # These are the actual trained contracts, not possibly stale launch defaults.
    options.update(
        {
            k: env["action"][k]
            for k in (
                "roll_limit_deg",
                "pitch_limit_deg",
                "yaw_limit_deg",
                "thrust_min_fraction",
                "thrust_max_fraction",
            )
        }
    )
    options.update(
        {
            f"race_{k}": env["reward"][k]
            for k in ("time", "crash", "gate", "lap", "lap_bonus", "lap_ref", "ang_vel")
        }
    )
    start = StartConfig(**env["start"])
    if start != StartConfig(official_prob=start.official_prob):
        raise ValueError("Fine-tune source has unsupported custom path-start settings")
    options.update(
        reference_path=env.get("reference_path", "hermite"),
        official_start_prob=start.official_prob,
        max_episode_steps=env["max_episode_steps"],
        n_gates=env["obs"]["n_gates"],
        pretrain_path_lateral=env["reward"]["path_lateral"],
        hidden_size=net["hidden_size"],
        policy_layers=tuple(net["policy_layers"]),
        value_layers=tuple(net["value_layers"]),
        activation=net["activation"],
        noise_scale=net["noise_scale"],
        initial_std=0.25,
        run_name=f"{source_run.name}_stronger_s22",
        seed=22,
        output_root=str(RL_DIR / "outputs/sim_to_real_finetune"),
        learning_rate=1e-4,
        policy_lr_after_switch=2e-5,
        entropy_cost=0.001,
        warmup_iterations=5,
        lr_decay_to=0.5,
        sim_to_real="residual",
        sim_to_real_nominal_prob=0.2,
        sim_to_real_nominal_decay_fraction=0.0,
        sim_to_real_nominal_final_prob=0.2,
        sim_to_real_inference_delay_ms=None,
        sim_to_real_boundary_margin_x=0.10,
        sim_to_real_boundary_margin_y=0.08,
        sim_to_real_gate_margin=0.015,
        sim_to_real_min_height_m=0.10,
        sim_to_real_max_tilt_deg=80.0,
        sim_to_real_takeoff_grace_s=1.0,
        sim_to_real_motor_free_fraction=0.80,
        sim_to_real_motor_penalty=0.05,
        sim_to_real_warmup_steps=20,
        sim_to_real_gain_min=0.9,
        sim_to_real_gain_max=1.1,
        sim_to_real_start_xy_half_width_m=0.13,
        solo_config=str(SOLO_DEFAULT_CONFIG),
        multi_config=str(MULTI_DEFAULT_CONFIG),
        intermediate_eval=False,
        multi_sim_to_real="residual",
        multi_sim_to_real_nominal_prob=0.2,
        final_eval_episodes=1024,
        final_eval_seeds=(610000, 620000, 630000),
        final_eval_batch_size=256,
        num_eval_envs=64,
        wandb_project=None,
        wandb_entity=None,
        wandb_group=None,
    )
    # Fine-tuning migrates weights to the current course. Historical source snapshots
    # remain untouched and can still be selected explicitly through overrides.
    options.update(overrides)
    if "run_name" not in overrides:
        options["run_name"] = f"{source_run.name}_stronger_s{options['seed']}"
    options.update(
        config_file=None,
        finetune_source=None,
        finetune_steps=None,
        finetune_iterations=None,
        start_params=str(path),
        start_stage="race",
        end_stage="race",
        stop_on_success=False,
        reset_critic=False,
        critic_only_iterations=0,
    )
    size = options["batch_size"] * options["num_minibatches"] * options["unroll_length"]
    updates = options["num_minibatches"] * options["num_updates_per_batch"]
    if size <= 0 or updates <= 0:
        raise ValueError("Fine-tune PPO sizes must be positive")
    steps, iterations = overrides.get("finetune_steps"), overrides.get("finetune_iterations")
    if steps is not None and iterations is not None:
        raise ValueError("Choose finetune_steps or finetune_iterations, not both")
    if steps is not None:
        if steps <= 0 or steps % size:
            raise ValueError(f"finetune_steps must be a positive multiple of {size:,}")
        iterations = steps // size
    iterations = math.ceil(98304 / updates) if iterations is None else iterations
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("finetune_iterations must be a positive integer")
    interval = overrides.get("checkpoint_every_iterations")
    if interval is None:
        interval = min(iterations, 1024)
    if interval <= 0 or iterations % interval:
        raise ValueError("checkpoint_every_iterations must divide finetune_iterations")
    options.update(
        race_steps=iterations * size,
        checkpoint_every_iterations=interval,
        eval_every_steps=interval * size,
    )
    if options["sim_to_real"] == "none":
        raise ValueError("Sim-to-real fine-tuning requires a non-nominal wrapper preset")
    print(
        f"Fine-tune {path}\n{iterations:,} PPO iterations, {iterations * size:,} transitions, "
        f"{iterations * updates:,} optimizer updates",
        flush=True,
    )
    return options


def _train(
    run_name: str | None = None,
    output_root: str | None = None,
    seed: int = 1,
    device: str = "gpu",
    config_file: str | None = None,
    finetune_source: str | None = None,
    finetune_steps: int | None = None,
    finetune_iterations: int | None = None,
    finetune_profiles: str = "all",
    finetune_dry_run: bool = False,
    sim_to_real: str = "none",
    multi_sim_to_real: str = "none",
    multi_sim_to_real_nominal_prob: float | None = None,
    sim_to_real_nominal_prob: float | None = None,
    sim_to_real_nominal_decay_fraction: float = 0.0,
    sim_to_real_nominal_final_prob: float | None = None,
    sim_to_real_inference_delay_ms: float | None = None,
    sim_to_real_boundary_margin_x: float = 0.10,
    sim_to_real_boundary_margin_y: float = 0.08,
    multi_reward: str = "competitive_sparse",
    multi_reward_overrides: dict | None = None,
    opponent_input_ramp_iterations: int = 0,
    multi_initial_std: float | None = 0.25,
    roll_limit_deg: float = 80.0,
    pitch_limit_deg: float = 80.0,
    yaw_limit_deg: float = 70.0,
    thrust_min_fraction: float = 0.0,
    thrust_max_fraction: float = 1.0,
    n_gates: int = 2,
    official_start_prob: float = 0.5,
    max_episode_steps: int = 1250,
    pretrain_max_steps: int = 2_013_265_920,
    race_steps: int = 2_516_582_400,
    multi_steps: int = 2_684_354_560,
    switch_success: float = 0.3,
    sparse_switch_success: float = 0.7,
    critic_only_iterations: int = 80,
    reset_critic: bool = True,
    start_params: str | None = None,
    start_stage: str = "pretrain",
    end_stage: str = "multi",
    stop_on_success: bool = True,
    reference_path: str = "hermite",
    solo_checkpoint: str | None = None,
    league_manifest: str | None = None,
    league_weights: str | None = None,
    fixed_opponent_fraction: float = 0.25,
    league_mix: dict[str, float] | None = None,
    solo_config: str | None = None,
    multi_config: str | None = None,
    pretrain_crash: float = 20.0,
    pretrain_time: float = 0.2,
    pretrain_progress: float = 15.0,
    pretrain_path_lateral: float = 1.0,
    race_time: float = 0.05,
    race_ang_vel: float = 0.005,
    race_crash: float = 20.0,
    race_gate: float = 5.0,
    race_lap: float = 10.0,
    race_lap_bonus: float = 0.0,
    race_lap_ref: float = 4.0,
    competition_progress: float = 0.1,
    ranking_reward: float = 0.1,
    proximity_penalty: float = 0.02,
    proximity_distance: float = 0.4,
    inter_collision_penalty: float = 25.0,
    outcome_reward: float = 1.0,
    num_envs: int = 16384,
    unroll_length: int = 32,
    batch_size: int = 4096,
    num_minibatches: int = 4,
    num_updates_per_batch: int = 4,
    learning_rate: float = 3e-4,
    policy_lr_after_switch: float = 1e-4,
    entropy_cost: float = 5e-3,
    noise_scale: float = 1.0,
    discounting: float = 0.99,
    gae_lambda: float = 0.95,
    clipping_epsilon: float = 0.2,
    max_grad_norm: float = 1.0,
    hidden_size: int = 256,
    policy_layers: tuple[int, ...] = (512, 512),
    value_layers: tuple[int, ...] = (512, 512),
    activation: str = "leaky_relu",
    # Aggressiveness knob (solo only): network input mode and (a=0, a=1) value pairs.
    knob: str = "none",
    knob_frequencies: int = 3,
    aggr_tilt_deg: tuple[float, float] = (70.0, 90.0),
    aggr_motor_penalty: tuple[float, float] = (0.2, 0.0),
    aggr_time_scale: tuple[float, float] = (1.0, 1.0),
    aggr_progress_speed: tuple[float, float] = (3.0, 8.3),
    aggr_collision_scale: tuple[float, float] = (1.0, 1.0),
    aggr_endpoint_prob: float = 2 / 3,
    aggr_redraw_prob: float = 0.0,
    aggr_eval_levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    aggr_opponent_range: tuple[float, float] = (0.0, 1.0),
    warmup_iterations: int = 0,
    lr_decay_to: float = 1.0,
    checkpoint_every_iterations: int | None = None,
    eval_every_steps: int = 167_772_160,
    num_eval_envs: int = 128,
    intermediate_eval: bool = False,
    final_eval_episodes: int = 16,
    final_eval_seeds: tuple[int, ...] = (410000,),
    final_eval_batch_size: int = 16,
    final_eval_opponents: str = "all",
    snapshot_interval: int = 256,
    league_capacity: int = 64,
    solo_opponent_fraction: float = 0.0,
    sampling_exponent: float = 0.9,
    swap_starts: bool = True,
    deterministic_opponent: bool = True,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_group: str | None = None,
    initial_std: float | None = None,
    sim_to_real_gate_margin: float = 0.015,
    sim_to_real_weights_path: str | None = None,
    multi_downwash: bool = False,
    sim_to_real_min_height_m: float = 0.10,
    sim_to_real_max_tilt_deg: float = 80.0,
    sim_to_real_takeoff_grace_s: float = 1.0,
    sim_to_real_motor_free_fraction: float = 0.80,
    sim_to_real_motor_penalty: float = 0.05,
    sim_to_real_warmup_steps: int = 20,
    sim_to_real_gain_min: float = 0.9,
    sim_to_real_gain_max: float = 1.1,
    sim_to_real_start_xy_half_width_m: float | None = 0.13,
    upload_checkpoint: bool = True,
) -> str:
    """Train the selected curriculum stages; unmet success gates never silently advance.

    Resume restores model/normalizer, not Adam, RNG or recurrent rollout state.
    Solo stages always evaluate; intermediate_eval controls only league evaluation.
    finetune_source selects a sparse run or checkpoint for mixed solo continuation,
    inheriting its problem and network. Use finetune_iterations or finetune_steps
    to override the default budget of at least 65,536 optimizer updates.
    initial_std initializes exploration once when continuing a solo checkpoint.
    """
    settings = {k: v for k, v in locals().copy().items()}
    if finetune_steps is not None or finetune_iterations is not None:
        raise ValueError("finetune_steps/iterations require finetune_source")
    if finetune_dry_run:
        raise ValueError("finetune_dry_run requires finetune_source")
    if not 0 <= sim_to_real_nominal_decay_fraction <= 1:
        raise ValueError("sim_to_real_nominal_decay_fraction must lie in [0, 1]")
    solo_profile = SimToRealConfig(
        sim_to_real,
        sim_to_real_nominal_prob,
        sim_to_real_inference_delay_ms,
        boundary_margin_xy=(sim_to_real_boundary_margin_x, sim_to_real_boundary_margin_y),
        nominal_final_prob=sim_to_real_nominal_final_prob,
        gate_margin=sim_to_real_gate_margin,
        weights_path=sim_to_real_weights_path,
        min_height_m=sim_to_real_min_height_m,
        max_tilt_deg=sim_to_real_max_tilt_deg,
        takeoff_grace_s=sim_to_real_takeoff_grace_s,
        motor_free_fraction=sim_to_real_motor_free_fraction,
        motor_penalty=sim_to_real_motor_penalty,
        warmup_steps=sim_to_real_warmup_steps,
        gain_range=(sim_to_real_gain_min, sim_to_real_gain_max),
        start_xy_half_width_m=sim_to_real_start_xy_half_width_m,
    )
    multi_profile = SimToRealConfig(
        multi_sim_to_real,
        multi_sim_to_real_nominal_prob,
        sim_to_real_inference_delay_ms,
        weights_path=sim_to_real_weights_path,
        boundary_margin_xy=(sim_to_real_boundary_margin_x, sim_to_real_boundary_margin_y),
        min_height_m=sim_to_real_min_height_m,
        max_tilt_deg=sim_to_real_max_tilt_deg,
        takeoff_grace_s=sim_to_real_takeoff_grace_s,
        motor_free_fraction=sim_to_real_motor_free_fraction,
        motor_penalty=sim_to_real_motor_penalty,
        warmup_steps=sim_to_real_warmup_steps,
        gain_range=(sim_to_real_gain_min, sim_to_real_gain_max),
        start_xy_half_width_m=sim_to_real_start_xy_half_width_m,
    )
    sim_to_real_nominal_prob = solo_profile.nominal_prob
    sim_to_real_nominal_final_prob = solo_profile.nominal_final_prob
    multi_sim_to_real_nominal_prob = multi_profile.nominal_prob
    settings.update(
        sim_to_real_nominal_prob=sim_to_real_nominal_prob,
        sim_to_real_nominal_final_prob=sim_to_real_nominal_final_prob,
        multi_sim_to_real_nominal_prob=multi_sim_to_real_nominal_prob,
    )
    # W&B delivers 80.0 as the integer 80, which would change the dtype of the reward metrics.
    overrides = {name: float(value) for name, value in (multi_reward_overrides or {}).items()}
    competition = rewards.multi_preset(multi_reward, **overrides)
    if final_eval_opponents not in {"all", "fixed"}:
        raise ValueError("final_eval_opponents must be all or fixed")
    if warmup_iterations < 0 or not 0 < lr_decay_to <= 1:
        raise ValueError("Invalid learning-rate warmup/decay")
    if opponent_input_ramp_iterations < 0:
        raise ValueError("opponent_input_ramp_iterations must be nonnegative")
    if multi_initial_std is not None and (
        not math.isfinite(multi_initial_std) or multi_initial_std <= 0.001 * noise_scale
    ):
        raise ValueError("multi_initial_std must be finite and exceed 0.001 * noise_scale")
    if initial_std is not None and (
        not math.isfinite(initial_std) or initial_std <= 0.001 * noise_scale
    ):
        raise ValueError("initial_std must be finite and exceed 0.001 * noise_scale")
    order = ["pretrain", "race", "multi"]
    if start_stage not in order or end_stage not in order:
        raise ValueError("Invalid start_stage/end_stage")
    if order.index(start_stage) > order.index(end_stage):
        raise ValueError("start_stage must not follow end_stage")
    if checkpoint_every_iterations is not None:
        size = batch_size * num_minibatches * unroll_length
        if checkpoint_every_iterations <= 0 or size <= 0:
            raise ValueError("checkpoint_every_iterations and PPO sizes must be positive")
        budgets = dict(pretrain=pretrain_max_steps, race=race_steps, multi=multi_steps)
        for stage in order[order.index(start_stage) : order.index(end_stage) + 1]:
            if budgets[stage] % (size * checkpoint_every_iterations):
                raise ValueError(
                    "Stage budget must be divisible by checkpoint interval transitions"
                )
    if reference_path not in {"hermite", "dynamic"}:
        raise ValueError("reference_path must be hermite or dynamic")
    if not 0 <= fixed_opponent_fraction <= 1:
        raise ValueError("fixed_opponent_fraction must be in [0, 1]")
    if start_stage != "pretrain" and not start_params:
        raise ValueError("Stage resume requires start_params")
    if initial_std is not None and (not start_params or start_stage == "multi"):
        raise ValueError("initial_std requires a solo checkpoint continuation")
    if start_stage == "multi" and not solo_checkpoint:
        raise ValueError("Multi resume needs frozen solo_checkpoint")
    if not (0 <= switch_success <= 1 and 0 <= sparse_switch_success <= 1):
        raise ValueError("Invalid stage thresholds")
    if n_gates != 2:
        raise ValueError("57D league observation requires n_gates=2")
    if (
        min(
            num_envs,
            batch_size,
            num_minibatches,
            num_updates_per_batch,
            unroll_length,
            eval_every_steps,
            num_eval_envs,
            max_episode_steps,
            snapshot_interval,
            final_eval_episodes,
            final_eval_batch_size,
        )
        < 1
        or not final_eval_seeds
    ):
        raise ValueError("Counts, horizons and seeds must be positive")
    if min(pretrain_max_steps, race_steps, multi_steps) < 1:
        raise ValueError("All stage budgets must be positive")
    if (batch_size * num_minibatches) % num_envs:
        raise ValueError("Sequence count must be divisible by num_envs")
    if not 0 <= solo_opponent_fraction <= 1 or sampling_exponent < 0 or league_capacity < 2:
        raise ValueError("Invalid league sampling settings")
    if (
        min(
            race_crash,
            competition_progress,
            ranking_reward,
            proximity_penalty,
            inter_collision_penalty,
            outcome_reward,
        )
        < 0
        or proximity_distance <= 0
    ):
        raise ValueError(
            "Competition coefficients must be nonnegative; proximity distance positive"
        )
    network = NetworkConfig(
        tuple(policy_layers),
        tuple(value_layers),
        activation,
        noise_scale,
        hidden_size,
        knob,
        knob_frequencies,
    )
    knob_cfg = eval_knob_cfg = None
    if knob != "none":
        if (end_stage == "multi" and multi_sim_to_real != "none") or (
            start_stage != "multi" and sim_to_real != "none"
        ):
            raise ValueError("Knob policies need sim_to_real and multi_sim_to_real none")
        knob_cfg = AggressivenessConfig(
            tilt_deg=tuple(aggr_tilt_deg),
            motor_penalty=tuple(aggr_motor_penalty),
            time_scale=tuple(aggr_time_scale),
            progress_speed=tuple(aggr_progress_speed),
            collision_scale=tuple(aggr_collision_scale),
            endpoint_prob=aggr_endpoint_prob,
            redraw_prob=aggr_redraw_prob,
            opponent_range=tuple(aggr_opponent_range),
        )
        eval_knob_cfg = replace(
            knob_cfg, redraw_prob=0.0, eval_levels=tuple(float(v) for v in aggr_eval_levels)
        )
    levels = eval_knob_cfg.eval_levels if eval_knob_cfg else ()
    factory = network.factory()
    nets = factory(network.observation_dim, 4)
    run_name = run_name or datetime.now().strftime("recurrent_%Y%m%d_%H%M%S")
    root = Path(output_root).expanduser().resolve() if output_root else RL_DIR / "outputs"
    run = root / run_name
    run.mkdir(parents=True, exist_ok=False)
    settings.update(run_name=run_name, output_root=str(root))
    # Pin both track definitions for stage changes, evaluation and reproducibility.
    import shutil

    for name, path in [
        ("solo_track.toml", solo_config or SOLO_DEFAULT_CONFIG),
        ("multi_track.toml", multi_config or MULTI_DEFAULT_CONFIG),
    ]:
        shutil.copy2(Path(path).expanduser(), run / name)
    settings.update(
        solo_config=str(run / "solo_track.toml"), multi_config=str(run / "multi_track.toml")
    )
    checkpoint.write_json(run / "settings.json", settings)
    import wandb

    wandb_run = wandb.run
    if wandb_project:
        wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=wandb_group,
            name=run_name,
            dir=str(run),
            config=settings,
        )
    loaded = checkpoint.load(start_params, network.metadata()) if start_params else None
    params = loaded["params"] if loaded else None
    if initial_std is not None:
        params = reset_policy_std(params, initial_std, noise_scale)
        print(f"[{start_stage}] Initial pre-tanh std reset to {initial_std:g}", flush=True)
    source_stage = loaded["stage"] if loaded else None
    if (
        start_stage == "multi"
        and not league_manifest
        and loaded
        and loaded["league"].get("entries")
    ):
        checkpoint.write_json(run / "resume_league.json", loaded["league"])
        league_manifest = str(run / "resume_league.json")
    stages = order[order.index(start_stage) : order.index(end_stage) + 1]
    stage_log = []
    offset = int(loaded["steps"]) if loaded else 0
    settings["resume_from_steps"] = offset
    checkpoint.write_json(run / "settings.json", settings)
    pool = None
    transitions = batch_size * num_minibatches * unroll_length
    updates = iteration_updates(num_updates_per_batch, num_minibatches)
    started = time.time()
    try:
        for stage in stages:
            dense = stage == "pretrain"
            if stage == "multi" and source_stage not in (None, "multi"):
                if opponent_input_ramp_iterations == 0:
                    # Solo never trained these weights: start at zero instead of random.
                    params = scale_opponent_inputs(params, 0.0)
            if stage == "multi" and params is not None and multi_initial_std is not None:
                params = reset_policy_std(params, multi_initial_std, noise_scale)
                print(
                    f"[multi] Initial pre-tanh std reset to {multi_initial_std:g}; "
                    "action means retained, std remains trainable",
                    flush=True,
                )
            reward = rewards.RewardConfig(
                gate=race_gate,
                lap=race_lap,
                time=pretrain_time if dense else race_time,
                ang_vel=race_ang_vel,
                crash=pretrain_crash if dense else race_crash,
                progress=pretrain_progress if dense else 0.0,
                path_lateral=pretrain_path_lateral,
                lap_bonus=race_lap_bonus,
                lap_ref=race_lap_ref,
                competition_progress=competition_progress,
                ranking=ranking_reward,
                proximity=proximity_penalty,
                proximity_distance=proximity_distance,
                inter_collision=inter_collision_penalty,
                outcome=outcome_reward,
            )
            profile = multi_sim_to_real if stage == "multi" else sim_to_real
            cfg = EnvConfig(
                max_episode_steps=max_episode_steps,
                hidden_size=hidden_size,
                reference_path=reference_path,
                action=ActionConfig(
                    roll_limit_deg,
                    pitch_limit_deg,
                    yaw_limit_deg,
                    thrust_min_fraction,
                    thrust_max_fraction,
                ),
                obs=ObsConfig(n_gates, knob_frequencies=knob_frequencies if knob_cfg else None),
                reward=reward,
                start=StartConfig(official_prob=1.0 if stage == "multi" else official_start_prob),
                sim_to_real=SimToRealConfig(
                    profile,
                    multi_sim_to_real_nominal_prob
                    if stage == "multi"
                    else sim_to_real_nominal_prob,
                    sim_to_real_inference_delay_ms,
                    boundary_margin_xy=(
                        sim_to_real_boundary_margin_x,
                        sim_to_real_boundary_margin_y,
                    ),
                    nominal_decay_steps=(
                        max(
                            1,
                            int(
                                {"pretrain": pretrain_max_steps, "race": race_steps}[stage]
                                * sim_to_real_nominal_decay_fraction
                                / num_envs
                            ),
                        )
                        if stage != "multi" and sim_to_real_nominal_decay_fraction
                        else 0
                    ),
                    nominal_final_prob=None if stage == "multi" else sim_to_real_nominal_final_prob,
                    gate_margin=sim_to_real_gate_margin if profile != "none" else 0.0,
                    weights_path=sim_to_real_weights_path,
                    min_height_m=sim_to_real_min_height_m,
                    max_tilt_deg=sim_to_real_max_tilt_deg,
                    takeoff_grace_s=sim_to_real_takeoff_grace_s,
                    motor_free_fraction=sim_to_real_motor_free_fraction,
                    motor_penalty=sim_to_real_motor_penalty,
                    warmup_steps=sim_to_real_warmup_steps,
                    gain_range=(sim_to_real_gain_min, sim_to_real_gain_max),
                    start_xy_half_width_m=sim_to_real_start_xy_half_width_m,
                ),
                multi_reward=competition if stage == "multi" else None,
                multi_downwash=stage == "multi" and multi_downwash,
                aggressiveness=knob_cfg,
            )
            eval_cfg = replace(
                cfg,
                aggressiveness=eval_knob_cfg,
                start=StartConfig(official_prob=1.0),
                sim_to_real=cfg.sim_to_real.for_evaluation(
                    nominal_prob=0.0 if stage == "multi" else None
                ),
            )
            if stage == "multi":
                solo = checkpoint.load(solo_checkpoint, network.metadata())
                pool = League(
                    solo_checkpoint,
                    network.metadata(),
                    solo["env"]["action"],
                    run / "league",
                    league_capacity,
                    max(solo_opponent_fraction, fixed_opponent_fraction)
                    if competition is not None
                    else solo_opponent_fraction,
                    sampling_exponent,
                    league_manifest,
                    weights_dir=league_weights,
                    fixed_fraction=fixed_opponent_fraction,
                    mix=league_mix,
                )
                env = MultiRaceEnv(
                    num_envs,
                    cfg,
                    pool,
                    nets,
                    settings["multi_config"],
                    device,
                    seed,
                    swap_starts,
                    snapshot_interval,
                    transitions,
                    deterministic_opponent=deterministic_opponent,
                )
                evaluation_env = MultiRaceEnv(
                    num_eval_envs,
                    eval_cfg,
                    pool,
                    nets,
                    settings["multi_config"],
                    device,
                    seed + 10000,
                    False,
                    full_race=competition is not None,
                )
            else:
                env = RaceEnv(num_envs, cfg, settings["solo_config"], device, seed)
                evaluation_env = RaceEnv(
                    num_eval_envs, eval_cfg, settings["solo_config"], device, seed + 10000
                )
            try:
                if stage == "multi":
                    env.step_offset = offset
                env_record = asdict(cfg)
                env_record["action"] = asdict(env.action_cfg)
                if loaded and loaded["env"]["action"] != env_record["action"]:
                    raise ValueError("Resume action mapping differs from checkpoint")
                if pool and env_record["action"] != pool.action:
                    raise ValueError("Solo and multi action mappings differ")
                checkpoint.write_json(
                    run / f"{stage}_config.json",
                    dict(
                        stage=stage,
                        env=env_record,
                        network=network.metadata(),
                        freq=50,
                        settings=settings,
                        config_path=settings["multi_config" if stage == "multi" else "solo_config"],
                    ),
                )
                latest = {}
                steps = {"pretrain": pretrain_max_steps, "race": race_steps, "multi": multi_steps}[
                    stage
                ]
                actor_lr = learning_rate if dense and params is None else policy_lr_after_switch
                freeze_iterations = 0 if params is None else critic_only_iterations
                opponent_schedule = None
                if stage == "multi":
                    if source_stage == "multi":
                        # Resume saved actor progress. Legacy Multi already uses full input.
                        saved = loaded["metadata"].get("opponent_input_schedule", {})
                        opponent_schedule = OpponentInputSchedule(
                            saved.get("ramp_iterations", 0),
                            freeze_iterations,
                            saved.get("actor_iterations", 0),
                        )
                    else:
                        opponent_schedule = OpponentInputSchedule(
                            opponent_input_ramp_iterations if competition is not None else 0,
                            freeze_iterations,
                        )
                    env.opponent_input_schedule = opponent_schedule
                schedule_options = dict(
                    freeze_policy_steps=freeze_iterations * updates,
                    warmup_steps=warmup_iterations * updates,
                    decay_steps=max(
                        (math.ceil(steps / transitions) - freeze_iterations - warmup_iterations)
                        * updates,
                        1,
                    ),
                    final_lr_factor=lr_decay_to,
                )

                def save_checkpoint(label: str, current: Any, step: int) -> Path:
                    path = run / "checkpoints" / f"{stage}_{label}.pkl"
                    checkpoint.save(
                        current,
                        path,
                        network=network.metadata(),
                        env=env_record,
                        stage=stage,
                        steps=offset + step,
                        league=pool.metadata() if pool else None,
                        metadata=dict(
                            seed=seed,
                            run_id=run_name,
                            evaluation=latest.get("evaluation"),
                            settings=settings,
                            **(
                                dict(
                                    opponent_input_schedule=opponent_schedule.record(
                                        step // transitions
                                    )
                                )
                                if opponent_schedule is not None
                                else {}
                            ),
                        ),
                    )
                    return path

                def keep(step: int, _make: Any, current: Any) -> None:
                    latest.update(params=current, step=step)
                    path = save_checkpoint("latest", current, step)
                    if checkpoint_every_iterations and step > 0:
                        # Both files have identical content; avoid a second device download.
                        numbered = path.with_name(f"{stage}_step_{step:012d}.pkl")
                        temporary = numbered.with_suffix(".tmp")
                        shutil.copy2(path, temporary)
                        temporary.replace(numbered)

                def progress(step: int, metrics: dict) -> None:
                    values = {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}
                    if cfg.sim_to_real.preset != "none":
                        duration = cfg.sim_to_real.nominal_decay_steps * num_envs
                        values["train/nominal_sampling_prob"] = (
                            cfg.sim_to_real.nominal_final_prob
                            + (cfg.sim_to_real.nominal_prob - cfg.sim_to_real.nominal_final_prob)
                            * max(0.0, 1.0 - step / duration)
                            if duration
                            else cfg.sim_to_real.nominal_prob
                        )
                    if "eval/episode_success" in values:
                        values.update(eval_summary(values, levels))
                        latest["evaluation"] = dict(values)
                    opt_step = (step // transitions) * updates
                    values.update(
                        stage=float(order.index(stage)),
                        lr_policy=lr_at_step(
                            actor_lr,
                            opt_step,
                            freeze_steps=schedule_options["freeze_policy_steps"],
                            warmup_steps=schedule_options["warmup_steps"],
                            decay_steps=schedule_options["decay_steps"],
                            final_lr_factor=lr_decay_to,
                        ),
                        lr_value=lr_at_step(
                            learning_rate,
                            opt_step,
                            warmup_steps=schedule_options["warmup_steps"],
                            decay_steps=schedule_options["decay_steps"],
                            final_lr_factor=lr_decay_to,
                        ),
                    )
                    if opponent_schedule is not None:
                        values["opponent_input_gain"] = opponent_schedule.record(
                            step // transitions
                        )["gain"]
                    record = dict(
                        stage=stage,
                        step=offset + step,
                        wall_seconds=time.time() - started,
                        metrics=values,
                    )
                    with (run / "metrics.jsonl").open("a") as out:
                        out.write(json.dumps(record, allow_nan=False) + "\n")
                    if wandb_run is not None:
                        wandb_run.log(values, step=offset + step)
                    if "eval/episode_success" in values:
                        lap = values["eval/lap_time"]
                        lap_text = f"{lap:.2f}s" if values["eval/success_rate"] > 0 else "--"
                        print(
                            f"[{stage} eval] step {offset + step:,} | "
                            f"success {values['eval/success_rate']:.1%} | "
                            f"gates {values.get('eval/episode_gates', 0):.2f} | "
                            f"crash {values.get('eval/episode_crashed', 0):.1%} | "
                            f"lap {lap_text} | {(time.time() - started) / 60:.1f} min"
                            + "".join(
                                f" | a{v:g}: {values[f'eval/a{v:g}/success_rate']:.0%} "
                                f"{values[f'eval/a{v:g}/lap_time']:.2f}s "
                                f"{values[f'eval/a{v:g}/mean_speed']:.2f}m/s"
                                for v in levels
                            ),
                            flush=True,
                        )
                    threshold = switch_success if dense else sparse_switch_success
                    if (
                        stage != "multi"
                        and (stage != end_stage or stop_on_success)
                        and step > 0
                        and values.get("eval/success_rate", -1) >= threshold
                    ):
                        raise _SwitchReward

                print(
                    f"[{stage} start] budget {steps:,} transitions | "
                    f"{num_envs:,} worlds | {transitions:,} transitions/iteration | "
                    f"intermediate eval {'on' if stage != 'multi' or intermediate_eval else 'off'}",
                    flush=True,
                )
                kwargs = {}
                if opponent_schedule is not None:
                    kwargs["opponent_input_schedule"] = opponent_schedule
                if params is not None:
                    kwargs.update(restore_params=params, restore_value_fn=not reset_critic)
                if params is not None or warmup_iterations or lr_decay_to != 1:
                    kwargs["optimizer_override"] = separate_lr(
                        actor_lr, learning_rate, max_grad_norm=max_grad_norm, **schedule_options
                    )
                switched = False
                try:
                    _, params, _ = ppo.train(
                        environment=env,
                        num_timesteps=steps,
                        wrap_env=False,
                        max_devices_per_host=1,
                        num_envs=num_envs,
                        episode_length=max_episode_steps,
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
                        network_factory=factory,
                        seed=seed,
                        eval_env=evaluation_env,
                        num_evals=max(steps // eval_every_steps, 1) + 1,
                        iterations_per_epoch=(
                            checkpoint_every_iterations
                            or (snapshot_interval if stage == "multi" else None)
                        ),
                        eval_every_steps=eval_every_steps if stage == "multi" else None,
                        deterministic_eval=True,
                        run_evals=stage != "multi" or intermediate_eval,
                        log_training_metrics=True,
                        progress_fn=progress,
                        policy_params_fn=keep,
                        **kwargs,
                    )
                except _SwitchReward:
                    switched = True
                    params = latest["params"]
                end = latest["step"]
                path = save_checkpoint("final", params, end)
                stage_log.append(
                    dict(
                        stage=stage,
                        steps=end,
                        switched_on_success=switched,
                        checkpoint=str(path),
                        reason="threshold_reached"
                        if switched
                        else (
                            "budget_complete"
                            if stage == "multi" or (stage == end_stage and not stop_on_success)
                            else "success_threshold_not_reached"
                        ),
                    )
                )
                offset += end
                source_stage = stage
                checkpoint.write_json(run / "stages.json", stage_log)
                if wandb_run is not None and wandb_project and upload_checkpoint:
                    artifact = wandb.Artifact(f"final-{wandb_run.id}", type="model")
                    for file in (
                        path,
                        run / f"{stage}_config.json",
                        run / "settings.json",
                        run / "stages.json",
                        run / "solo_track.toml",
                        run / "multi_track.toml",
                    ):
                        artifact.add_file(str(file))
                    wandb_run.log_artifact(artifact)
                    wandb_run.summary.update({"checkpoint": str(path), "checkpoint_uploaded": True})
                print(
                    f"[{stage} end] stage steps {end:,} | total steps {offset:,} | "
                    f"{stage_log[-1]['reason']} | checkpoint {path}",
                    flush=True,
                )
                if stage == "race" and switched:
                    solo_checkpoint = str(path)
                if stage != "multi" and not switched:
                    break
            finally:
                env.close()
                evaluation_env.close()
        if stage_log:
            from .evaluation import evaluate

            report = evaluate(
                str(run),
                stage=stage_log[-1]["stage"],
                episodes=final_eval_episodes,
                seeds=tuple(final_eval_seeds),
                batch_size=final_eval_batch_size,
                device=device,
                opponents=final_eval_opponents,
                sim_to_real_nominal_prob=0.0 if stage_log[-1]["stage"] == "multi" else None,
                levels=levels,
            )
            if stage_log[-1]["stage"] == "race" and sim_to_real != "none":
                for name, profile, probability in [
                    ("nominal", "none", 0.0),
                    ("perturbed", sim_to_real, 0.0),
                ]:
                    evaluate(
                        str(run),
                        stage="race",
                        episodes=final_eval_episodes,
                        seeds=tuple(final_eval_seeds),
                        batch_size=final_eval_batch_size,
                        device=device,
                        report_name=name,
                        sim_to_real=profile,
                        sim_to_real_nominal_prob=probability,
                    )
            if wandb_run is not None:
                values = {f"final/{k}": v for k, v in report.items() if isinstance(v, (float, int))}
                for level, entry in report.get("per_level", {}).items():
                    values.update(
                        {
                            f"final/a{float(level):g}/{k}": v
                            for k, v in entry.items()
                            if isinstance(v, (float, int))
                        }
                    )
                wandb_run.log(values, step=offset)
                wandb_run.summary.update(
                    dict(
                        stage_complete=stage_log[-1]["stage"] == end_stage,
                        failure_reason=stage_log[-1]["reason"],
                    )
                )
    finally:
        checkpoint.write_json(run / "stages.json", stage_log)
        if wandb_run is not None and wandb_project:
            wandb_run.finish(exit_code=bool(sys.exc_info()[0]))
    return str(run)


@wraps(_train)
def train(*args: Any, **kwargs: Any) -> str:
    """Resolve explicitly supplied options before applying training defaults."""
    supplied = dict(inspect.signature(_train).bind(*args, **kwargs).arguments)
    config_file = supplied.pop("config_file", None)
    if config_file:
        import yaml

        configured = yaml.safe_load(Path(config_file).read_text())
        if not isinstance(configured, dict) or set(configured) - set(
            inspect.signature(_train).parameters
        ):
            raise ValueError("Unknown train keys in config_file")
        if "config_file" in configured:
            raise ValueError("Nested configuration files are unsupported")
        return train(**{**configured, **supplied})
    source = supplied.pop("finetune_source", None)
    if source:
        profiles = supplied.pop("finetune_profiles", "all")
        dry_run = supplied.pop("finetune_dry_run", False)
        options = _finetune_options(source, supplied)
        from .export import export

        def train_variant(selected: dict) -> str:
            result = train(**selected)
            export(result, stage="race")
            return result

        return run_profiles(options, train_variant, profiles=profiles, dry_run=dry_run)
    return _train(**supplied)


# Fire inserts omitted positional defaults before calling a function. Expose flags
# as keyword-only so source/YAML inheritance sees only options the user supplied.
train.__signature__ = inspect.signature(_train).replace(
    parameters=[
        p.replace(kind=inspect.Parameter.KEYWORD_ONLY)
        for p in inspect.signature(_train).parameters.values()
    ]
)


if __name__ == "__main__":
    fire.Fire(train)
