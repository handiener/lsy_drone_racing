"""Reproducible recurrent evaluation; official full-race rules are the multi default.

Knob policies are evaluated separately at every level in ``levels`` with the same seeds; the
top-level numbers then belong to the most aggressive level and ``per_level`` holds all levels.
Multi reports add ``per_kind``: results against each kind of opponent (pd, solo, ippo, history),
whose own knobs are drawn uniformly from ``opponent_range``.
"""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import fire
import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint
from .env_wrapper.actions import ActionConfig
from .env_wrapper.aggressiveness import AggressivenessConfig
from .env_wrapper.env import EnvConfig, RaceEnv
from .env_wrapper.multi import MultiRaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.rewards import MultiRewardConfig, RewardConfig
from .env_wrapper.sim_to_real_wrapper import SimToRealConfig
from .env_wrapper.starts import StartConfig
from .league import League
from .network import make_inference_fn, network_from_metadata
from .recurrent import episode_batch


def ranking_score(
    success_rate: float, lap_time: float | None, minimum_success: float = 0.5
) -> float:
    """Rank successful racers by time, applying a penalty below the success threshold."""
    return (
        lap_time
        if success_rate >= minimum_success and lap_time is not None
        else 100 + 100 * max(minimum_success - success_rate, 0.0)
    )


def race_summary(rows: list[dict]) -> dict:
    """Completion, time, failures and, for races, the outcome rates of a group of episodes."""
    times = [r["lap_time"] for r in rows if r["success"] > 0]
    speed, steps = (
        ("speed_sum", "active_steps") if "win" in rows[0] else ("a0_speed_sum", "a0_steps")
    )
    summary = dict(
        success_rate=float(np.mean([r["success"] for r in rows])),
        mean_success_time=float(np.mean(times)) if times else None,
        crash_rate=float(np.mean([r["crashed"] for r in rows])),
        tilt_failure_rate=float(np.mean([r["tilt_failure"] for r in rows])),
        mean_speed=float(sum(r[speed] for r in rows) / sum(r[steps] for r in rows)),
    )
    if "win" in rows[0]:
        for key in ("win", "loss", "draw", "collision", "opponent_finished", "opponent_crashed"):
            summary[f"{key}_rate"] = float(np.mean([r[key] for r in rows]))
    return summary


def config_from_record(record: dict) -> EnvConfig:
    """Restore the saved problem, preserving nominal evaluation for legacy checkpoints."""
    return EnvConfig(
        max_episode_steps=record["max_episode_steps"],
        hidden_size=record["hidden_size"],
        reference_path=record.get("reference_path", "hermite"),
        action=ActionConfig(**record["action"]),
        obs=ObsConfig(**record["obs"]),
        reward=RewardConfig(**record["reward"]),
        start=StartConfig(official_prob=1.0),
        # Old checkpoints predate the wrapper: preserve their evaluation problem.
        sim_to_real=SimToRealConfig.from_record(record.get("sim_to_real")),
        multi_reward=MultiRewardConfig(**record["multi_reward"])
        if record.get("multi_reward")
        else None,
        multi_downwash=record.get("multi_downwash", True),
        aggressiveness=AggressivenessConfig(
            **{
                k: tuple(v) if isinstance(v, list) else v
                for k, v in record["aggressiveness"].items()
            }
        )
        if record.get("aggressiveness")
        else None,
    )


def evaluate(
    run_dir: str,
    stage: str = "multi",
    episodes: int = 128,
    seeds: tuple[int, ...] = (410000, 420000, 430000),
    batch_size: int = 32,
    device: str = "gpu",
    report_name: str = "final",
    official: bool = True,
    sim_to_real: str | None = None,
    sim_to_real_nominal_prob: float | None = None,
    checkpoint_label: str = "final",
    opponents: str = "all",
    multi_downwash: bool | None = None,
    track_config: str | None = None,
    levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    opponent_range: tuple[float, float] | None = None,
) -> dict:
    """Evaluate a selected checkpoint with its saved profile or an explicit override."""
    if min(episodes, batch_size) < 1 or not seeds:
        raise ValueError("Positive episodes/batch and seeds required")
    if opponents not in {"all", "fixed"}:
        raise ValueError("opponents must be all or fixed")
    if Path(report_name).name != report_name or report_name in {".", "..", ""}:
        raise ValueError("Invalid report name")
    run = Path(run_dir).expanduser().resolve()
    if Path(checkpoint_label).name != checkpoint_label or checkpoint_label in {".", "..", ""}:
        raise ValueError("Invalid checkpoint label")
    path = run / "checkpoints" / f"{stage}_{checkpoint_label}.pkl"
    model = checkpoint.load(path)
    record = json.loads((run / f"{stage}_config.json").read_text())
    cfg = config_from_record(model["env"])
    saved_profile = cfg.sim_to_real
    cfg = replace(
        cfg,
        sim_to_real=saved_profile.for_evaluation(sim_to_real, sim_to_real_nominal_prob),
        multi_downwash=cfg.multi_downwash if multi_downwash is None else multi_downwash,
    )
    architecture = network_from_metadata(model["network"])
    nets = architecture.factory()(architecture.observation_dim, 4)
    params = jax.tree.map(jnp.asarray, checkpoint.inference_params(model))
    policy = make_inference_fn(nets)(params, deterministic=True)
    local_track = run / ("multi_track.toml" if stage == "multi" else "solo_track.toml")
    track_path = track_config or (
        str(local_track) if local_track.exists() else record.get("config_path")
    )
    count = min(batch_size, episodes)
    rows = []
    pool = None
    if stage == "multi":
        entries = model["league"]["entries"]
        # Read existing metadata only; evaluation does not mutate training pool files.
        directory = run / f"{report_name}_opponents"
        manifest = directory / "source.json"
        checkpoint.write_json(manifest, model["league"])
        pool = League(
            entries[0]["checkpoint"],
            model["network"],
            model["env"]["action"],
            directory,
            model["league"]["capacity"],
            model["league"]["solo_fraction"],
            model["league"]["exponent"],
            str(manifest),
            fixed_fraction=model["league"].get("fixed_fraction", 0.25),
        )
    opponent_indices = (
        [i for i, e in enumerate(pool.entries) if opponents == "all" or e.get("fixed", i == 0)]
        if pool
        else [None]
    )
    knob_cfg = cfg.aggressiveness
    if knob_cfg is not None and (not levels or any(not 0 <= v <= 1 for v in levels)):
        raise ValueError("levels must be nonempty values in [0, 1]")
    level_list = [None] if knob_cfg is None else [float(v) for v in levels]
    for level in level_list:
        level_cfg = (
            cfg
            if level is None
            else replace(
                cfg,
                aggressiveness=replace(
                    knob_cfg,
                    eval_levels=(level,),
                    redraw_prob=0.0,
                    opponent_range=tuple(opponent_range or knob_cfg.opponent_range),
                ),
            )
        )
        env = (
            MultiRaceEnv(
                count, level_cfg, pool, nets, track_path, device, 1, True, full_race=official
            )
            if pool
            else RaceEnv(count, level_cfg, track_path, device, 1)
        )
        try:
            # The scalar opponent index varies at runtime; geometry, banks and executable
            # are reused.
            batch = jax.jit(
                lambda key, opponent: episode_batch(
                    env, policy, params, key, count, cfg.max_episode_steps, fixed_opponent=opponent
                )
            )
            for opponent in opponent_indices:
                for seed in seeds:
                    for offset in range(0, episodes, count):
                        key = jax.random.fold_in(jax.random.PRNGKey(int(seed)), offset // count)
                        index = jnp.asarray(opponent, jnp.int32) if pool else None
                        result = jax.device_get(batch(key, index))
                        for i in range(min(count, episodes - offset)):
                            if not result["seen"][i]:
                                raise RuntimeError("Episode failed to reach a terminal/time limit")
                            rows.append(
                                dict(
                                    level=level,
                                    seed=int(seed),
                                    episode=offset + i,
                                    opponent=opponent,
                                    opponent_fixed=bool(
                                        pool.entries[opponent].get("fixed", opponent == 0)
                                    )
                                    if pool
                                    else True,
                                    opponent_kind=pool.entries[opponent]["kind"] if pool else None,
                                    opponent_solo=bool(pool.entries[opponent]["solo"])
                                    if pool
                                    else True,
                                    **{
                                        k: float(v[i])
                                        for k, v in result.items()
                                        if k not in {"seen", "opponent_solo"}
                                    },
                                )
                            )
        finally:
            env.close()
    per_level = {}
    if knob_cfg is not None:
        for level in level_list:
            per_level[str(level)] = race_summary([r for r in rows if r["level"] == level])
        rows_top = [r for r in rows if r["level"] == max(level_list)]
    else:
        rows_top = rows
    rate = float(np.mean([r["success"] for r in rows_top]))
    times = [r["lap_time"] for r in rows_top if r["success"] > 0]
    report = dict(
        stage=stage,
        report_name=report_name,
        episodes=len(rows),
        seeds=list(seeds),
        rules="official_full_race"
        if stage == "multi" and official
        else (
            "learner_terminal_training" if cfg.multi_reward is not None else "first_event_training"
        )
        if pool
        else "solo",
        success_rate=rate,
        completion_rate=rate,
        mean_success_time=float(np.mean(times)) if times else None,
        mean_gates=float(np.mean([r["gates"] for r in rows_top])),
        crash_rate=float(np.mean([r["crashed"] for r in rows_top])),
        checkpoint=str(path),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        sim_to_real=asdict(cfg.sim_to_real),
        opponent_selection=opponents,
    )
    if per_level:
        report.update(levels=level_list, per_level=per_level)
        if pool:
            report["per_kind"] = {
                kind: {
                    str(level): race_summary(
                        [r for r in rows if r["opponent_kind"] == kind and r["level"] == level]
                    )
                    for level in level_list
                }
                for kind in sorted({r["opponent_kind"] for r in rows})
            }
    report["leaderboard_score"] = ranking_score(rate, report["mean_success_time"])
    report["balanced_score"] = ranking_score(rate, report["mean_success_time"], 0.8)
    if pool:
        report["multi_downwash"] = cfg.multi_downwash
        for key in ["win", "loss", "draw", "collision", "unresolved"]:
            report[f"{key}_rate"] = float(np.mean([r[key] for r in rows]))
        for label in ["frozen_solo", "fixed", "historical"]:
            group = [
                r
                for r in rows
                if (
                    r["opponent"] == 0
                    if label == "frozen_solo"
                    else r["opponent_fixed"]
                    if label == "fixed"
                    else not r["opponent_fixed"]
                )
            ]
            report[f"win_rate_vs_{label}"] = (
                float(np.mean([r["win"] for r in group])) if group else None
            )
            times = [r["lap_time"] for r in group if r["success"] > 0]
            report[f"mean_success_time_vs_{label}"] = float(np.mean(times)) if times else None
            for metric, key in [("completion_rate", "success"), ("collision_rate", "collision")]:
                report[f"{metric}_vs_{label}"] = (
                    float(np.mean([r[key] for r in group])) if group else None
                )
        # Compare sweeps against their common fixed league, not their varying weak histories.
        complete = report["completion_rate_vs_fixed"]
        win = report["win_rate_vs_fixed"]
        collision = report["collision_rate_vs_fixed"]
        if complete is not None:
            report["competitive_score"] = competition_score(
                complete,
                win,
                collision,
                report["mean_success_time_vs_fixed"],
                cfg.max_episode_steps / 50,
            )
    checkpoint.write_json(run / f"{report_name}_evaluation.json", report)
    checkpoint.write_json(run / f"{report_name}_episodes.json", rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def competition_score(
    completion: float, win: float, collision: float, lap_time: float | None, deadline: float = 25.0
) -> float:
    """Qualify at 80% completion, then compare fixed-league wins, collisions and speed."""
    if completion < 0.8:
        return 1000 + 100 * (1 - completion) + 25 * (1 - win) + 10 * collision
    return 100 * (1 - win) + 10 * collision + (lap_time / deadline if lap_time else 1.0)


if __name__ == "__main__":
    fire.Fire(evaluate)
