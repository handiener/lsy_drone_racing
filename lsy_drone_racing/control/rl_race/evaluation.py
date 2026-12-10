"""Independent final evaluation per aggressiveness level: first episode per world, no best pick.

Each level in ``levels`` is evaluated with the same seeds. The top-level success rate, lap time
and scores belong to the most aggressive level (the race setting); ``lap_time_spread`` (slowest
minus fastest level) and ``speed_spread`` show whether the policy actually uses the knob.
"""

import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import fire
import jax
import jax.numpy as jnp
import numpy as np

from .controller import policy_mean_action
from .env_wrapper.actions import ActionConfig
from .env_wrapper.aggressiveness import AggressivenessConfig
from .env_wrapper.env import EnvConfig, RaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.rewards import RewardConfig
from .env_wrapper.sim_to_real_wrapper import SimToRealConfig
from .env_wrapper.starts import StartConfig
from .export import policy_arrays


def ranking_score(
    success_rate: float, lap_time: float | None, minimum_success: float = 0.5
) -> float:
    """Minimize time among eligible models; penalize ineligible or zero-success models."""
    if success_rate >= minimum_success and lap_time is not None:
        return float(lap_time)
    return 100.0 + 100.0 * max(minimum_success - success_rate, 0.0)


def flat_metrics(report: dict) -> dict[str, float]:
    """Numeric report entries as W&B keys ``final/...`` and ``final/a{level}/...``."""
    values = {f"final/{k}": v for k, v in report.items() if isinstance(v, (int, float))}
    for level, entry in report["per_level"].items():
        values.update(
            {
                f"final/a{float(level):g}/{k}": v
                for k, v in entry.items()
                if isinstance(v, (int, float))
            }
        )
    return values


def evaluate(
    run_dir: str,
    stage: str = "race",
    episodes: int = 1024,
    seeds: tuple[int, ...] = (100000, 200000, 300000),
    batch_size: int = 256,
    device: str = "gpu",
    report_name: str = "final",
    sim_to_real: str | None = None,
    checkpoint: str = "final",
    track_config: str | None = None,
    levels: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> dict:
    """Evaluate `episodes` official-start episodes per seed and level; write JSON and rows."""
    if episodes < 1 or batch_size < 1 or not seeds or not levels:
        raise ValueError("Positive episode count, batch size, nonempty seeds and levels required")
    if not report_name or Path(report_name).name != report_name or report_name in {".", ".."}:
        raise ValueError("report_name must be a simple filename prefix")
    if not checkpoint or Path(checkpoint).name != checkpoint or checkpoint in {".", ".."}:
        raise ValueError("checkpoint must be a simple checkpoint suffix")
    run = Path(run_dir).resolve()
    config = json.loads((run / f"{stage}_config.json").read_text())
    c = config["env"]
    knob_cfg = AggressivenessConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in c["aggressiveness"].items()}
    )
    cfg = EnvConfig(
        sim_to_real=SimToRealConfig.from_record(c.get("sim_to_real")).for_evaluation(
            sim_to_real, nominal_prob=0.0 if sim_to_real is not None else None
        ),
        max_episode_steps=c["max_episode_steps"],
        action=ActionConfig(**c["action"]),
        obs=ObsConfig(**c["obs"]),
        reward=RewardConfig(**c["reward"]),
        start=StartConfig(official_prob=1.0),
        reference_path=c.get("reference_path", "hermite"),
        aggressiveness=knob_cfg,
    )
    arrays = jax.tree.map(
        jnp.asarray,
        policy_arrays(
            pickle.loads((run / "checkpoints" / f"{stage}_{checkpoint}.pkl").read_bytes())
        ),
    )
    count = min(batch_size, episodes)
    saved_track = run / "track.toml"
    selected_track = track_config or (str(saved_track) if saved_track.is_file() else None)
    activation, knob_size = config["network"]["activation"], cfg.obs.knob_size
    rows = []
    for level in levels:
        level_cfg = replace(cfg, aggressiveness=replace(knob_cfg, eval_levels=(float(level),)))
        env = RaceEnv(count, level_cfg, config_path=selected_track, device=device)

        @jax.jit
        def batch(key: jax.Array, env: RaceEnv = env) -> tuple:
            state = env.reset(jax.random.split(key, count))
            zeros = jnp.zeros(count)
            initial = (state, jnp.zeros(count, bool), zeros, zeros, zeros, zeros, zeros, zeros)

            def step(carry: Any, _: Any) -> tuple:
                state, seen, success, times, gates, tilt, speed, steps = carry
                action = policy_mean_action(arrays, state.obs, activation, knob_size)
                state = env.step(state, action)
                m, live = state.metrics, ~seen
                first = live & (state.done > 0)
                success = jnp.where(first, m["success"], success)
                times = jnp.where(first, state.info["steps"] / env.freq, times)
                tilt = jnp.where(first, m["tilt_failure"], tilt)
                gates = gates + jnp.where(live, m["gates"], 0)
                speed = speed + jnp.where(live, m["a0_speed_sum"], 0)
                steps = steps + live
                return (state, seen | first, success, times, gates, tilt, speed, steps), None

            (_, *values), _ = jax.lax.scan(step, initial, None, length=cfg.max_episode_steps)
            return values

        for seed in seeds:
            for offset in range(0, episodes, count):
                key = jax.random.fold_in(jax.random.PRNGKey(int(seed)), offset // count)
                seen, success, times, gates, tilt, speed, steps = map(np.asarray, batch(key))
                n = min(count, episodes - offset)
                if not seen[:n].all():
                    raise RuntimeError("Final evaluation failed to finish all first episodes")
                rows.extend(
                    dict(
                        level=float(level),
                        seed=int(seed),
                        episode=offset + i,
                        success=bool(success[i]),
                        time=float(times[i]),
                        gates=float(gates[i]),
                        tilt_failure=bool(tilt[i]),
                        mean_speed=float(speed[i] / max(steps[i], 1)),
                    )
                    for i in range(n)
                )

    def summary(selected: list[dict]) -> dict:
        times = [r["time"] for r in selected if r["success"]]
        return dict(
            success_rate=sum(r["success"] for r in selected) / len(selected),
            mean_success_time=float(np.mean(times)) if times else None,
            std_success_time=float(np.std(times)) if times else None,
            mean_gates=float(np.mean([r["gates"] for r in selected])),
            tilt_failure_rate=float(np.mean([r["tilt_failure"] for r in selected])),
            mean_speed=float(np.mean([r["mean_speed"] for r in selected])),
            per_seed={
                str(s): float(np.mean([r["success"] for r in selected if r["seed"] == s]))
                for s in seeds
            },
        )

    per_level = {
        str(float(v)): summary([r for r in rows if r["level"] == float(v)]) for v in levels
    }
    fastest = per_level[str(float(max(levels)))]
    lap_times = [v["mean_success_time"] for v in per_level.values()]
    speeds = [v["mean_speed"] for v in per_level.values()]
    report = dict(
        stage=stage,
        sim_to_real=asdict(cfg.sim_to_real),
        report_name=report_name,
        batch_size=count,
        episodes=len(rows),
        episodes_per_seed=episodes,
        seeds=list(seeds),
        levels=[float(v) for v in levels],
        **{k: fastest[k] for k in ("success_rate", "mean_success_time", "std_success_time")},
        mean_gates=fastest["mean_gates"],
        lap_time_spread=(
            max(lap_times) - min(lap_times) if None not in lap_times and len(levels) > 1 else None
        ),
        speed_spread=max(speeds) - min(speeds),
        per_level=per_level,
        checkpoint=str(run / "checkpoints" / f"{stage}_{checkpoint}.pkl"),
    )
    # Match the local official evaluator's >=50% eligibility; keep reliability visible separately.
    rate = report["success_rate"]
    lap = report["mean_success_time"]
    report["leaderboard_score"] = ranking_score(rate, lap)
    report["balanced_score"] = ranking_score(rate, lap, 0.8)
    (run / f"{report_name}_evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (run / f"{report_name}_episodes.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    fire.Fire(evaluate)
