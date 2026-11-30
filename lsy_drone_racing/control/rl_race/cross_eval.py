"""Evaluate trained runs under the real-drone thrust model across battery charge and pack gain.

Every run is evaluated in the same environment, regardless of how it was trained: official
starts, the firmware motor chain of ``env_wrapper/thrust_curve.py``, and fixed per-world
conditions (pack gain, battery rest voltage, sag). All conditions share one compiled batch: each
condition gets ``episodes`` worlds per seed, and only each world's first episode counts.

Per condition it reports the success rate, the crash rate (crash includes leaving the arena),
the mean time of successful episodes, the mean number of gates passed and how far the drone
swings out along x (p95 and max of each episode's largest x, and the margin to the arena wall).

Usage:
    SCIPY_ARRAY_API=1 python -m lsy_drone_racing.control.rl_race.cross_eval \
        --runs=lsy_drone_racing/control/rl_race/outputs/sweeps/874knydj/runs \
        --out=lsy_drone_racing/control/rl_race/outputs/cross_eval/874knydj
"""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import fire
import jax
import jax.numpy as jnp
import numpy as np

from .controller import policy_mean_action
from .env_wrapper.actions import ActionConfig
from .env_wrapper.env import EnvConfig, RaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.rewards import RewardConfig
from .env_wrapper.starts import StartConfig
from .env_wrapper.thrust_curve import ThrustCurveConfig
from .export import policy_arrays

SAG = 0.7  # V, median battery sag at full load measured on 24 Nov
# (name, pack gain, rest voltage, sag). "ideal" is close to the unchanged sim (full thrust, no
# battery limit) but runs through the same firmware chain (collective cap) as the others.
CONDITIONS: tuple[tuple[str, float, float, float], ...] = (
    ("ideal", 1.0, 4.2, 0.0),
    *(
        (f"g{gain:.2f}_v{volt:.2f}", gain, volt, SAG)
        for gain in (0.88, 0.94, 1.0)
        for volt in (3.65, 3.85, 4.05)
    ),
)


def describe(config: dict[str, Any]) -> tuple[str, int]:
    """Training variant (baseline / real / real_batt) and seed of a run's stage config."""
    env = config["env"]
    tc = env.get("thrust_curve") or {}
    if not tc.get("enabled", False):
        variant = "baseline"
    else:
        variant = "real_batt" if env["obs"].get("battery", False) else "real"
    return variant, int(config["settings"].get("seed", 0))


def eval_config(config: dict[str, Any]) -> EnvConfig:
    """The run's own problem (obs, action, reward, bounds) with the real-thrust model on."""
    c = config["env"]
    return EnvConfig(
        max_episode_steps=c["max_episode_steps"],
        track_bounds=c.get("track_bounds", False),
        action=ActionConfig(**c["action"]),
        obs=ObsConfig(**c["obs"]),
        reward=RewardConfig(**c["reward"]),
        start=StartConfig(official_prob=1.0),
        thrust_curve=ThrustCurveConfig(enabled=True, obs_noise_v=0.0),
    )


def condition_values(
    conditions: tuple[tuple[str, float, float, float], ...], per: int
) -> dict[str, jax.Array]:
    """Per-world thrust parameters: ``per`` consecutive worlds per condition."""
    gain, volt, sag = (np.repeat([c[i] for c in conditions], per) for i in (1, 2, 3))
    return {
        "tc_gain": jnp.asarray(gain, jnp.float32),
        "tc_v_rest": jnp.asarray(volt, jnp.float32),
        "tc_sag": jnp.asarray(sag, jnp.float32),
        "v_measured": jnp.asarray(volt, jnp.float32),  # what the drone reads before arming
    }


def evaluate_run(
    run_dir: str | Path,
    conditions: tuple[tuple[str, float, float, float], ...] = CONDITIONS,
    episodes: int = 128,
    seeds: tuple[int, ...] = (710000, 720000),
    stage: str = "race",
    device: str = "gpu",
    checkpoint: str = "final",
) -> list[dict[str, Any]]:
    """Return one result row per condition for a run's checkpoint (``final`` or ``latest``)."""
    run = Path(run_dir).resolve()
    config = json.loads((run / f"{stage}_config.json").read_text())
    cfg = eval_config(config)
    arrays = jax.tree.map(
        jnp.asarray,
        policy_arrays(
            pickle.loads((run / "checkpoints" / f"{stage}_{checkpoint}.pkl").read_bytes())
        ),
    )
    activation = config["network"]["activation"]
    count = len(conditions) * episodes
    env = RaceEnv(count, cfg, config_path=config.get("config_path"), device=device)
    values = condition_values(conditions, episodes)

    @jax.jit
    def batch(key: jax.Array) -> tuple[jax.Array, ...]:
        state = env.with_thrust_values(env.reset(jax.random.split(key, count)), values)
        zeros = jnp.zeros(count)
        initial = (state, jnp.zeros(count, bool), zeros, zeros, zeros, zeros, zeros - 10.0)

        def step(carry: tuple, _: Any) -> tuple:
            state, seen, success, crashed, times, gates, max_x = carry
            x = state.pipeline_state.sim_data.states.pos[:, 0, 0]
            max_x = jnp.where(seen, max_x, jnp.maximum(max_x, x))
            action = policy_mean_action(arrays, state.obs, activation)
            state = env.step(state, action)
            first = (~seen) & (state.done > 0)
            success = jnp.where(first, state.metrics["success"], success)
            crashed = jnp.where(first, state.metrics["crashed"], crashed)
            times = jnp.where(first, state.info["steps"] / env.freq, times)
            gates = gates + jnp.where(~seen, state.metrics["gates"], 0)
            return (state, seen | first, success, crashed, times, gates, max_x), None

        (_, seen, success, crashed, times, gates, max_x), _ = jax.lax.scan(
            step, initial, None, length=cfg.max_episode_steps
        )
        return seen, success, crashed, times, gates, max_x

    episodes_by_condition: dict[str, list[tuple]] = {c[0]: [] for c in conditions}
    for seed in seeds:
        out = [np.asarray(a) for a in batch(jax.random.PRNGKey(int(seed)))]
        if not out[0].all():
            raise RuntimeError(f"{run.name}: not every world finished its first episode")
        for index, condition in enumerate(conditions):
            rows = slice(index * episodes, (index + 1) * episodes)
            episodes_by_condition[condition[0]].extend(zip(*(a[rows] for a in out[1:])))

    x_limit = _x_limit(config)
    variant, seed = describe(config)
    results = []
    for name, gain, volt, sag in conditions:
        success, crashed, times, gates, max_x = map(np.asarray, zip(*episodes_by_condition[name]))
        ok = success > 0
        results.append(
            {
                "run": run.name,
                "variant": variant,
                "seed": seed,
                "condition": name,
                "gain": gain,
                "v_rest": volt,
                "sag": sag,
                "episodes": int(len(success)),
                "success_rate": float(ok.mean()),
                "crash_rate": float((crashed > 0).mean()),
                "mean_success_time": float(times[ok].mean()) if ok.any() else None,
                "mean_gates": float(gates.mean()),
                "max_x_p95": float(np.percentile(max_x, 95)),
                "max_x_max": float(max_x.max()),
                "x_margin_p95": (
                    None if x_limit is None else float(x_limit - np.percentile(max_x, 95))
                ),
            }
        )  # fmt: skip
    return results


def _x_limit(config: dict[str, Any]) -> float | None:
    """Upper x bound of the run's arena (track config safety limits), if known."""
    from lsy_drone_racing.utils import load_config

    from .env_wrapper.env import resolve_config

    try:
        track = load_config(resolve_config(config.get("config_path"))).env.track
        return float(track.safety_limits.pos_limit_high[0])
    except (AttributeError, FileNotFoundError, KeyError):
        return None


def summarize(rows: list[dict[str, Any]]) -> str:
    """Markdown table: per variant and condition, mean over seeds (min-max in brackets)."""
    lines = [
        "| Variant | Condition | Seeds | Success | Crash | Time (s) | max x p95 (m) |",
        "|---|---|---|---|---|---|---|",
    ]
    order = {"baseline": 0, "real": 1, "real_batt": 2}
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    for variant in sorted({r["variant"] for r in rows}, key=lambda v: order.get(v, 9)):
        for condition in conditions:
            cell = [r for r in rows if r["variant"] == variant and r["condition"] == condition]
            if not cell:
                continue

            def span(key: str, fmt: str, scale: float = 1.0, cell: list = cell) -> str:
                vals = [r[key] * scale for r in cell if r[key] is not None]
                if not vals:
                    return "-"
                return f"{np.mean(vals):{fmt}} [{min(vals):{fmt}}-{max(vals):{fmt}}]"

            lines.append(
                f"| {variant} | {condition} | {len(cell)} | {span('success_rate', '.1f', 100)} % "
                f"| {span('crash_rate', '.1f', 100)} % | {span('mean_success_time', '.2f')} "
                f"| {span('max_x_p95', '.2f')} |"
            )
    return "\n".join(lines) + "\n"


def main(
    runs: str,
    out: str,
    episodes: int = 128,
    seeds: tuple[int, ...] = (710000, 720000),
    stage: str = "race",
    device: str = "gpu",
    checkpoint: str = "final",
) -> str:
    """Evaluate every run directory under ``runs`` that has the checkpoint (default: final)."""
    target = Path(out).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(
        p for p in Path(runs).expanduser().resolve().iterdir()
        if (p / "checkpoints" / f"{stage}_{checkpoint}.pkl").is_file()
    )  # fmt: skip
    if not run_dirs:
        raise FileNotFoundError(f"No runs with checkpoints/{stage}_{checkpoint}.pkl under {runs}")
    rows: list[dict[str, Any]] = []
    for run in run_dirs:
        result = evaluate_run(run, CONDITIONS, episodes, tuple(seeds), stage, device, checkpoint)
        (target / f"{run.name}.json").write_text(json.dumps(result, indent=2) + "\n")
        rows.extend(result)
        print(f"{run.name}: {result[0]['variant']} seed {result[0]['seed']} done", flush=True)
    with (target / "cross_eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = summarize(rows)
    (target / "summary.md").write_text(
        f"# Cross-evaluation under the real-thrust model\n\n{len(run_dirs)} runs, "
        f"{episodes} episodes x {len(seeds)} seeds per condition, official starts.\n\n{table}"
    )
    print(table)
    return str(target)


if __name__ == "__main__":
    fire.Fire(main)
