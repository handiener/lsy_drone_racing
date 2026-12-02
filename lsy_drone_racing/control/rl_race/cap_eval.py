"""Evaluate trained runs under fixed collective thrust caps (env_wrapper/thrust_cap.py).

Every run is evaluated with its own problem (obs, action, reward, bounds) on ideal thrust (the
firmware motor chain of thrust_curve.py off) with the total thrust capped at each of ``caps``,
in both cap modes (``firmware``: excess subtracted from all motors, the real drone's behaviour;
``clip``: per-motor clip). ``clip`` at 0.80 N is the unchanged training sim. Official starts, the
first episode of each world counts.

Per condition: success rate, crash rate, floor crashes (crash with the drone below
``FLOOR_Z`` just before it), mean time of successful laps, mean gates passed.

Usage:
    SCIPY_ARRAY_API=1 python -m lsy_drone_racing.control.rl_race.cap_eval \
        --runs=outputs/sweeps/<id>/runs,other/run_dir --out=outputs/cap_eval/<id>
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
from .cross_eval import describe
from .env_wrapper.actions import ActionConfig
from .env_wrapper.env import EnvConfig, RaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.rewards import RewardConfig
from .env_wrapper.starts import StartConfig
from .env_wrapper.thrust_cap import ThrustCapConfig
from .export import policy_arrays

CAPS = (0.62, 0.66, 0.70, 0.80)
MODES = ("firmware", "clip")
FLOOR_Z = 0.12  # m; the crash rule fires 5 cm above the floor, one 20 ms step can fall ~6 cm


def variant_of(run: Path, config: dict[str, Any]) -> tuple[str, int]:
    """Experiment name from the sweep manifest, else cross_eval's description; and the seed."""
    manifest = run / "trial_manifest.json"
    seed = int(config["settings"].get("seed", 0))
    if manifest.is_file():
        name = json.loads(manifest.read_text()).get("experiment")
        if name:
            return name, seed
    cap = config["env"].get("thrust_cap") or {}
    if cap.get("enabled"):
        return f"cap_{cap['mode']}", seed
    variant, _ = describe(config)
    return ("fixed_gain" if variant == "real" else variant), seed


def eval_config(config: dict[str, Any], mode: str) -> EnvConfig:
    """The run's own problem with ideal thrust and the cap on (cap values set per world)."""
    c = config["env"]
    return EnvConfig(
        max_episode_steps=c["max_episode_steps"],
        track_bounds=c.get("track_bounds", False),
        action=ActionConfig(**c["action"]),
        obs=ObsConfig(**c["obs"]),
        reward=RewardConfig(**c["reward"]),
        start=StartConfig(official_prob=1.0),
        thrust_cap=ThrustCapConfig(enabled=True, cap=(min(CAPS), max(CAPS)), mode=mode),
    )


def evaluate_run(
    run_dir: str | Path,
    caps: tuple[float, ...] = CAPS,
    modes: tuple[str, ...] = MODES,
    episodes: int = 256,
    seeds: tuple[int, ...] = (810000, 820000),
    stage: str = "race",
    device: str = "gpu",
    checkpoint: str = "final",
) -> list[dict[str, Any]]:
    """One result row per (mode, cap) for a run's checkpoint."""
    run = Path(run_dir).resolve()
    config = json.loads((run / f"{stage}_config.json").read_text())
    if config["env"]["obs"].get("battery", False):
        raise ValueError(f"{run.name}: battery-observing policies need a voltage; not supported")
    arrays = jax.tree.map(
        jnp.asarray,
        policy_arrays(
            pickle.loads((run / "checkpoints" / f"{stage}_{checkpoint}.pkl").read_bytes())
        ),
    )
    activation = config["network"]["activation"]
    count = len(caps) * episodes
    values = {"cap_total": jnp.asarray(np.repeat(caps, episodes), jnp.float32)}
    variant, seed = variant_of(run, config)
    rows = []
    for mode in modes:
        cfg = eval_config(config, mode)
        env = RaceEnv(count, cfg, config_path=config.get("config_path"), device=device)
        dt = 1.0 / env.freq

        @jax.jit
        def batch(key: jax.Array, env: RaceEnv = env, cfg: EnvConfig = cfg) -> tuple:
            state = env.with_thrust_cap(env.reset(jax.random.split(key, count)), values)
            zeros = jnp.zeros(count)
            initial = (state, jnp.zeros(count, bool), zeros, zeros, zeros, zeros, zeros)

            def step(carry: tuple, _: Any) -> tuple:
                state, seen, success, crashed, floor, times, gates = carry
                states = state.pipeline_state.sim_data.states
                z_next = states.pos[:, 0, 2] + states.vel[:, 0, 2] * dt
                action = policy_mean_action(arrays, state.obs, activation)
                state = env.step(state, action)
                first = (~seen) & (state.done > 0)
                crash = state.metrics["crashed"] > 0
                success = jnp.where(first, state.metrics["success"], success)
                crashed = jnp.where(first, crash, crashed)
                floor = jnp.where(first, crash & (z_next < FLOOR_Z), floor)
                times = jnp.where(first, state.info["steps"] / env.freq, times)
                gates = gates + jnp.where(~seen, state.metrics["gates"], 0)
                return (state, seen | first, success, crashed, floor, times, gates), None

            (_, seen, *out), _ = jax.lax.scan(step, initial, None, length=cfg.max_episode_steps)
            return seen, *out

        collected = []
        for s in seeds:
            seen, *out = (np.asarray(a) for a in batch(jax.random.PRNGKey(int(s))))
            if not seen.all():
                raise RuntimeError(f"{run.name}: not every world finished its first episode")
            collected.append(out)
        success, crashed, floor, times, gates = (np.concatenate(a) for a in zip(*collected))
        cap_of = np.tile(np.repeat(caps, episodes), len(seeds))
        for cap in caps:
            m = cap_of == cap
            ok = success[m] > 0
            rows.append(
                {
                    "run": run.name,
                    "variant": variant,
                    "seed": seed,
                    "mode": mode,
                    "cap": cap,
                    "episodes": int(m.sum()),
                    "success_rate": float(ok.mean()),
                    "crash_rate": float((crashed[m] > 0).mean()),
                    "floor_crash_rate": float((floor[m] > 0).mean()),
                    "mean_success_time": float(times[m][ok].mean()) if ok.any() else None,
                    "mean_gates": float(gates[m].mean()),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]], mode: str) -> str:
    """Markdown table for one mode: per variant and cap, mean over seeds [min-max]."""
    lines = [
        f"### Cap mode: {mode}\n",
        "| Variant | Cap (N) | Seeds | Success | Crash | Floor crash | Lap time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = [r for r in rows if r["mode"] == mode]
    for variant in dict.fromkeys(r["variant"] for r in rows):
        for cap in dict.fromkeys(r["cap"] for r in rows):
            cell = [r for r in rows if r["variant"] == variant and r["cap"] == cap]

            def span(key: str, fmt: str, scale: float = 1.0, cell: list = cell) -> str:
                vals = [r[key] * scale for r in cell if r[key] is not None]
                if not vals:
                    return "-"
                if len(vals) == 1:
                    return f"{vals[0]:{fmt}}"
                return f"{np.mean(vals):{fmt}} [{min(vals):{fmt}}-{max(vals):{fmt}}]"

            lines.append(
                f"| {variant} | {cap:.2f} | {len(cell)} | {span('success_rate', '.1f', 100)} % "
                f"| {span('crash_rate', '.1f', 100)} % | {span('floor_crash_rate', '.1f', 100)} % "
                f"| {span('mean_success_time', '.2f')} |"
            )
    return "\n".join(lines) + "\n"


def _run_dirs(runs: str, stage: str, checkpoint: str) -> list[Path]:
    """Run directories: comma-separated paths, each a run or a folder of runs."""
    found = []
    for item in str(runs).split(","):
        path = Path(item.strip()).expanduser().resolve()
        candidates = [path] if (path / f"{stage}_config.json").is_file() else sorted(path.iterdir())
        found += [
            p for p in candidates if (p / "checkpoints" / f"{stage}_{checkpoint}.pkl").is_file()
        ]
    if not found:
        raise FileNotFoundError(f"No runs with checkpoints/{stage}_{checkpoint}.pkl in {runs}")
    return found


def main(
    runs: str,
    out: str,
    episodes: int = 256,
    seeds: tuple[int, ...] = (810000, 820000),
    stage: str = "race",
    device: str = "gpu",
    checkpoint: str = "final",
) -> str:
    """Evaluate every run under ``runs`` at the caps of ``CAPS`` in both modes."""
    target = Path(out).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for run in _run_dirs(runs, stage, checkpoint):
        result = evaluate_run(run, CAPS, MODES, episodes, tuple(seeds), stage, device, checkpoint)
        (target / f"{run.name}.json").write_text(json.dumps(result, indent=2) + "\n")
        rows.extend(result)
        print(f"{run.name}: {result[0]['variant']} seed {result[0]['seed']} done", flush=True)
    with (target / "cap_eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tables = "\n".join(summarize(rows, mode) for mode in MODES)
    (target / "summary.md").write_text(
        f"# Evaluation under fixed thrust caps\n\n{len(rows) // (len(CAPS) * len(MODES))} runs, "
        f"{episodes} episodes x {len(seeds)} seeds per cap, official starts, ideal thrust below "
        f"the cap. Floor crash: crash with z < {FLOOR_Z} m just before.\n\n{tables}"
    )
    print(tables)
    return str(target)


if __name__ == "__main__":
    fire.Fire(main)
