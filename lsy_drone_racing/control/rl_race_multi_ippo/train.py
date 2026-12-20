"""Train two racers against each other with IPPO.

    python -m lsy_drone_racing.control.rl_race_multi_ippo.train --config_file <yaml> [--key value]

Both agents start from solo knob LSTMs of ``rl_race_multi`` (``start0``, ``start1``): same actor and
normalizer, opponent inputs zeroed, new critic. League learners and IPPO agents can be continued.
With ``boomer`` agent 0 hunts agent 1 (see rl_race_boomer/README.md). Checkpoints of both agents
are saved every ``checkpoint_every`` iterations; export.py puts any of them into the league pool.
"""

from __future__ import annotations

import functools
import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import fire
import jax
import numpy as np
import yaml

from . import checkpoint, evaluation
from .env_wrapper.actions import ActionConfig
from .env_wrapper.aggressiveness import AggressivenessConfig
from .env_wrapper.env import DEFAULT_CONFIG, EnvConfig, IPPORaceEnv
from .env_wrapper.observations import ObsConfig
from .env_wrapper.rewards import RewardConfig
from .ippo import PPOConfig, agent_params, build_iteration, init_learner, init_memory
from .network import NetworkConfig, reset_policy_std, zero_opponent_inputs
from .rl_race_boomer.env import BoomerRaceEnv
from .rl_race_boomer.rewards import BoomerConfig

RL_DIR = Path(__file__).resolve().parent


def load_start(
    path: str, network: NetworkConfig, action: dict, initial_std: float | None, boomer: bool
) -> tuple:
    """(params, keep critic): an agent with the same role to continue, else a warm start."""
    model = checkpoint.load(Path(path).expanduser(), network.metadata(), action)
    if "ippo" in model["env"] and ("boomer" in model["env"]["ippo"]) == boomer:
        return model["params"], True
    params = model["params"]
    if model["stage"] != "multi":
        params = zero_opponent_inputs(params)
    if initial_std is not None:
        params = reset_policy_std(params, initial_std, network.noise_scale)
    return params, False


def train(config_file: str | None = None, **overrides: Any) -> str:
    """Merge the YAML with command-line values and train; returns the run directory."""
    options = yaml.safe_load(Path(config_file).expanduser().read_text()) if config_file else {}
    return _train(**{**options, **overrides})


def _train(
    run_name: str | None = None,
    output_root: str | None = None,
    seed: int = 1,
    device: str = "gpu",
    config_path: str | None = None,
    start0: str | None = None,
    start1: str | None = None,
    initial_std: float | None = 0.25,
    iterations: int = 1000,
    num_envs: int = 4096,
    ppo: dict | None = None,
    reward: dict | None = None,
    boomer: dict | None = None,
    downwash: bool = True,
    max_episode_steps: int = 1250,
    action: dict | None = None,
    hidden_size: int = 256,
    policy_layers: tuple[int, ...] = (512, 512),
    value_layers: tuple[int, ...] = (512, 512),
    activation: str = "leaky_relu",
    knob: str = "append_film",
    knob_frequencies: int = 3,
    aggressiveness: dict | None = None,
    eval_every: int = 50,
    eval_races: int = 32,
    eval_levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    checkpoint_every: int = 100,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_group: str | None = None,
) -> str:
    """``ppo``, ``reward``, ``boomer``, ``action`` and ``aggressiveness`` override single fields."""
    settings = dict(locals())
    if min(iterations, num_envs, eval_every, eval_races, checkpoint_every) < 1:
        raise ValueError("Counts must be positive")
    if (start0 is None) != (start1 is None):
        raise ValueError("Give a start checkpoint for both agents or for none")
    if knob == "none":
        raise ValueError("IPPO agents always read their knob")
    network = NetworkConfig(
        tuple(policy_layers),
        tuple(value_layers),
        activation,
        hidden_size=hidden_size,
        knob=knob,
        knob_frequencies=knob_frequencies,
    )
    ppo_cfg = PPOConfig(**(ppo or {}))
    pairs = {k: tuple(v) if isinstance(v, list) else v for k, v in (aggressiveness or {}).items()}
    cfg = EnvConfig(
        max_episode_steps=max_episode_steps,
        hidden_size=hidden_size,
        action=ActionConfig(
            **(action or dict(roll_limit_deg=80, pitch_limit_deg=80, yaw_limit_deg=70))
        ),
        obs=ObsConfig(knob_frequencies=knob_frequencies),
        # W&B delivers 80.0 as the integer 80, which would change the dtype of the rewards.
        reward=RewardConfig(**{name: float(value) for name, value in (reward or {}).items()}),
        aggressiveness=AggressivenessConfig(**pairs),
        downwash=downwash,
    )
    make_env = IPPORaceEnv
    if boomer is not None:
        terms = {k: tuple(v) if isinstance(v, list) else float(v) for k, v in boomer.items()}
        make_env = functools.partial(BoomerRaceEnv, boomer=BoomerConfig(**terms))
    run_name = run_name or datetime.now().strftime("ippo_%Y%m%d_%H%M%S")
    run = (
        Path(output_root).expanduser().resolve() if output_root else RL_DIR / "outputs"
    ) / run_name
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(config_path or DEFAULT_CONFIG).expanduser(), run / "track.toml")
    settings.update(run_name=run_name)
    checkpoint.write_json(
        run / "settings.json", dict(settings, ppo=asdict(ppo_cfg), reward=asdict(cfg.reward))
    )
    import wandb

    logger = wandb.run
    if wandb_project:
        logger = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=wandb_group,
            name=run_name,
            dir=str(run),
            config=settings,
        )
    env = make_env(num_envs, cfg, run / "track.toml", device, seed)
    levels = evaluation.level_pairs(tuple(float(v) for v in eval_levels), eval_races)
    eval_env = make_env(len(levels), cfg, run / "track.toml", device, seed + 10000, levels)
    nets, opts, iteration = build_iteration(env, network, ppo_cfg, iterations)
    race = evaluation.build(eval_env, nets)
    key = jax.random.PRNGKey(seed)
    key, init_key, env_key = jax.random.split(key, 3)
    starts = None
    if start0:
        mapping = asdict(env.action_cfg)
        starts = [
            load_start(p, network, mapping, initial_std, boomer is not None and i == 0)
            for i, p in enumerate((start0, start1))
        ]
    learner = init_learner(nets, network.observation_dim, opts, init_key, starts)
    state = jax.jit(env.reset)(env_key)
    memory = init_memory(hidden_size, num_envs)
    size = num_envs * ppo_cfg.unroll_length
    print(
        f"{run_name}: {iterations} iterations x {size:,} steps per agent, "
        f"{iterations * ppo_cfg.num_updates * ppo_cfg.num_minibatches:,} optimizer updates",
        flush=True,
    )

    def save(label: str, done: int) -> None:
        for i in (0, 1):
            checkpoint.save(
                agent_params(learner, i),
                run / "checkpoints" / f"agent{i}_{label}.pkl",
                network=network.metadata(),
                env=env.env_record(),
                stage="multi",
                steps=done * size,
                metadata=dict(agent=i, iteration=done, start=settings[f"start{i}"]),
            )

    def evaluate(done: int) -> dict:
        result = jax.device_get(race(learner, jax.random.PRNGKey(seed + 10000)))
        report = dict(iteration=done, **evaluation.summarize(result, levels))
        with (run / "evaluations.jsonl").open("a") as file:
            file.write(json.dumps(report) + "\n")
        for i in (0, 1):
            agent = report[f"agent{i}"]
            rows = [
                f"a={a}: fin {r['success']:.2f} win {r['win']:.2f} coll {r['collision']:.2f} "
                f"t {r['lap_time'] or float('nan'):.1f}"
                for a, r in agent["per_level"].items()
            ]
            print(f"  eval agent{i} | " + " | ".join(rows), flush=True)
        return report

    started, report = time.time(), evaluate(0)
    totals: list = []
    for done in range(1, iterations + 1):
        key, step_key = jax.random.split(key)
        learner, state, memory, metrics, logs = iteration(learner, state, memory, step_key)
        totals.append((metrics, logs))
        if done % 10 and done != iterations:
            continue
        # Sums over ten iterations, so rates are per finished episode and not per batch.
        metrics = jax.tree.map(lambda *x: np.sum(x, 0), *jax.device_get([m for m, _ in totals]))
        logs = jax.tree.map(lambda *x: np.mean(x, 0), *jax.device_get([x for _, x in totals]))
        totals = []
        row = dict(iteration=done, steps=done * size, hours=(time.time() - started) / 3600)
        for i in (0, 1):
            episodes = max(float(metrics["ended"][i]), 1.0)
            steps = max(float(metrics["steps"][i]), 1.0)
            for name, value in metrics.items():
                per = steps if name in ("speed", "close", "low") else episodes
                row[f"agent{i}/{name}"] = float(value[i]) / per
            row[f"agent{i}/lap_time"] = float(
                metrics["lap_time"][i] / max(float(metrics["success"][i]), 1.0)
            )
            row.update({f"agent{i}/{k}": float(v[i]) for k, v in logs.items()})
        if not all(np.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"Non-finite training metrics at iteration {done}")
        with (run / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")
        if logger is not None:
            logger.log(row, step=done)
        if done % 50 == 0 or done == 10:
            print(
                f"[{done}/{iterations}] {row['hours']:.2f} h | "
                + " | ".join(
                    f"{i}: fin {row[f'agent{i}/success']:.2f} win {row[f'agent{i}/win']:.2f} "
                    f"coll {row[f'agent{i}/collision']:.2f} t {row[f'agent{i}/lap_time']:.1f} "
                    f"kl {row[f'agent{i}/kl']:.4f} ev {row[f'agent{i}/explained_variance']:.2f} "
                    f"std {row[f'agent{i}/std']:.2f}"
                    for i in (0, 1)
                ),
                flush=True,
            )
        if done % checkpoint_every == 0 and done != iterations:
            save(f"{done:06d}", done)
        if done % eval_every == 0 or done == iterations:
            report = evaluate(done)
            if logger is not None:
                flat = {
                    f"eval/agent{i}_{k}": v
                    for i in (0, 1)
                    for k, v in report[f"agent{i}"].items()
                    if isinstance(v, float)
                }
                logger.log(flat, step=done)
    save("final", iterations)
    checkpoint.write_json(run / "final_evaluation.json", report)
    env.close()
    eval_env.close()
    if wandb_project:
        logger.finish()
    return str(run)


if __name__ == "__main__":
    fire.Fire(train)
