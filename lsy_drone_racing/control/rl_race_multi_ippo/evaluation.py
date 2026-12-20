"""Deterministic races of two agents at fixed aggressiveness levels, with first-episode results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fire
import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint
from .env_wrapper.env import IPPORaceEnv, config_from_record
from .ippo import Learner, act
from .network import network_from_metadata, reset_carry, zeros

RATES = ("success", "win", "crashed", "collision", "tilt_failure", "timeout")


def level_pairs(levels: tuple[float, ...], races: int) -> np.ndarray:
    """(worlds, 2) knobs: ``races`` worlds for every pair of levels."""
    pairs = [(a, b) for a in levels for b in levels]
    return np.repeat(np.asarray(pairs, np.float32), races, axis=0)


def build(env: IPPORaceEnv, nets: Any) -> Any:
    """Compile one full race per world; returns summed metrics of shape (worlds, 2)."""

    def run(learner: Learner, key: Any) -> dict:
        reset_key, key = jax.random.split(key)
        state = env.reset(reset_key)
        memory = zeros((2, env.n_envs), nets.hidden_size)

        def step(carry: tuple, _: Any) -> tuple:
            state, memory, over = carry
            memory, action, _, _ = act(nets, learner, state.obs, memory, key, True)
            state, result = env.step(state, action)
            memory = reset_carry(memory, (result.ended | result.reset[:, None]).T)
            metrics = {k: jnp.where(over[:, None], 0.0, v) for k, v in result.metrics.items()}
            return (state, memory, over | result.reset), metrics

        carry = (state, memory, jnp.zeros(env.n_envs, bool))
        _, metrics = jax.lax.scan(step, carry, None, length=env.cfg.max_episode_steps)
        return jax.tree.map(lambda x: x.sum(0), metrics)

    return jax.jit(run)


def summarize(result: dict, pairs: np.ndarray) -> dict:
    """Per agent: rates, time and speed at each own level, and the win rate for every pair."""
    result = {k: np.asarray(v) for k, v in result.items()}
    if not (result["ended"] == 1).all():
        raise RuntimeError("Every drone must end exactly one episode per race")
    levels, report = sorted(set(pairs[:, 0].tolist())), {}

    def group(mask: np.ndarray, i: int) -> dict:
        rows = {k: v[mask, i] for k, v in result.items()}
        finished = rows["success"] > 0
        return dict(
            **{k: float(rows[k].mean()) for k in RATES},
            lap_time=float(rows["lap_time"][finished].mean()) if finished.any() else None,
            gates=float(rows["gates"].mean()),
            speed=float(rows["speed"].sum() / rows["steps"].sum()),
            close=float(rows["close"].sum() / rows["steps"].sum()),
            low=float(rows["low"].sum() / rows["steps"].sum()),
        )

    for i in (0, 1):
        own, other = pairs[:, i], pairs[:, 1 - i]
        report[f"agent{i}"] = dict(
            group(np.ones(len(pairs), bool), i),
            per_level={str(a): group(own == a, i) for a in levels},
            win_matrix=[
                [float(result["win"][(own == a) & (other == b), i].mean()) for b in levels]
                for a in levels
            ],
        )
    return dict(levels=levels, **report)


def evaluate(
    first: str,
    second: str | None = None,
    races: int = 128,
    levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    seed: int = 410000,
    config_path: str | None = None,
    output: str | None = None,
    device: str = "gpu",
) -> dict:
    """Race two IPPO checkpoints (default: the two agents of the same save)."""
    second = second or first.replace("agent0", "agent1")
    models = [checkpoint.load(path) for path in (first, second)]
    if models[0]["network"] != models[1]["network"]:
        raise ValueError("Both checkpoints need the same network architecture")
    network = network_from_metadata(models[0]["network"])
    nets = network.factory()(network.observation_dim, 4)
    pairs = level_pairs(tuple(levels), races)
    cfg = config_from_record(models[0]["env"])
    env = IPPORaceEnv(len(pairs), cfg, config_path, device, seed, pairs)
    params = [jax.tree.map(jnp.asarray, m["params"]) for m in models]
    stats, policy, value = jax.tree.map(lambda *x: jnp.stack(x), *params)
    result = build(env, nets)(Learner(policy, value, stats, None, None), jax.random.PRNGKey(seed))
    report = dict(checkpoints=[first, second], races=races, **summarize(result, pairs))
    if output:
        checkpoint.write_json(Path(output), report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    fire.Fire(evaluate)
