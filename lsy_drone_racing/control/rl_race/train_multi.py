r"""Train a race policy against frozen opponents in the two-drone env (one ``multi`` stage).

The learner starts from a solo ``rl_race`` checkpoint (``--start_run``): its network is widened
to the eight opponent features with zero input weights, so at step 0 it flies exactly like the
solo policy and learns by gradient how to use the opponent. The normalizer of the new features
is set from a short rollout of the start policy against the opponents (the solo normalizer has
seen billions of samples, so new statistics would practically never move it). The start run's
action limits and race reward are kept; the multi terms (lead, win, collision) are added.

The critic is kept and first trained alone for ``critic_only_iterations`` (the reward changed).
The opponents (``--opponents``) are exported policies or ``"pid:LOW-HIGH"`` / ``"mpc:LOW-HIGH"``
entries (the scripted racers of ``pid.py`` / ``mpc.py`` with a per-episode cruise speed in
[LOW, HIGH] m/s), frozen for the whole run.
Each episode draws one in proportion to ``--opponent_weights`` (uniform by default).

``--start_run`` may also be a multi run (for league rounds, see ``league.py``): then its
``multi_final`` checkpoint and opponent-feature statistics are continued as they are.

Usage::

    python -m lsy_drone_racing.control.rl_race.train_multi --run_name=multi_s1 --seed=1 \
        --start_run=outputs/sweeps/874knydj/runs/bw5aml2f_s3 \
        --opponents='["lsy_drone_racing/control/rl_race/models/baseline_bw5aml2f", "pid:1.6-2.0"]' \
        --opponent_weights='[1, 1]'

Export the result with ``python -m lsy_drone_racing.control.rl_race.export --stage=multi``.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import fire
import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.rl_race import brax_ppo_train as ppo
from lsy_drone_racing.control.rl_race.controller import policy_mean_action
from lsy_drone_racing.control.rl_race.env_wrapper import rewards
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ActionConfig
from lsy_drone_racing.control.rl_race.env_wrapper.multi import (
    MULTI_METRICS,
    MultiEnvConfig,
    MultiRaceEnv,
)
from lsy_drone_racing.control.rl_race.env_wrapper.observations import OPPONENT_SIZE, ObsConfig
from lsy_drone_racing.control.rl_race.env_wrapper.thrust_curve import ThrustCurveConfig
from lsy_drone_racing.control.rl_race.export import policy_arrays
from lsy_drone_racing.control.rl_race.network import NetworkConfig
from lsy_drone_racing.control.rl_race.optim import iteration_updates, lr_schedules, separate_lr
from lsy_drone_racing.control.rl_race.train import load_params, save_params

RL_DIR = Path(__file__).resolve().parent
STAGE = "multi"
MIN_FEATURE_STD = 0.05  # floor for the new features' normalizer (the presence flag is ~constant)


def widen_params(params: Any, feature_mean: np.ndarray, feature_std: np.ndarray) -> Any:
    """Append input features to (normalizer, policy, value) without changing any output.

    The new rows of both first-layer kernels are zero; the normalizer gets the given statistics,
    weighted with the existing sample count so they stay fixed like the solo ones.
    """
    normalizer, policy, value = params
    count = float(normalizer.count.hi) * 2.0**32 + float(normalizer.count.lo)
    mean = np.asarray(feature_mean, np.float32)
    std = np.asarray(feature_std, np.float32)
    normalizer = normalizer.replace(
        mean=np.concatenate([np.asarray(normalizer.mean), mean]),
        std=np.concatenate([np.asarray(normalizer.std), std]),
        summed_variance=np.concatenate(
            [np.asarray(normalizer.summed_variance), (std**2 * count).astype(np.float32)]
        ),
    )

    def widen(network: dict) -> dict:
        layers = dict(network["params"])
        first = dict(layers["hidden_0"])
        kernel = np.asarray(first["kernel"])
        zeros = np.zeros((mean.shape[0], kernel.shape[1]), kernel.dtype)
        first["kernel"] = np.concatenate([kernel, zeros], axis=0)
        layers["hidden_0"] = first
        return {**network, "params": layers}

    return jax.tree.map(jnp.asarray, (normalizer, widen(policy), widen(value)))


def solo_root(run_dir: Path) -> Path:
    """The solo run a (possibly chained) multi run started from."""
    while not (run_dir / "race_config.json").exists():
        meta = run_dir / f"{STAGE}_config.json"
        if not meta.exists():
            raise FileNotFoundError(f"{run_dir} is neither a solo nor a multi run")
        run_dir = Path(json.loads(meta.read_text())["start"]["run"])
    return run_dir


def make_env_config(
    start: dict,
    max_episode_steps: int,
    max_speed: float = 0.0,
    opponent_hold: tuple[float, ...] = (),
    **multi_reward: float,
) -> MultiEnvConfig:
    """Multi env config with the start run's action limits, race reward and thrust model."""
    env = start["env"]
    if env["obs"].get("opponent"):
        raise ValueError("The start run must be a solo run")
    return MultiEnvConfig(
        max_episode_steps=max_episode_steps,
        max_speed=max_speed,
        opponent_hold=tuple(float(h) for h in opponent_hold),
        track_bounds=True,
        action=ActionConfig(**env["action"]),
        obs=ObsConfig(**{**env["obs"], "opponent": True}),
        reward=rewards.RewardConfig(**env["reward"]),
        thrust_curve=ThrustCurveConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in env["thrust_curve"].items()}
        ),
        multi_reward=rewards.MultiRewardConfig(**multi_reward),
    )


def rollout(env: MultiRaceEnv, params: Any, seed: int, steps: int) -> tuple[dict, np.ndarray]:
    """Deterministic rollout of ``params`` from a reset; first episode of every world only.

    Returns the summed episode metrics of each world's first episode and the observations
    of all steps (for normalizer statistics).
    """
    arrays = jax.tree.map(jnp.asarray, policy_arrays(params))
    activation = "swish"

    @jax.jit
    def step(state: Any) -> Any:
        action = policy_mean_action(arrays, state.obs, activation)
        return env.step(state, action)

    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(seed), env.n_envs))
    first = {name: np.zeros(env.n_envs) for name in ("episodes", "sum_reward", *MULTI_METRICS)}
    finished = np.zeros(env.n_envs, bool)
    observations = []
    for _ in range(steps):
        observations.append(np.asarray(state.obs))
        state = step(state)
        done = np.asarray(state.done) > 0
        new = done & ~finished
        if new.any():
            episode = state.info["episode_metrics"]
            first["episodes"] += new
            for name in ("sum_reward", *MULTI_METRICS):
                first[name] += np.where(new, np.asarray(episode[name]), 0.0)
        finished |= done
        if finished.all():
            break
    return first, np.concatenate(observations)


def summarize(first: dict) -> dict[str, float]:
    """Rates over the completed first episodes."""
    n = max(float(first["episodes"].sum()), 1.0)
    finished = float(first["finished"].sum())
    return {
        "episodes": n,
        "finish_rate": finished / n,
        "win_rate": float(first["win"].sum()) / n,
        "loss_rate": float(first["loss"].sum()) / n,
        "tie_rate": float(first["tie"].sum()) / n,
        "collision_rate": float(first["collision"].sum()) / n,
        "overtakes": float(first["overtake"].sum()) / n,
        "crash_rate": float(first["crashed"].sum()) / n,
        "gates": float(first["gates"].sum()) / n,
        "lap_time": float(first["lap_time"].sum()) / finished if finished else float("nan"),
        "reward": float(first["sum_reward"].sum()) / n,
    }


def evaluate(env: MultiRaceEnv, params: Any, seeds: tuple[int, ...]) -> dict[str, float]:
    """Deterministic first-episode statistics over ``len(seeds) * env.n_envs`` races."""
    totals: dict[str, np.ndarray] = {}
    for seed in seeds:
        first, _ = rollout(env, params, seed, env.cfg.max_episode_steps)
        for name, value in first.items():
            totals[name] = totals.get(name, 0) + value
    return summarize(totals)


def eval_summary(values: dict[str, float]) -> dict[str, float]:
    """Rates from Brax evaluation metrics (per-episode means)."""
    episodes = values.get("eval/episode_official_done", 0.0) or 1.0
    finished = values.get("eval/episode_finished", 0.0)
    lap = values.get("eval/episode_lap_time", 0.0)
    return {
        "eval/finish_rate": finished / episodes,
        "eval/win_rate": values.get("eval/episode_win", 0.0) / episodes,
        "eval/collision_rate": values.get("eval/episode_collision", 0.0) / episodes,
        "eval/overtakes": values.get("eval/episode_overtake", 0.0) / episodes,
        "eval/lap_time": lap / finished if finished > 0 else float("nan"),
        "eval/gates_passed": values.get("eval/episode_gates", 0.0),
    }


def train(
    start_run: str,
    opponents: tuple[str, ...],
    opponent_weights: tuple[float, ...] | None = None,
    run_name: str | None = None,
    output_root: str | None = None,
    seed: int = 0,
    device: str = "gpu",
    config: str = "real_track_multi.toml",
    start_checkpoint: str = "race_final",
    max_episode_steps: int = 1500,
    lead: float = 5.0,
    win: float = 50.0,
    collision: float = 20.0,
    max_speed: float = 0.0,
    opponent_hold: tuple[float, ...] | None = None,
    steps: int = 2_000_000_000,
    critic_only_iterations: int = 10,
    learning_rate: float = 3e-4,
    policy_lr: float = 1e-4,
    lr_decay_to: float = 1.0,
    num_envs: int = 16384,
    unroll_length: int = 32,
    batch_size: int = 4096,
    num_minibatches: int = 32,
    num_updates_per_batch: int = 4,
    entropy_cost: float = 5e-3,
    discounting: float = 0.99,
    gae_lambda: float = 0.95,
    clipping_epsilon: float = 0.2,
    max_grad_norm: float = 1.0,
    eval_every_steps: int = 100_000_000,
    num_eval_envs: int = 512,
    stats_steps: int = 300,
    final_eval_seeds: tuple[int, ...] = (710000, 720000, 730000),
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_group: str | None = None,
) -> str:
    """Train the multi stage and return the run directory."""
    settings = {k: list(v) if isinstance(v, tuple) else v for k, v in locals().items()}
    if (batch_size * num_minibatches) % num_envs:
        raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")
    if isinstance(opponents, str):
        opponents = (opponents,)
    start_dir = Path(start_run).expanduser().resolve()
    multi_start = (start_dir / f"{STAGE}_config.json").exists()
    if multi_start and start_checkpoint == "race_final":
        start_checkpoint = f"{STAGE}_final"
    start = json.loads((solo_root(start_dir) / "race_config.json").read_text())
    network = start["network"]
    cfg = make_env_config(
        start,
        max_episode_steps,
        max_speed,
        tuple(opponent_hold or ()),
        lead=lead,
        win=win,
        collision=collision,
    )
    network_config = NetworkConfig(
        tuple(network["policy_layers"]), tuple(network["value_layers"]), network["activation"]
    )
    if network["activation"] != "swish":
        raise ValueError("rollout() assumes the swish activation of the rl_race networks")

    run_name = run_name or datetime.now().strftime("multi_%Y%m%d_%H%M%S")
    root = Path(output_root).expanduser().resolve() if output_root else RL_DIR / "outputs"
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    settings["opponents"] = [
        o if str(o).startswith(("pid:", "mpc:")) else str(Path(o).expanduser().resolve())
        for o in opponents
    ]
    weights = None if opponent_weights is None else list(opponent_weights)

    def make_env(n: int, env_seed: int) -> MultiRaceEnv:
        return MultiRaceEnv(n, opponents, cfg, config, device, env_seed, weights)

    env = make_env(num_envs, seed)
    eval_env = make_env(num_eval_envs, seed + 10_000)

    if multi_start:
        # Continue a multi run (e.g. a league round): its parameters already see the opponent.
        params = load_params(start_dir / "checkpoints" / f"{start_checkpoint}.pkl")
        stats = json.loads((start_dir / f"{STAGE}_config.json").read_text())["feature_stats"]
        feature_mean, feature_std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    else:
        # Start parameters: the solo checkpoint, widened with the opponent features' statistics.
        solo = load_params(start_dir / "checkpoints" / f"{start_checkpoint}.pkl")
        probe = widen_params(solo, np.zeros(OPPONENT_SIZE), np.ones(OPPONENT_SIZE))
        _, observations = rollout(eval_env, probe, seed + 20_000, stats_steps)
        extra = observations[:, -OPPONENT_SIZE:]
        feature_mean = extra.mean(axis=0)
        feature_std = np.maximum(extra.std(axis=0), MIN_FEATURE_STD)
        params = widen_params(solo, feature_mean, feature_std)
    save_params(params, run_dir / "checkpoints" / f"{STAGE}_start.pkl")

    (run_dir / f"{STAGE}_config.json").write_text(
        json.dumps(
            {
                "stage": STAGE,
                "config_path": str(env.config_path),
                "env": asdict(cfg),
                "network": network_config.metadata(),
                "freq": env.freq,
                "thrust_min": env.action_cfg.thrust_min,
                "thrust_max": env.action_cfg.thrust_max,
                "start": {"run": str(start_dir), "checkpoint": start_checkpoint},
                "opponents": settings["opponents"],
                "feature_stats": {"mean": feature_mean.tolist(), "std": feature_std.tolist()},
                "settings": settings,
            },
            indent=2,
        )
        + "\n"
    )
    initial = evaluate(eval_env, params, final_eval_seeds)
    print(f"[{STAGE}] start policy: {json.dumps(initial)}", flush=True)

    import wandb

    wandb_run = None
    if wandb_project:
        wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=wandb_group,
            name=run_name,
            dir=str(run_dir),
            config=settings,
        )
        wandb_run.log({f"initial/{k}": v for k, v in initial.items()}, step=0)

    updates = iteration_updates(num_updates_per_batch, num_minibatches)
    transitions = batch_size * num_minibatches * unroll_length
    eval_intervals = max(steps // eval_every_steps, 1)
    iterations_per_eval = -(-steps // (eval_intervals * transitions))
    decay = eval_intervals * iterations_per_eval * updates
    freeze = critic_only_iterations * updates
    lr_args = {
        "policy_lr": policy_lr,
        "value_lr": learning_rate,
        "freeze_policy_steps": freeze,
        "decay_steps": max(decay - freeze, 0),
        "final_lr_factor": lr_decay_to,
    }
    policy_schedule, value_schedule = lr_schedules(**lr_args)
    latest: dict[str, Any] = {}
    started = time.time()

    def keep_params(step: int, _make_policy: Any, current: Any) -> None:
        latest["step"], latest["params"] = step, current
        save_params(current, run_dir / "checkpoints" / f"{STAGE}_latest.pkl")

    def progress(step: int, metrics: dict[str, Any]) -> None:
        values = {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}
        is_eval = "eval/episode_reward" in values
        if is_eval:
            values.update(eval_summary(values))
        opt_step = (step // transitions) * updates
        values["lr/policy"] = float(policy_schedule(opt_step))
        values["lr/value"] = float(value_schedule(opt_step))
        if wandb_run is not None:
            wandb_run.log(values, step=step)
        if is_eval:
            print(
                f"[{STAGE}] step {step:>13,d} | win {values['eval/win_rate']:5.1%} | "
                f"finish {values['eval/finish_rate']:5.1%} | "
                f"collision {values['eval/collision_rate']:5.1%} | "
                f"overtakes {values['eval/overtakes']:4.2f} | "
                f"lap {values['eval/lap_time']:5.2f}s | {(time.time() - started) / 60:6.1f} min",
                flush=True,
            )

    exit_code = 1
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
            network_factory=network_config.factory(),
            num_evals=eval_intervals + 1,
            deterministic_eval=True,
            log_training_metrics=True,
            seed=seed,
            progress_fn=progress,
            policy_params_fn=keep_params,
            restore_params=params,
            restore_value_fn=True,
            optimizer_override=separate_lr(max_grad_norm=max_grad_norm, **lr_args),
        )
        save_params(params, run_dir / "checkpoints" / f"{STAGE}_final.pkl")
        report = {"initial": initial, "final": evaluate(eval_env, params, final_eval_seeds)}
        report["steps"] = latest.get("step", steps)
        (run_dir / "final_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[{STAGE}] final: {json.dumps(report['final'])}", flush=True)
        if wandb_run is not None:
            wandb_run.log({f"final/{k}": v for k, v in report["final"].items()}, step=steps)
        exit_code = 0
    finally:
        if wandb_run is not None:
            wandb_run.finish(exit_code=exit_code if sys.exc_info()[0] is None else 1)
    return str(run_dir)


if __name__ == "__main__":
    fire.Fire(train)
