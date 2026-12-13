"""Fine-tune a finished race/anneal policy in the residual sim-to-real plant.

The source run's problem is kept as trained: knob ranges (tilt limit, motor penalty, time
scale), race reward, action limits, reference, observation, network and discount. Only the
plant changes to the residual defaults of ``train``: 20% nominal episodes, residual gain
U(0.9, 1.1) per episode, 20-step residual warmup, and the conservative training rules gate
shrink 1.5 cm, episode-fixed boundary margins up to 10 cm (x) / 8 cm (y), 10 cm floor and
takeoff grace. Evaluation restores the official geometry.

    python -m lsy_drone_racing.control.rl_race.finetune_sim_to_real --source=RUN_DIR

Any other ``train`` option can be passed (e.g. ``--sim_to_real_gate_margin=0.03``).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import fire

from .env_wrapper.env import DEFAULT_CONFIG
from .evaluation import evaluate
from .export import export
from .train import train

RL_DIR = Path(__file__).resolve().parent


def finetune_options(
    source: str, run_name: str | None, seed: int, iterations: int, overrides: dict
) -> dict:
    """``train`` arguments: the source run's settings, the finetune recipe, then overrides."""
    selected = Path(source).expanduser().resolve()
    if selected.is_dir():
        run = selected
        stage = json.loads((run / "final_evaluation.json").read_text())["stage"]
        checkpoint = run / "checkpoints" / f"{stage}_final.pkl"
    else:
        checkpoint, run = selected, selected.parent.parent
        stage = checkpoint.name.split("_", 1)[0]
    if stage not in {"race", "anneal"} or not checkpoint.is_file():
        raise ValueError(f"Choose a finished race or anneal checkpoint, not {checkpoint}")
    config = json.loads((run / f"{stage}_config.json").read_text())
    if config["freq"] != 50:
        raise ValueError("The residual plant requires 50 Hz")
    allowed = inspect.signature(train).parameters
    options = {
        k: v
        for k, v in config["settings"].items()
        if k in allowed and not k.startswith("sim_to_real")
    }
    # The saved reward is the one actually trained (settings may hold None = old default).
    reward = config["env"]["reward"]
    options.update(
        {f"race_{k}": reward[k] for k in ("time", "crash", "gate", "lap", "lap_bonus", "lap_ref")},
        race_ang_vel=reward["ang_vel"],
    )
    # Recipe of the main branch's residual finetunes (768 iterations, low learning rates).
    options.update(
        run_name=run_name or f"{run.name}_residual_s{seed}",
        output_root=str(RL_DIR / "outputs/sim_to_real_finetune"),
        seed=seed,
        start_stage="race",
        continue_race=True,
        start_params=str(checkpoint),
        start_step=0,
        initial_std=0.25,
        anneal_steps=0,
        sim_to_real="residual",
        learning_rate=1e-4,
        policy_lr_after_switch=2e-5,
        lr_decay_to=0.5,
        warmup_iterations=5,
        entropy_cost=0.001,
        intermediate_eval=True,
        save_step_checkpoints=True,
        final_eval_seeds=(610000, 620000, 630000),
        track_config=str(DEFAULT_CONFIG),
        wandb_project=None,
        wandb_entity=None,
        wandb_group=None,
    )
    options.update(overrides)
    transitions = options["batch_size"] * options["num_minibatches"] * options["unroll_length"]
    options.update(
        race_steps=iterations * transitions,
        eval_every_steps=min(128, iterations) * transitions,
        race_eval_every_steps=min(128, iterations) * transitions,
    )
    return options


def run(
    source: str,
    run_name: str | None = None,
    seed: int = 22,
    iterations: int = 768,
    **overrides: Any,
) -> str:
    """Fine-tune, evaluate (residual mixture and plain simulation) and export into the run.

    ``source`` is a run directory (its final evaluated stage) or a ``checkpoints/*_final.pkl``.
    The budget is ``iterations`` PPO iterations at the source's PPO sizes.
    """
    options = finetune_options(source, run_name, seed, iterations, overrides)
    print(
        f"Fine-tune {options['start_params']} -> {options['run_name']}: {iterations} PPO "
        f"iterations ({options['race_steps']:,} transitions), knob tilt "
        f"{options['aggr_tilt_deg']} motor {options['aggr_motor_penalty']}",
        flush=True,
    )
    run_dir = train(**options)
    evaluate(
        run_dir,
        stage="race",
        episodes=options["final_eval_episodes"],
        seeds=options["final_eval_seeds"],
        batch_size=options["final_eval_batch_size"],
        device=options["device"],
        sim_to_real="none",
        report_name="nominal",
        levels=tuple(options["aggr_eval_levels"]),
    )
    export(run_dir, stage="race", destination=str(Path(run_dir) / "exported"))
    return run_dir


if __name__ == "__main__":
    fire.Fire(run)
