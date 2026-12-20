"""Create/join machine-isolated W&B sweeps, or execute an agent-assigned trial."""

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import wandb

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]


def run_trial() -> None:
    """Train one configuration assigned by the cloud agent and publish its results."""
    from lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.train import _train as train

    directory = Path(os.environ.get("WANDB_DIR", str(RL_DIR / "outputs")))
    directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(dir=str(directory))
    exit_code = 1
    try:
        run.summary["machine"] = os.environ.get("RL_RACE_MACHINE", "unlabelled")
        args = dict(run.config)
        experiment = dict(args.pop("experiment", {}))
        experiment_name = experiment.pop("name", None)
        args.update(experiment)
        if experiment_name:
            run.summary["experiment"] = experiment_name
        config_file = args.pop("config_file", None)
        if config_file:
            import yaml

            configured = yaml.safe_load(Path(config_file).expanduser().read_text())
            if not isinstance(configured, dict) or "config_file" in configured:
                raise ValueError("config_file must contain training arguments without nested files")
            # Merge explicit trial values before train sees them, including Python defaults.
            args = {**configured, **args}
        upload_checkpoint = args.pop("upload_checkpoint", True)
        unknown = set(args) - set(inspect.signature(train).parameters)
        if unknown:
            raise ValueError(f"Unknown train parameters: {sorted(unknown)}")
        sweep_id = getattr(run, "sweep_id", None) or "standalone"
        parent = Path(args.pop("output_root", None) or RL_DIR / "outputs")
        args["output_root"] = str(parent / "sweeps" / sweep_id / "runs")
        args["run_name"] = f"{run.id}_s{args.get('seed', 0)}"
        args["wandb_project"] = None  # This entrypoint owns the single W&B run.
        output = Path(train(**args))
        manifest = dict(
            sweep_id=sweep_id,
            experiment=experiment_name,
            run_id=run.id,
            seed=args.get("seed", 0),
            machine=os.environ.get("RL_RACE_MACHINE", "unlabelled"),
            config=args,
            config_file=config_file,
            output_dir=str(output),
        )
        (output / "trial_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        report = json.loads((output / "final_evaluation.json").read_text())
        run.summary["output_dir"] = str(output)
        for agent in ("agent0", "agent1"):
            for level, values in report[agent]["per_level"].items():
                run.summary.update({f"final/{agent}_a{level}_{k}": v for k, v in values.items()})
        # One number to rank runs: completed races of both agents at every knob level.
        run.summary["final/success"] = (
            report["agent0"]["success"] + report["agent1"]["success"]
        ) / 2
        artifact = wandb.Artifact(f"final-{run.id}", type="model")
        for name in ("settings.json", "final_evaluation.json", "evaluations.jsonl", "track.toml"):
            artifact.add_file(str(output / name))
        if upload_checkpoint:
            for agent in ("agent0", "agent1"):
                artifact.add_file(str(output / "checkpoints" / f"{agent}_final.pkl"))
        run.summary["checkpoint_uploaded"] = bool(upload_checkpoint)
        run.log_artifact(artifact)
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)


def machine_environment(machine: str) -> dict[str, str]:
    """Create machine-specific SDK, agent, cache and artifact directories."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", machine):
        raise ValueError("Machine name must contain only letters, digits, _, - or .")
    base = RL_DIR / "sweeps" / f"wandb-{machine}"
    env = dict(os.environ)
    for name, path in {
        "WANDB_DIR": base,
        "WANDB_CACHE_DIR": base / "cache",
        "WANDB_DATA_DIR": base / "staging",
        "WANDB_ARTIFACT_DIR": base / "artifacts",
    }.items():
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(
        RL_RACE_MACHINE=machine,
        WANDB_MODE="online",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        SCIPY_ARRAY_API="1",
    )
    return env


def main(argv: list[str] | None = None) -> None:
    """Join one existing cloud sweep or create its configuration exactly once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", help="Unique machine/agent label, e.g. 9-3-2")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sweep", help="ENTITY/PROJECT/SWEEP_ID shared by all machines")
    action.add_argument("--create", help="YAML file; create once, then copy its sweep ID")
    parser.add_argument("--project", default="lsy-drone-racing")
    parser.add_argument(
        "--count", type=int, help="Maximum trials on this agent, not the whole sweep"
    )
    parser.add_argument("--hours", type=float, help="Wall time limit; interrupts the last trial")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.create and not args.sweep:
        if args.machine or args.count is not None or args.hours is not None or args.dry_run:
            parser.error("Use --create or --sweep with launcher options")
        run_trial()  # Existing sweep YAMLs invoke this module without arguments.
        return
    if not args.machine:
        parser.error("--machine is required with --create or --sweep")
    if (args.count is not None and args.count < 1) or (args.hours is not None and args.hours <= 0):
        parser.error("count and hours must be positive")
    env = machine_environment(args.machine)
    cmd = [sys.executable, "-m", "wandb"]
    if args.create:
        cmd += ["sweep", "--project", args.project, str(Path(args.create).resolve())]
    else:
        cmd += ["agent"]
        if args.count:
            cmd += ["--count", str(args.count)]
        cmd += [args.sweep]
        if args.hours:
            cmd = ["timeout", "--signal=INT", "--kill-after=120s", f"{args.hours}h", *cmd]
    print(f"Machine: {args.machine}; W&B directory: {env['WANDB_DIR']}", flush=True)
    print("Command:", " ".join(cmd), flush=True)
    if not args.dry_run:
        raise SystemExit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
