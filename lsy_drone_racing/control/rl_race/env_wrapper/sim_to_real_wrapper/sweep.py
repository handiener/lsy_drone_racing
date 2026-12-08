"""Create/join the single-CF2 residual sweep using the existing machine directories."""

import os
import re
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import wandb

from ...sweep import RL_DIR, ROOT
from ...sweep import main as launch
from . import model
from .data import ResidualDataset
from .train import DEFAULT_DATA, TrainConfig, fit, write_report

OUTPUT_ROOT = RL_DIR / "env_wrapper/sim_to_real_wrapper/outputs"


def trial_config(config: Any) -> tuple[TrainConfig, Path, str, bool, str]:
    """Expand one explicit recipe without accepting policy-training parameters."""
    args = dict(config)
    experiment = dict(args.pop("experiment", {}))
    name = experiment.pop("name", "residual")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Experiment name must contain only letters, digits, _, - or .")
    args.update(experiment)
    data = Path(args.pop("data", DEFAULT_DATA))
    if not data.is_absolute():
        data = ROOT / data
    device = args.pop("device", "gpu")
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be cpu or gpu")
    upload = args.pop("upload_checkpoint", True)
    if not isinstance(upload, bool):
        raise ValueError("upload_checkpoint must be a boolean")
    unknown = set(args) - {field.name for field in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown residual training parameters: {sorted(unknown)}")
    if "validation_horizons" in args:
        args["validation_horizons"] = tuple(args["validation_horizons"])
    return TrainConfig(**args), data, device, upload, name


def epoch_metrics(row: dict) -> dict:
    """Publish the same fixed-horizon metrics for every architecture and curriculum."""
    result = {
        "epoch": row["epoch"],
        "train/loss": row["train_loss"],
        "train/horizon_steps": row["training_horizon_steps"],
        "validation/score": row["validation_score"],
        "validation/best_score": row["best_validation_score"],
    }
    for horizon, report in row["validation"].items():
        for key, value in report["flight_weighted"].items():
            result[f"validation/h{horizon}/{key}"] = value
    return result


def run_trial() -> None:
    """Fit only the residual assigned by W&B; retain its best validation checkpoint."""
    directory = Path(os.environ.get("WANDB_DIR", str(OUTPUT_ROOT / "wandb")))
    directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(dir=str(directory))
    exit_code = 1
    run.summary["training_complete"] = False
    try:
        cfg, data, device, upload, name = trial_config(run.config)
        sweep_id = getattr(run, "sweep_id", None) or "standalone"
        output = OUTPUT_ROOT / "sweeps" / sweep_id / "runs" / f"{run.id}_{name}"
        checkpoint = output / "residual.npz"
        machine = os.environ.get("RL_RACE_MACHINE", "unlabelled")
        manifest = dict(
            sweep_id=sweep_id,
            run_id=run.id,
            experiment=name,
            machine=machine,
            training=asdict(cfg),
            data=str(data),
            device=device,
            checkpoint=str(checkpoint),
            selection="minimum fixed-horizon flight-weighted validation prediction loss",
            test_split_used=False,
        )
        write_report(output / "trial_manifest.json", manifest)
        run.summary.update(dict(machine=machine, experiment=name, output_dir=str(output)))
        run.name = f"{name}_{run.id}"

        def log_epoch(row: dict) -> None:
            run.log(epoch_metrics(row), step=row["epoch"])

        fit(ResidualDataset(data), checkpoint, cfg, device, on_epoch=log_epoch)
        parameters, _, _, network, metadata = model.load_checkpoint(checkpoint)
        best = metadata["best_validation_loss"]
        manifest.update(
            dataset_manifest_sha256=metadata["dataset_manifest_sha256"],
            best_epoch=metadata["epochs"],
            best_validation_score=best,
        )
        write_report(output / "trial_manifest.json", manifest)
        run.summary.update(
            {
                "checkpoint": str(checkpoint),
                "best_epoch": metadata["epochs"],
                "validation/best_score": best,
                "model/hidden_size": network.hidden_size,
                "model/num_layers": network.num_layers,
                "model/parameters": sum(value.size for value in parameters.values()),
                "checkpoint_uploaded": upload,
            }
        )
        artifact = wandb.Artifact(f"residual-{run.id}", type="model")
        if upload:
            artifact.add_file(str(checkpoint))
        for path in (
            checkpoint.with_suffix(".config.json"),
            checkpoint.with_suffix(".training.json"),
            output / "trial_manifest.json",
        ):
            artifact.add_file(str(path))
        run.log_artifact(artifact)
        run.summary["training_complete"] = True
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)


def main(argv: list[str] | None = None) -> None:
    """Use the PPO launcher's machine isolation and create/join flags for residuals."""
    launch(argv, trial_runner=run_trial)


if __name__ == "__main__":
    main()
