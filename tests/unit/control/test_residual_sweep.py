"""Validate the ten residual recipes and W&B plumbing without starting a fit."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest
import yaml

from lsy_drone_racing.control.rl_race import sweep
from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import model
from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import sweep as residual
from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.train import horizon_for_epoch

YAML = residual.RL_DIR / "sweeps/residual_model.yaml"


def recipes() -> list[dict]:
    """Expand only the explicitly enumerated experiments, as the agent does."""
    spec = yaml.safe_load(YAML.read_text())
    common = {
        key: value["value"] for key, value in spec["parameters"].items() if key != "experiment"
    }
    return [dict(common, experiment=e) for e in spec["parameters"]["experiment"]["values"]]


def test_grid_has_ten_fair_distinct_recipes_and_both_curricula() -> None:
    spec = yaml.safe_load(YAML.read_text())
    assert spec["run_cap"] == 10
    assert spec["metric"] == dict(name="validation/best_score", goal="minimize")
    assert f"python -m {residual.__name__} &" in spec["command"][-1]
    assert spec["command"][-1].endswith("wait $! || kill -TERM $PPID")  # failed run stops agent
    assert all("value" in v for k, v in spec["parameters"].items() if k != "experiment")
    combinations = set()
    schedules = set()
    for config in recipes():
        cfg, data, device, _, _ = residual.trial_config(config)
        assert data == residual.ROOT / "single_residual_data"
        assert device == "gpu"
        assert (cfg.seed, cfg.epochs, cfg.chunk_steps, cfg.batch_size) == (22, 100, 100, 4)
        assert cfg.validation_horizons == (1, 10, 50)
        assert cfg.selection_horizon == 50
        network = model.ModelConfig(hidden_size=cfg.hidden_size, num_layers=cfg.num_layers)
        assert network.num_layers in (1, 2)
        schedules.add(cfg.horizon_schedule)
        combinations.add(
            (
                cfg.hidden_size,
                cfg.num_layers,
                cfg.horizon_schedule,
                cfg.rollout_steps,
                cfg.learning_rate,
            )
        )
        endpoints = horizon_for_epoch(cfg, 0), horizon_for_epoch(cfg, cfg.epochs - 1)
        if cfg.horizon_schedule == "grow":
            assert endpoints == (1, cfg.rollout_steps)
        elif cfg.horizon_schedule == "shrink":
            assert endpoints == (cfg.rollout_steps, 1)
    assert len(combinations) == 10
    assert schedules == {"fixed", "grow", "shrink"}


@pytest.mark.parametrize(
    "change",
    [
        dict(policy_layers=[256]),
        dict(num_layers=0),
        dict(device="cuda"),
        dict(upload_checkpoint="yes"),
    ],
)
def test_invalid_residual_arguments_fail_before_fit(change: dict) -> None:
    with pytest.raises(ValueError):
        residual.trial_config(change)


def test_launcher_reuses_machine_paths_and_dry_run_never_executes(
    monkeypatch: Any, tmp_path: Path, capsys: Any
) -> None:
    monkeypatch.setattr(sweep, "RL_DIR", tmp_path)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Dry-run executed a subprocess or trial")

    monkeypatch.setattr(sweep.subprocess, "call", forbidden)
    monkeypatch.setattr(residual, "run_trial", forbidden)
    residual.main(["--machine", "9-2-3", "--create", str(YAML), "--dry-run"])
    assert str(tmp_path / "sweeps/wandb-9-2-3") in capsys.readouterr().out
    residual.main(["--machine", "9-2-3", "--sweep", "team/project/id", "--count", "2", "--dry-run"])
    assert "agent --count 2 team/project/id" in capsys.readouterr().out


def test_agent_dispatches_residual_instead_of_ppo(monkeypatch: Any) -> None:
    calls = []
    monkeypatch.setattr(residual, "run_trial", lambda: calls.append("residual"))
    monkeypatch.setattr(sweep, "run_trial", lambda: pytest.fail("PPO trial started"))
    residual.main([])
    assert calls == ["residual"]


def test_mocked_trial_saves_under_wrapper_and_uploads_best_weights(
    monkeypatch: Any, tmp_path: Path
) -> None:
    logged, artifacts, finished = [], [], []
    run = SimpleNamespace(
        id="run123",
        sweep_id="sweep123",
        config=recipes()[3],
        summary={},
        log=lambda values, **kw: logged.append((values, kw)),
        log_artifact=artifacts.append,
        finish=lambda exit_code: finished.append(exit_code),
    )
    output_root = tmp_path / "wrapper/outputs"
    monkeypatch.setattr(residual, "OUTPUT_ROOT", output_root)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "sweeps/wandb-9-2-3"))
    monkeypatch.setenv("RL_RACE_MACHINE", "9-2-3")
    monkeypatch.setattr(residual.wandb, "init", lambda **kw: run)
    monkeypatch.setattr(residual, "ResidualDataset", lambda path: path)
    monkeypatch.setattr(
        residual.wandb,
        "Artifact",
        lambda *args, **kw: SimpleNamespace(
            files=[], add_file=lambda path: files.append(Path(path))
        ),
    )
    files = []

    def fake_fit(data: Any, output: Path, cfg: Any, device: str, *, on_epoch: Any) -> None:
        assert cfg.num_layers == 2
        assert output.is_relative_to(output_root)
        assert device == "gpu"
        on_epoch(
            dict(
                epoch=1,
                train_loss=2.0,
                training_horizon_steps=1,
                validation_score=1.5,
                best_validation_score=1.5,
                validation={"50": {"flight_weighted": {"position_rmse_m": 0.1}}},
            )
        )
        # A labelled synthetic checkpoint, no optimizer or real training invocation.
        network = model.ModelConfig(8, num_layers=2)
        model.save_checkpoint(
            output,
            model.initialize(network, jax.random.PRNGKey(1)),
            jnp.zeros(20),
            jnp.ones(20),
            network,
            dict(
                trained=True,
                test_fixture=True,
                best_validation_loss=1.5,
                epochs=1,
                dataset_manifest_sha256="fixture",
            ),
        )
        for suffix in (".config.json", ".training.json"):
            output.with_suffix(suffix).write_text("{}\n")

    monkeypatch.setattr(residual, "fit", fake_fit)
    residual.run_trial()
    assert finished == [0]
    assert run.summary["training_complete"]
    assert run.summary["validation/best_score"] == 1.5
    assert logged[0][0]["validation/h50/position_rmse_m"] == 0.1
    assert logged[0][1] == dict(step=1)
    assert len(artifacts) == 1 and len(files) == 4
    manifest = json.loads((Path(run.summary["output_dir"]) / "trial_manifest.json").read_text())
    assert manifest["machine"] == "9-2-3"
    assert not manifest["test_split_used"]


def test_failed_fit_marks_run_failed(monkeypatch: Any, tmp_path: Path) -> None:
    finished = []
    run = SimpleNamespace(
        config=recipes()[0],
        id="failed",
        sweep_id="sweep",
        summary={},
        finish=lambda exit_code: finished.append(exit_code),
    )
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setattr(residual, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(residual.wandb, "init", lambda **kw: run)
    monkeypatch.setattr(residual, "ResidualDataset", lambda path: path)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("fit failed")

    monkeypatch.setattr(residual, "fit", broken)
    with pytest.raises(RuntimeError, match="fit failed"):
        residual.run_trial()
    assert finished == [1]
    assert run.summary["training_complete"] is False
