"""Sweep adapter runs one trial and attaches reproducible outputs without network calls."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lsy_drone_racing.control.rl_race import sweep
from lsy_drone_racing.control.rl_race import train as training


@pytest.mark.parametrize(
    ("name", "runs", "race_iterations", "anneal_iterations"),
    [
        ("aggressiveness_small", 14, 1000, 0),
        ("aggressiveness_large", 60, 3000, 400),
        ("aggressiveness_dynamic", 16, 1800, 0),
    ],
)
def test_aggressiveness_sweep_recipes_are_valid_train_arguments(
    name: str, runs: int, race_iterations: int, anneal_iterations: int
):
    from lsy_drone_racing.control.rl_race.env_wrapper.aggressiveness import AggressivenessConfig

    config = yaml.safe_load((sweep.RL_DIR / f"sweeps/{name}.yaml").read_text())
    params = config["parameters"]
    recipes = params["experiment"]["values"]
    seeds = params["seed"].get("values", [None])
    assert len(recipes) * len(seeds) == config["run_cap"] == runs
    assert len({r["name"] for r in recipes}) == len(recipes)
    assert "pixi" not in config["command"]  # worktrees share the main checkout's environment
    assert "XLA_CLIENT_MEM_FRACTION=0.9" in config["command"]  # JAX caps at 75% by default
    assert config["command"][-1].endswith("wait $! || kill -TERM $PPID")  # failed run stops agent
    fixed = {k: v["value"] for k, v in params.items() if "value" in v}
    transitions = 4096 * 32 * 32  # train.py defaults: batch, minibatches, unroll
    assert fixed["race_steps"] == race_iterations * transitions
    assert fixed.get("anneal_steps", 0) == anneal_iterations * transitions
    tilt = fixed.pop("tilt_limit_deg")
    fixed.pop("sweep_trial_count", None)  # consumed by the sweep adapter
    fixed.update(roll_limit_deg=tilt, pitch_limit_deg=tilt)
    names = {
        "aggr_tilt_deg": "tilt_deg",
        "aggr_motor_penalty": "motor_penalty",
        "aggr_time_scale": "time_scale",
        "aggr_progress_speed": "progress_speed",
        "aggr_endpoint_prob": "endpoint_prob",
    }
    for recipe in recipes:
        args = {**fixed, **{k: v for k, v in recipe.items() if k != "name"}}
        assert set(args) <= set(inspect.signature(training.train).parameters)
        AggressivenessConfig(
            **{
                names[k]: tuple(v) if isinstance(v, list) else v
                for k, v in args.items()
                if k in names
            }
        )


class WandbSummary(dict):
    """Match W&B's mapping-only update signature."""

    def update(self, values: dict) -> None:
        """Update summary values using W&B's mapping-only API."""
        super().update(values)


@pytest.mark.parametrize(
    "budget,enabled,uploaded",
    [(None, True, True), (50, True, True), (1e-12, True, False), (None, False, False)],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_trial_forwards_config_and_publishes_final_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    budget: float | None,
    enabled: bool,
    uploaded: bool,
    grouped: bool,
):
    calls = {}
    checkpoint = tmp_path / "race_final.pkl"
    checkpoint.write_bytes(b"test")
    report = {
        "stage": "race",
        "success_rate": 0.8,
        "mean_success_time": 4.0,
        "checkpoint": str(checkpoint),
        "per_level": {"0.0": {"success_rate": 0.9}, "1.0": {"success_rate": 0.8}},
    }
    (tmp_path / "final_evaluation.json").write_text(json.dumps(report))
    (tmp_path / "race_config.json").write_text("{}")
    (tmp_path / "stages.json").write_text("[]")

    def train(
        seed: int = 0,
        policy_layers: tuple[int, ...] = (256,),
        run_name: str | None = None,
        wandb_project: str | None = None,
        output_root: str | None = None,
        roll_limit_deg: float | None = None,
        pitch_limit_deg: float | None = None,
        pretrain_eval_every_steps: int | None = None,
        race_eval_every_steps: int | None = None,
        reference_path: str = "hermite",
    ) -> str:
        calls.update(seed=seed, policy_layers=policy_layers, run_name=run_name)
        assert roll_limit_deg == pitch_limit_deg == 75
        assert pretrain_eval_every_steps == 80_000_000
        assert race_eval_every_steps == (1_600_000_000 if grouped else 800_000_000)
        assert output_root.endswith("sweeps/standalone/runs")
        assert reference_path == "dynamic"
        return str(tmp_path)

    logs, attachments, finished = [], [], []
    run = SimpleNamespace(
        config={
            "seed": 3,
            "policy_layers": [32, 32],
            "cloud_checkpoint_budget_gb": budget,
            "tilt_limit_deg": 75,
            "pretrain_eval_every_steps": 80_000_000,
            "race_eval_every_steps": 800_000_000,
            "reference_path": "dynamic",
        },
        id="offline-test",
        log=lambda x: logs.append(x),
        summary=WandbSummary(),
        log_artifact=lambda x: None,
        finish=lambda exit_code: finished.append(exit_code),
    )
    if budget is None:
        run.config.pop("cloud_checkpoint_budget_gb")
        run.config["sweep_trial_count"] = 20_000_000_000  # 80 GB; no implicit upload cap.
    if not enabled:
        run.config["upload_checkpoint"] = False
    if grouped:
        run.config["experiment"] = {
            "name": "tilt75",
            "tilt_limit_deg": run.config.pop("tilt_limit_deg"),
            "race_eval_every_steps": 1_600_000_000,
        }
    monkeypatch.setattr(training, "train", train)
    monkeypatch.setattr(sweep.wandb, "init", lambda **kwargs: run)
    monkeypatch.setattr(
        sweep.wandb,
        "Artifact",
        lambda *a, **k: SimpleNamespace(add_file=lambda p: attachments.append(p)),
    )
    sweep.run_trial()
    assert calls == {"seed": 3, "policy_layers": (32, 32), "run_name": "offline-test_s3"}
    manifest = json.loads((tmp_path / "trial_manifest.json").read_text())
    assert manifest["experiment"] == ("tilt75" if grouped else None)
    if grouped:
        assert run.summary["experiment"] == "tilt75"
    assert logs[0]["final/success_rate"] == 0.8
    assert logs[0]["final/a0/success_rate"] == 0.9 and logs[0]["final/a1/success_rate"] == 0.8
    assert (str(checkpoint) in attachments) == uploaded
    assert len(attachments) == (4 if uploaded else 3)
    assert run.summary["checkpoint_uploaded"] == uploaded
    assert run.summary["checkpoint_bytes"] == len(b"test")
    assert run.summary["estimated_sweep_checkpoint_gb"] == (
        len(b"test") * run.config.get("sweep_trial_count", 1) / 1e9
    )
    assert run.summary["training_complete"] and finished == [0]


def test_trial_failure_is_reported_to_wandb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    finished = []
    run = SimpleNamespace(
        config={},
        id="failed",
        summary=WandbSummary(),
        finish=lambda exit_code: finished.append(exit_code),
    )
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setattr(sweep.wandb, "init", lambda **kwargs: run)

    def broken_train(
        output_root: str | None = None,
        run_name: str | None = None,
        wandb_project: str | None = None,
    ):
        raise RuntimeError("training or evaluation failed")

    monkeypatch.setattr(training, "train", broken_train)
    with pytest.raises(RuntimeError, match="training or evaluation failed"):
        sweep.run_trial()
    assert finished == [1]


def test_machine_directories_are_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(sweep, "RL_DIR", tmp_path)
    a = sweep.machine_environment("9-3-2")
    b = sweep.machine_environment("9-3-3")
    for key in ("WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR"):
        assert a[key] != b[key]
        assert Path(a[key]).is_dir()
    assert a["RL_RACE_MACHINE"] == "9-3-2"
    with pytest.raises(ValueError):
        sweep.machine_environment("../../escape")


def test_default_entrypoint_runs_assigned_trial(monkeypatch: pytest.MonkeyPatch):
    calls = []
    monkeypatch.setattr(sweep, "run_trial", lambda: calls.append(True))
    sweep.main([])
    assert calls == [True]


def test_launcher_preserves_machine_and_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(sweep, "RL_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(sweep.subprocess, "call", lambda cmd, **kw: calls.append((cmd, kw)) or 0)
    with pytest.raises(SystemExit) as result:
        sweep.main(
            ["--machine", "9-3-2", "--sweep", "team/project/id", "--hours", "10", "--count", "3"]
        )
    assert result.value.code == 0
    cmd, options = calls[0]
    assert cmd[:4] == ["timeout", "--signal=INT", "--kill-after=120s", "10.0h"]
    assert cmd[-4:] == ["agent", "--count", "3", "team/project/id"]
    assert options["env"]["RL_RACE_MACHINE"] == "9-3-2"


def test_create_sweep_resolves_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(sweep, "RL_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(sweep.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    with pytest.raises(SystemExit) as result:
        sweep.main(["--machine", "9-3-2", "--create", "grid.yaml"])
    assert result.value.code == 0
    assert calls[0][-4:] == [
        "sweep",
        "--project",
        "lsy-drone-racing",
        str(sweep.Path("grid.yaml").resolve()),
    ]


@pytest.mark.parametrize("args", [["--machine", "9-3-2"], ["--sweep", "team/project/id"]])
def test_incomplete_launcher_cannot_start_a_trial(args: list[str]):
    with pytest.raises(SystemExit) as result:
        sweep.main(args)
    assert result.value.code == 2
