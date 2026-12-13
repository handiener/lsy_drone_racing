"""Stage evaluation controls must preserve reward switching and final evaluation."""

import functools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import wandb

from lsy_drone_racing.control.rl_race import evaluation
from lsy_drone_racing.control.rl_race import train as training


@pytest.mark.parametrize("intermediate_eval", [False, True])
@pytest.mark.parametrize("stage_intervals", ["defaults", "pretrain_only", "explicit"])
@pytest.mark.parametrize("reference_path", ["hermite", "dynamic"])
def test_stage_evaluation_and_reward_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    intermediate_eval: bool,
    stage_intervals: str,
    reference_path: str,
):
    """Pretrain can switch with the flag off; race/anneal obey it, final eval still runs."""
    calls = []
    schedules = []
    final_calls = []
    monkeypatch.setattr(wandb, "run", None)
    monkeypatch.setattr(
        training,
        "RaceEnv",
        lambda n, cfg, **kwargs: SimpleNamespace(
            freq=50, action_cfg=SimpleNamespace(thrust_min=0.1, thrust_max=0.8)
        ),
    )

    def fake_train(**kwargs: Any) -> tuple:
        calls.append(kwargs["run_evals"])
        schedules.append((kwargs["num_evals"], kwargs["eval_every_steps"]))
        kwargs["policy_params_fn"](100, None, (1, 2, 3))
        if len(calls) == 1:
            assert kwargs["run_evals"]
            kwargs["progress_fn"](
                100,
                {
                    "eval/episode_reward": 1.0,
                    "eval/episode_official_done": 1.0,
                    "eval/episode_success": 1.0,
                    "eval/episode_lap_time": 3.0,
                },
            )
        return None, (1, 2, 3), {}

    monkeypatch.setattr(training.ppo, "train", fake_train)
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **kw: final_calls.append(kw) or {})
    run = training.train(
        output_root=str(tmp_path),
        run_name="stage_eval",
        intermediate_eval=intermediate_eval,
        pretrain_eval_every_steps=20_000_000 if stage_intervals != "defaults" else None,
        race_eval_every_steps=800_000_000 if stage_intervals == "explicit" else None,
        anneal_steps=1_600_000_000,
        reference_path=reference_path,
    )
    assert calls == [True, intermediate_eval, intermediate_eval]
    # Race/anneal retain exactly the old training chunks and budget rounding. Only their
    # evaluation rollouts are skipped; pretrain can check its switching threshold more often.
    expected = {
        "defaults": [(26, 80_000_000), (151, 1_600_000_000), (21, 1_600_000_000)],
        "pretrain_only": [(101, 20_000_000), (151, 400_000_000), (21, 400_000_000)],
        "explicit": [(101, 20_000_000), (151, 800_000_000), (21, 800_000_000)],
    }
    assert schedules == expected[stage_intervals]
    stages = json.loads((tmp_path / "stage_eval" / "stages.json").read_text())
    assert [s["stage"] for s in stages] == ["pretrain", "race", "anneal"]
    assert stages[0]["switched_on_success"]
    assert len(final_calls) == 1
    assert final_calls[0]["stage"] == "anneal"
    assert run == str(tmp_path / "stage_eval")
    for stage in ("pretrain", "race", "anneal"):
        config = json.loads((Path(run) / f"{stage}_config.json").read_text())
        assert config["env"]["reference_path"] == reference_path
        assert config["config_path"] == str(Path(run) / "track.toml")
        assert len(config["track_gate_order"]) == 23
        assert config["track_gate_order"][-1] == -2
    assert (Path(run) / "track.toml").read_bytes() == training.DEFAULT_CONFIG.read_bytes()


@pytest.mark.parametrize("name", ["pretrain_eval_every_steps", "race_eval_every_steps"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_stage_interval_does_not_create_run(tmp_path: Path, name: str, value: int):
    with pytest.raises(ValueError, match=name):
        training.train(output_root=str(tmp_path), run_name="invalid", **{name: value})
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("upload", [None, False])
def test_standalone_backs_up_weights_before_final_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upload: bool | None
) -> None:
    """A failed evaluation must not lose a completed stage's default cloud backup."""
    attachments, artifacts, finished = [], [], []
    run = SimpleNamespace(
        id="standalone",
        summary={},
        log=lambda *a, **kw: None,
        log_artifact=artifacts.append,
        finish=lambda exit_code: finished.append(exit_code),
    )
    monkeypatch.setattr(wandb, "run", None)
    monkeypatch.setattr(wandb, "init", lambda **kw: run)
    monkeypatch.setattr(
        wandb,
        "Artifact",
        lambda *a, **kw: SimpleNamespace(add_file=lambda p: attachments.append(Path(p))),
    )
    monkeypatch.setattr(
        training,
        "RaceEnv",
        lambda *a, **kw: SimpleNamespace(
            freq=50, action_cfg=SimpleNamespace(thrust_min=0.1, thrust_max=0.8)
        ),
    )

    def ppo(**kwargs: Any) -> tuple:
        kwargs["policy_params_fn"](4, None, (1, 2, 3))
        return None, (1, 2, 3), {}

    def evaluate(*args: Any, **kwargs: Any) -> dict:
        if upload is None:
            assert len(artifacts) == 1
            assert run.summary["checkpoint_uploaded"]
        raise RuntimeError("final evaluation failed")

    monkeypatch.setattr(training.ppo, "train", ppo)
    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    source = tmp_path / "source.pkl"
    training.save_params((1, 2, 3), source)
    with pytest.raises(RuntimeError, match="final evaluation failed"):
        training.train(
            output_root=str(tmp_path),
            run_name="backup",
            start_stage="race",
            start_params=str(source),
            continue_race=True,
            race_steps=4,
            num_envs=2,
            batch_size=2,
            num_minibatches=1,
            unroll_length=2,
            wandb_project="offline-test",
            **({} if upload is None else dict(upload_checkpoint=upload)),
        )
    assert finished == [1]
    assert len(artifacts) == (1 if upload is None else 0)
    if upload is None:
        assert {p.name for p in attachments} >= {
            "race_final.pkl",
            "race_config.json",
            "stages.json",
            "track.toml",
        }
        assert all(p.is_file() for p in attachments)


def test_residual_finetune_keeps_source_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Finetune inherits reward, knob and PPO settings, but takes the residual plant defaults."""
    from lsy_drone_racing.control.rl_race import finetune_sim_to_real as finetune

    run = tmp_path / "source_s1"
    (run / "checkpoints").mkdir(parents=True)
    for stage in ("pretrain", "anneal"):
        training.save_params((1, 2, 3), run / "checkpoints" / f"{stage}_final.pkl")
    (run / "final_evaluation.json").write_text(json.dumps({"stage": "anneal"}))
    settings = dict(
        discounting=0.99,
        aggr_tilt_deg=[45, 90],
        aggr_motor_penalty=[0.3, 0],
        aggr_eval_levels=[0.0, 1.0],
        race_ang_vel=None,
        batch_size=8,
        num_minibatches=4,
        unroll_length=2,
        final_eval_episodes=16,
        final_eval_batch_size=8,
        device="cpu",
        sim_to_real_gate_margin=0.0,
        sim_to_real_boundary_margin_x=0.0,
        root="not a train option",
    )
    reward = dict(time=0.05, crash=20.0, gate=5.0, lap=10.0, lap_bonus=0.0, lap_ref=4.0)
    config = dict(freq=50, settings=settings, env=dict(reward=dict(reward, ang_vel=0.007)))
    (run / "anneal_config.json").write_text(json.dumps(config))
    calls = {}

    @functools.wraps(training.train)  # keeps the signature that filters inherited settings
    def fake_train(**kwargs: Any) -> str:
        calls["train"] = kwargs
        return "out"

    monkeypatch.setattr(finetune, "train", fake_train)
    monkeypatch.setattr(finetune, "evaluate", lambda *a, **kw: calls.setdefault("eval", kw))
    monkeypatch.setattr(finetune, "export", lambda *a, **kw: calls.setdefault("export", kw))

    assert finetune.run(str(run), iterations=3, num_minibatches=2) == "out"
    options = calls["train"]
    assert options["start_params"] == str(run / "checkpoints/anneal_final.pkl")
    assert options["start_stage"] == "race" and options["continue_race"]
    assert options["sim_to_real"] == "residual" and options["anneal_steps"] == 0
    assert not {"sim_to_real_gate_margin", "sim_to_real_boundary_margin_x", "root"} & set(options)
    assert options["discounting"] == 0.99 and options["aggr_tilt_deg"] == [45, 90]
    assert options["race_ang_vel"] == 0.007 and options["race_gate"] == 5.0
    assert options["race_steps"] == 3 * 8 * 2 * 2  # the override changes the iteration size
    assert options["run_name"] == "source_s1_residual_s22"
    assert calls["eval"]["sim_to_real"] == "none" and calls["eval"]["levels"] == (0.0, 1.0)
    assert calls["export"]["destination"] == "out/exported"
    # Conservative training geometry comes from the train defaults.
    defaults = {
        k: v.default for k, v in finetune.inspect.signature(training.train).parameters.items()
    }
    assert defaults["sim_to_real_gate_margin"] == 0.015
    assert (
        defaults["sim_to_real_boundary_margin_x"],
        defaults["sim_to_real_boundary_margin_y"],
    ) == (0.10, 0.08)
    with pytest.raises(ValueError, match="race or anneal"):
        finetune.run(str(run / "checkpoints/pretrain_final.pkl"))
