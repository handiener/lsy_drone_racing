"""Fine-tuning must keep each selected policy's problem and use its actual final stage."""

import json
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest
import wandb

from lsy_drone_racing.control.rl_race import finetune_sim_to_real as finetune
from lsy_drone_racing.control.rl_race import train as training
from lsy_drone_racing.control.rl_race.network import NetworkConfig, reset_policy_std


@pytest.mark.parametrize(
    "reference,stage,tilt", [("hermite", "anneal", 80), ("dynamic", "race", 85)]
)
@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize(
    "rule_options",
    [
        {},
        dict(
            sim_to_real_max_tilt_deg=85,
            sim_to_real_motor_free_fraction=0.9,
            sim_to_real_motor_penalty=0.1,
            race_ang_vel=0.01,
        ),
    ],
)
def test_selected_model_keeps_problem_and_final_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    stage: str,
    tilt: int,
    from_file: bool,
    rule_options: dict,
):
    source = tmp_path / "selected_model_s2"
    (source / "checkpoints").mkdir(parents=True)
    checkpoint = source / "checkpoints" / f"{stage}_final.pkl"
    checkpoint.touch()
    # Recorded absolute paths can be stale after moving a run into the league pool.
    (source / "final_evaluation.json").write_text(
        json.dumps(dict(stage=stage, checkpoint="/old/location/anneal_final.pkl"))
    )
    cfg = training.env_config(
        "race", tilt, tilt, 70, 0.75, 1250, race_reward={"time": 0.025}, reference_path=reference
    )
    (source / f"{stage}_config.json").write_text(
        json.dumps(
            dict(
                env=asdict(cfg),
                network=NetworkConfig().metadata(),
                freq=50,
                settings=dict(
                    discounting=0.9975,
                    gae_lambda=0.98,
                    run_name="old",
                    output_root="/old",
                    track_config="/missing/old/track.toml",
                ),
            )
        )
    )
    calls, evaluations, exports = [], [], []

    @wraps(training.train)
    def fake_train(**kwargs: Any) -> str:
        calls.append(kwargs)
        directory = Path(kwargs["output_root"]) / kwargs["run_name"]
        directory.mkdir()
        return str(directory)

    monkeypatch.setattr(finetune, "train", fake_train)
    monkeypatch.setattr(finetune, "evaluate", lambda *a, **kw: evaluations.append(kw))
    monkeypatch.setattr(finetune, "export", lambda *a, **kw: exports.append(kw))
    weights = tmp_path / "residual.npz"
    weights.write_bytes(b"mock residual snapshot")
    finetune.run(
        str(checkpoint if from_file else source),
        **rule_options,
        profiles="default",
        output_root=str(tmp_path / "outputs"),
        sim_to_real_weights_path=str(weights),
    )
    options = calls[0]
    assert Path(options["start_params"]).name == "source_checkpoint.pkl"
    assert Path(options["start_params"]).read_bytes() == checkpoint.read_bytes()
    assert options["start_stage"] == "race" and options["continue_race"]
    assert options["initial_std"] == 0.25
    assert options["reference_path"] == reference
    assert Path(options["track_config"]).read_bytes() == training.DEFAULT_CONFIG.read_bytes()
    assert Path(options["track_config"]).parent == Path(options["output_root"])
    assert options["roll_limit_deg"] == options["pitch_limit_deg"] == tilt
    assert options["race_time"] == 0.0125
    assert options["official_start_prob"] == 0.75
    assert options["discounting"] == 0.9975 and options["gae_lambda"] == 0.98
    assert options["policy_layers"] == (256, 256, 256)
    assert options["sim_to_real"] == "residual"
    assert options["sim_to_real_nominal_prob"] == 0.2
    assert options["sim_to_real_nominal_decay_fraction"] == 0.0
    assert options["sim_to_real_nominal_final_prob"] == 0.2
    assert options["sim_to_real_inference_delay_ms"] is None  # runtime defaults to zero
    assert options["sim_to_real_warmup_steps"] == 20
    assert options["sim_to_real_gain_min"] == 0.9
    assert options["sim_to_real_gain_max"] == 1.1
    assert options["sim_to_real_start_xy_half_width_m"] == 0.13
    assert options["sim_to_real_min_height_m"] == 0.1
    assert options["sim_to_real_max_tilt_deg"] == rule_options.get("sim_to_real_max_tilt_deg", 80)
    assert options["sim_to_real_motor_free_fraction"] == rule_options.get(
        "sim_to_real_motor_free_fraction", 0.8
    )
    assert options["sim_to_real_motor_penalty"] == rule_options.get(
        "sim_to_real_motor_penalty", 0.05
    )
    assert options["race_ang_vel"] == rule_options.get("race_ang_vel", 0.005)
    assert options["sim_to_real_boundary_margin_x"] == 0.10
    assert options["sim_to_real_boundary_margin_y"] == 0.08
    assert options["sim_to_real_gate_margin"] == 0.015
    assert options["run_name"] == "selected_model_s2_stronger_s22_default"
    assert Path(options["output_root"]).parent == tmp_path / "outputs"
    assert options["anneal_steps"] == 0
    assert options["race_steps"] == 768 * 4_194_304
    assert options["eval_every_steps"] == 128 * 4_194_304
    assert options["policy_lr_after_switch"] == 2e-5
    assert options["learning_rate"] == 1e-4
    assert options["lr_decay_to"] == 0.5
    assert options["entropy_cost"] == 0.001
    assert not options["intermediate_eval"]
    assert options["final_eval"] and options["save_step_checkpoints"]
    assert evaluations[0]["sim_to_real"] == "none"
    assert evaluations[0]["report_name"] == "nominal"
    assert exports[0]["destination"] == str(
        Path(options["output_root"]) / options["run_name"] / "exported"
    )


@pytest.mark.parametrize("dry_run", [False, True])
def test_default_entrypoint_plans_or_runs_three_independent_variants(
    tmp_path: Path, monkeypatch: Any, dry_run: bool
) -> None:
    source = tmp_path / "policy"
    (source / "checkpoints").mkdir(parents=True)
    (source / "checkpoints/race_final.pkl").write_bytes(b"mock policy")
    cfg = training.env_config("race", 80, 80, 70, 0.5, 1250, race_reward={"ang_vel": 0.007})
    (source / "race_config.json").write_text(
        json.dumps(
            dict(
                env=asdict(cfg),
                network=NetworkConfig().metadata(),
                freq=50,
                settings=dict(discounting=0.9975, gae_lambda=0.98),
            )
        )
    )
    weights = tmp_path / "residual.npz"
    weights.write_bytes(b"mock residual")
    calls, events = [], []

    @wraps(training.train)
    def fake_train(**kwargs: Any) -> str:
        assert not dry_run
        calls.append(kwargs)
        events.append("train")
        directory = Path(kwargs["output_root"]) / kwargs["run_name"]
        directory.mkdir()
        return str(directory)

    monkeypatch.setattr(finetune, "train", fake_train)
    monkeypatch.setattr(finetune, "evaluate", lambda *args, **kwargs: events.append("evaluate"))
    monkeypatch.setattr(finetune, "export", lambda *args, **kwargs: events.append("export"))
    monkeypatch.setattr(jax, "clear_caches", lambda: None)
    group = Path(
        finetune.run(
            str(source),
            output_root=str(tmp_path / "outputs"),
            sim_to_real_weights_path=str(weights),
            dry_run=dry_run,
        )
    )
    if dry_run:
        assert not group.exists() and not calls and not events
    else:
        assert events == ["train", "evaluate", "export"] * 3
        assert [c["sim_to_real_max_tilt_deg"] for c in calls] == [90, 80, 70]
        assert [c["sim_to_real_motor_penalty"] for c in calls] == [0, 0.05, 0.1]
        assert [c["race_time"] for c in calls] == [0.05, 0.025, 0]
        assert all(c["discounting"] == 0.9975 and c["race_ang_vel"] == 0.007 for c in calls)
        assert len({c["start_params"] for c in calls}) == 1
        assert len({c["sim_to_real_weights_path"] for c in calls}) == 1
        assert (group / "profiles.json").is_file()


def test_initial_std_preserves_mlp_mean_with_scaled_distribution():
    network = NetworkConfig((16,), (16,), noise_scale=1.5)
    nets = network.factory()(5, 4)
    actor = nets.policy_network.init(jax.random.PRNGKey(1))
    critic = nets.value_network.init(jax.random.PRNGKey(2))
    observations = jax.random.normal(jax.random.PRNGKey(3), (3, 5))
    original = nets.policy_network.apply(None, actor, observations)
    _, changed, saved_critic = reset_policy_std((None, actor, critic), 0.25, 1.5)
    logits = nets.policy_network.apply(None, changed, observations)
    assert saved_critic is critic
    np.testing.assert_array_equal(original[..., :4], logits[..., :4])
    np.testing.assert_allclose(
        nets.parametric_action_distribution.create_dist(logits).scale, 0.25, atol=1e-7
    )


def test_race_continuation_restores_critic_and_installs_mixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkpoint = tmp_path / "source.pkl"
    training.save_params((1, 2, 3), checkpoint)
    configs, calls = [], []
    monkeypatch.setattr(wandb, "run", None)

    def fake_env(n: int, cfg: Any, **kwargs: Any) -> SimpleNamespace:
        configs.append(cfg)
        return SimpleNamespace(
            freq=50, action_cfg=SimpleNamespace(thrust_min=0.085, thrust_max=0.8)
        )

    def fake_train(**kwargs: Any) -> tuple:
        calls.append(kwargs)
        kwargs["policy_params_fn"](100, None, (1, 2, 3))
        return None, (1, 2, 3), {}

    monkeypatch.setattr(training, "RaceEnv", fake_env)
    monkeypatch.setattr(training.ppo, "train", fake_train)
    run = Path(
        training.train(
            run_name="mixed",
            output_root=str(tmp_path),
            start_params=str(checkpoint),
            start_stage="race",
            continue_race=True,
            reference_path="dynamic",
            sim_to_real="residual",
            intermediate_eval=False,
            final_eval=False,
            save_step_checkpoints=True,
        )
    )
    assert calls[0]["restore_params"] == (1, 2, 3)
    assert "restore_value_fn" not in calls[0]
    assert not calls[0]["run_evals"]
    assert all(c.sim_to_real.preset == "residual" for c in configs)
    assert all(c.reference_path == "dynamic" for c in configs)
    assert (run / "checkpoints/race_step_000000000100.pkl").is_file()
    assert (run / "checkpoints/race_final.pkl").is_file()


@pytest.mark.parametrize("option", [dict(sim_to_real="none"), dict(steps=1), dict(steps=0)])
def test_invalid_finetune_fails_before_creating_output(tmp_path: Path, option: dict):
    with pytest.raises(ValueError):
        finetune.run("nonexistent", output_root=str(tmp_path / "outputs"), **option)
    assert not (tmp_path / "outputs").exists()
