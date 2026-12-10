"""Sequential finetune plans use frozen inputs and never train inside these tests."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest


# rl_race replaced the three finetune profiles by the aggressiveness knob.
@pytest.fixture(params=("rl_race_multi",))
def runner(request: Any, monkeypatch: Any) -> Any:
    module = importlib.import_module(
        f"lsy_drone_racing.control.{request.param}.env_wrapper.sim_to_real_wrapper.finetune_profiles"
    )
    # Fake trainers below own no device allocations or compiled PPO executables.
    import jax

    monkeypatch.setattr(jax, "clear_caches", lambda: None)
    return module


@pytest.fixture
def base(tmp_path: Path) -> dict:
    source, residual = tmp_path / "source.pkl", tmp_path / "plant.npz"
    source.write_bytes(b"policy-v1")
    residual.write_bytes(b"plant-v1")
    return dict(
        run_name="compare_s22",
        output_root=str(tmp_path / "outputs"),
        start_params=str(source),
        sim_to_real="residual",
        sim_to_real_weights_path=str(residual),
        race_time=0.05,
        race_ang_vel=0.005,
        discounting=0.9975,
        seed=22,
        race_steps=4096,
        sim_to_real_min_height_m=0.1,
        sim_to_real_max_tilt_deg=80,
        sim_to_real_motor_free_fraction=0.8,
        sim_to_real_motor_penalty=0.05,
        sim_to_real_nominal_prob=0.2,
        sim_to_real_nominal_final_prob=0.2,
    )


def test_three_recipes_keep_the_source_reward_and_discount_except_requested_terms(
    runner: Any, base: dict
) -> None:
    original = dict(base)
    expected = [(90, 0, 0.05), (80, 0.05, 0.025), (70, 0.1, 0)]
    assert runner.DEFAULT_PROFILE == "default"
    for name, (tilt, motor, time) in zip(runner.PROFILE_ORDER, expected, strict=True):
        cfg = runner.profile_options(base, name)
        assert (
            cfg["sim_to_real_max_tilt_deg"],
            cfg["sim_to_real_motor_penalty"],
            cfg["race_time"],
        ) == (tilt, motor, time)
        for key in (
            "race_ang_vel",
            "discounting",
            "seed",
            "race_steps",
            "start_params",
            "sim_to_real_nominal_prob",
            "sim_to_real_nominal_final_prob",
            "sim_to_real_motor_free_fraction",
            "sim_to_real_min_height_m",
        ):
            assert cfg[key] == base[key]
    assert base == original


def test_time_cost_uses_the_selected_source_and_does_not_compound_between_variants(
    runner: Any, base: dict
) -> None:
    base["race_time"] = 0.025
    assert [runner.profile_options(base, n)["race_time"] for n in runner.PROFILE_ORDER] == [
        0.025,
        0.0125,
        0,
    ]


def test_all_runs_are_sequential_and_use_identical_frozen_inputs(runner: Any, base: dict) -> None:
    calls = []
    track = Path(base["start_params"]).with_suffix(".toml")
    track.write_text("[env.track]\ngate_order = [3, 2, -1, -2]\n")
    base["track_config"] = str(track)

    def fake_train(options: dict) -> str:
        group = Path(options["output_root"])
        manifest = json.loads((group / "profiles.json").read_text())
        assert [r["status"] for r in manifest["runs"]] == (
            ["complete"] * len(calls) + ["running"] + ["pending"] * (2 - len(calls))
        )
        assert Path(options["start_params"]).read_bytes() == b"policy-v1"
        assert Path(options["sim_to_real_weights_path"]).read_bytes() == b"plant-v1"
        assert Path(options["track_config"]).read_text().endswith("[3, 2, -1, -2]\n")
        calls.append(options)
        # Simulate live originals changing while the comparison is running.
        Path(base["start_params"]).write_bytes(b"policy-v2")
        Path(base["sim_to_real_weights_path"]).write_bytes(b"plant-v2")
        track.write_text("[env.track]\ngate_order = [1]\n")
        directory = group / options["run_name"]
        directory.mkdir()
        return str(directory)

    group = Path(runner.run_profiles(base, fake_train))
    assert [c["run_name"] for c in calls] == [f"compare_s22_{n}" for n in runner.PROFILE_ORDER]
    assert len({c["start_params"] for c in calls}) == 1
    assert len({c["sim_to_real_weights_path"] for c in calls}) == 1
    assert len({c["track_config"] for c in calls}) == 1
    assert sorted(p.name for p in group.iterdir() if p.is_dir()) == sorted(
        c["run_name"] for c in calls
    )
    manifest = json.loads((group / "profiles.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["track_gate_orders"] == {"track_config": [3, 2, -1, -2]}
    assert [r["status"] for r in manifest["runs"]] == ["complete"] * 3


def test_dry_run_writes_nothing_and_starts_nothing(runner: Any, base: dict, capsys: Any) -> None:
    def forbidden(options: dict) -> str:
        pytest.fail("Dry-run started PPO")

    result = runner.run_profiles(base, forbidden, dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert plan["order"] == ["aggressive", "default", "conservative"]
    assert plan["reference_time_penalty"] == 0.05
    assert not Path(result).exists() and not Path(base["output_root"]).exists()


def test_single_default_selection_returns_its_child_directory(runner: Any, base: dict) -> None:
    calls = []

    def fake_train(options: dict) -> str:
        calls.append(options)
        return str(Path(options["output_root"]) / options["run_name"])

    result = runner.run_profiles(base, fake_train, profiles="default")
    assert result.endswith("compare_s22/compare_s22_default")
    assert len(calls) == 1 and calls[0]["race_time"] == 0.025


def test_failed_variant_stops_the_sequence_and_records_partial_results(
    runner: Any, base: dict
) -> None:
    calls = []

    def fake_train(options: dict) -> str:
        calls.append(options)
        if options["run_name"].endswith("_default"):
            raise RuntimeError("synthetic failure")
        return str(Path(options["output_root"]) / options["run_name"])

    with pytest.raises(RuntimeError, match="synthetic failure"):
        runner.run_profiles(base, fake_train)
    assert len(calls) == 2
    manifest = json.loads(
        (Path(base["output_root"]) / base["run_name"] / "profiles.json").read_text()
    )
    assert manifest["status"] == "failed"
    assert [r["status"] for r in manifest["runs"]] == ["complete", "failed", "pending"]


@pytest.mark.parametrize("selection", ["unknown", "default,default", ""])
def test_invalid_profile_selection_fails_before_output(
    runner: Any, base: dict, selection: str
) -> None:
    with pytest.raises(ValueError):
        runner.run_profiles(base, lambda options: "unused", profiles=selection)
    assert not Path(base["output_root"]).exists()


def test_existing_group_is_never_overwritten(runner: Any, base: dict) -> None:
    group = Path(base["output_root"]) / base["run_name"]
    group.mkdir(parents=True)
    sentinel = group / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        runner.run_profiles(base, lambda options: "unused")
    assert sentinel.read_text() == "keep"


def test_missing_residual_fails_before_any_training(runner: Any, base: dict) -> None:
    Path(base["sim_to_real_weights_path"]).unlink()
    with pytest.raises(FileNotFoundError, match="residual"):
        runner.run_profiles(base, lambda options: "unused")
    assert not Path(base["output_root"]).exists()
