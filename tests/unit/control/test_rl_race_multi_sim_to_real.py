"""Per-drone mixed profiles and selected-checkpoint continuation budgets."""

import inspect
import json
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training.acme import running_statistics, specs

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
from lsy_drone_racing.control.rl_race_multi.evaluation import config_from_record
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
from lsy_drone_racing.control.rl_race_multi.train import (
    MULTI_DEFAULT_CONFIG,
    SOLO_DEFAULT_CONFIG,
    _finetune_options,
    train,
)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    run = tmp_path / "selected"
    network = NetworkConfig((16,), (16,), hidden_size=8)
    nets = network.factory()(57, 4)
    params = (
        running_statistics.init_state(specs.Array((57,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    env = asdict(EnvConfig(hidden_size=8, reference_path="dynamic"))
    settings = dict(
        num_envs=1024,
        batch_size=512,
        num_minibatches=4,
        unroll_length=64,
        num_updates_per_batch=4,
        solo_config="/missing/old/solo.toml",
        multi_config="/missing/old/multi.toml",
    )
    checkpoint.save(
        params,
        run / "checkpoints/race_final.pkl",
        network=network.metadata(),
        env=env,
        stage="race",
        steps=1234,
        metadata=dict(settings=settings),
    )
    for kind in ("solo", "multi"):
        (run / f"{kind}_track.toml").write_text("# pinned source track\n")
    return run


@pytest.mark.parametrize("large", [False, True])
def test_finetune_inherits_contract_and_scales_update_budget(source: Path, large: bool):
    before = (source / "checkpoints/race_final.pkl").read_bytes()
    overrides = dict(batch_size=2048, unroll_length=32, num_envs=2048) if large else {}
    options = _finetune_options(str(source), overrides)
    assert options["hidden_size"] == 8 and options["policy_layers"] == (16,)
    assert options["reference_path"] == "dynamic" and not options["reset_critic"]
    assert options["start_stage"] == options["end_stage"] == "race"
    assert options["initial_std"] == 0.25
    assert options["sim_to_real"] == "residual" and not options["stop_on_success"]
    assert options["sim_to_real_nominal_prob"] == 0.2
    assert options["sim_to_real_nominal_decay_fraction"] == 0.0
    assert options["sim_to_real_nominal_final_prob"] == 0.2
    assert options["multi_sim_to_real_nominal_prob"] == 0.2
    assert options["sim_to_real_inference_delay_ms"] is None  # runtime defaults to zero
    assert options["sim_to_real_warmup_steps"] == 20
    assert options["sim_to_real_gain_min"] == 0.9
    assert options["sim_to_real_gain_max"] == 1.1
    assert options["sim_to_real_start_xy_half_width_m"] == 0.13
    assert options["sim_to_real_boundary_margin_x"] == 0.10
    assert options["sim_to_real_boundary_margin_y"] == 0.08
    assert options["sim_to_real_gate_margin"] == 0.015
    assert options["run_name"] == "selected_stronger_s22"
    assert Path(options["output_root"]).name == "sim_to_real_finetune"
    assert options["solo_config"] == str(SOLO_DEFAULT_CONFIG)
    assert options["multi_config"] == str(MULTI_DEFAULT_CONFIG)
    assert options["race_steps"] == (1610612736 if large else 805306368)
    size = options["batch_size"] * options["num_minibatches"] * options["unroll_length"]
    assert options["race_steps"] // size == 6144
    assert options["race_steps"] // size * 4 * 4 == 98304
    assert options["checkpoint_every_iterations"] == 1024
    assert before == (source / "checkpoints/race_final.pkl").read_bytes()


def test_finetune_accepts_pkl_and_explicit_steps_and_rejects_partial_rollout(source: Path):
    selected = source / "checkpoints/race_final.pkl"
    size = 131072
    options = _finetune_options(str(selected), dict(finetune_steps=3 * size))
    assert options["race_steps"] == 3 * size
    assert options["checkpoint_every_iterations"] == 3
    with pytest.raises(ValueError, match="positive multiple"):
        _finetune_options(str(selected), dict(finetune_steps=size + 1))
    with pytest.raises(ValueError, match="not both"):
        _finetune_options(str(selected), dict(finetune_steps=size, finetune_iterations=1))


def test_finetune_recomputes_iteration_count_when_minibatches_change(source: Path):
    options = _finetune_options(str(source), dict(num_minibatches=32))
    size = options["batch_size"] * options["num_minibatches"] * options["unroll_length"]
    assert options["race_steps"] // size == 768
    assert options["race_steps"] // size * 32 * 4 == 98304


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("selection", [None, "default"])
def test_explicit_python_defaults_override_finetune_source(
    source: Path, monkeypatch: pytest.MonkeyPatch, cli: bool, selection: str | None
):
    from lsy_drone_racing.control.rl_race_multi import export as exporting
    from lsy_drone_racing.control.rl_race_multi import train as training

    calls = []

    @wraps(training._train)
    def capture(**kwargs: Any) -> str:
        calls.append(kwargs)
        directory = Path(kwargs["output_root"]) / kwargs["run_name"]
        directory.mkdir()
        return str(directory)

    monkeypatch.setattr(training, "_train", capture)
    monkeypatch.setattr(exporting, "export", lambda *args, **kwargs: None)
    weights = source / "residual.npz"
    weights.write_bytes(b"mock residual snapshot")
    options = dict(
        finetune_source=str(source),
        sim_to_real_weights_path=str(weights),
        output_root=str(source / "outputs"),
        unroll_length=32,
        batch_size=4096,
        num_envs=16384,
        warmup_iterations=0,
        seed=1,
        policy_lr_after_switch=1e-4,
        finetune_iterations=4,
    )
    if selection is not None:
        options["finetune_profiles"] = selection
    if cli:
        import fire

        fire.Fire(training.train, command=[f"--{k}={v}" for k, v in options.items()])
    else:
        training.train(**options)
    assert len(calls) == (3 if selection is None else 1)
    assert [c["race_time"] for c in calls] == ([0.05, 0.025, 0] if selection is None else [0.025])
    assert len({c["start_params"] for c in calls}) == 1
    assert len({c["sim_to_real_weights_path"] for c in calls}) == 1
    options = calls[0]
    assert options["unroll_length"] == 32 and options["num_envs"] == 16384
    assert options["batch_size"] == 4096 and options["warmup_iterations"] == 0
    assert options["policy_lr_after_switch"] == 1e-4 and options["seed"] == 1
    assert options["race_steps"] == 4 * 4096 * 4 * 32


@pytest.mark.parametrize("cli", [False, True])
def test_explicit_python_defaults_override_yaml(
    source: Path, monkeypatch: pytest.MonkeyPatch, cli: bool
):
    from lsy_drone_racing.control.rl_race_multi import train as training

    config = source / "config.yaml"
    config.write_text(json.dumps(dict(unroll_length=64, batch_size=512)))
    calls = []

    @wraps(training._train)
    def capture(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "unused"

    monkeypatch.setattr(training, "_train", capture)
    if cli:
        import fire

        fire.Fire(training.train, command=[f"--config_file={config}", "--unroll_length=32"])
    else:
        training.train(config_file=str(config), unroll_length=32)
    assert calls == [dict(unroll_length=32, batch_size=512)]


def test_solo_defaults_unchanged_multi_defaults_mixed_and_old_records_nominal():
    signature = inspect.signature(train)
    assert signature.parameters["sim_to_real"].default == "none"
    assert signature.parameters["multi_sim_to_real"].default == "residual"
    assert signature.parameters["multi_sim_to_real_nominal_prob"].default is None
    record = asdict(EnvConfig())
    record.pop("sim_to_real")
    assert config_from_record(record).sim_to_real.preset == "none"
    record["sim_to_real"] = dict(preset="realistic_mix", version="calibrated_v7", nominal_prob=0.2)
    assert config_from_record(record).sim_to_real.preset == "legacy_v7"


def profile(n: int, drones: int = 2, probability: float = 0.1, family: str = "lstm") -> Any:
    import importlib

    package = "rl_race" if family == "mlp" else "rl_race_multi"
    module = importlib.import_module(
        f"lsy_drone_racing.control.{package}.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy"
    )
    plant_module = importlib.import_module(
        f"lsy_drone_racing.control.{package}.env_wrapper.legacy.sim_to_real_wrapper_v7_legacy.plant"
    )
    wrapper = object.__new__(module.SimToReal)
    wrapper.n, wrapper.drones = n, drones
    wrapper.config = module.SimToRealConfig("realistic_mix", probability)
    plant = object.__new__(plant_module.RealisticPlant)
    plant.n, plant.d, plant.single = n, drones, family == "mlp"
    plant.shape = (n,) if plant.single else (n, drones)
    plant.inference_ticks = 1 if plant.single else 9
    plant.boundary_margin_xy = (0.0, 0.0)
    wrapper._plant = plant
    return wrapper


def raw_snapshot(shape: tuple, angular: Any = 0.0) -> dict:
    return dict(
        pos=jnp.zeros(shape + (3,)),
        vel=jnp.zeros(shape + (3,)),
        quat=jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), shape + (4,)),
        ang_vel=jnp.broadcast_to(jnp.asarray(angular, jnp.float32), shape + (3,)),
    )


@pytest.mark.parametrize("probability", [0.0, 0.1, 1.0])
def test_single_drone_physics_matches_between_independent_stacks(probability: float):
    original = profile(5, drones=1, probability=probability, family="mlp")
    wrapper = profile(5, drones=1, probability=probability)
    wrapper._plant.inference_ticks = original._plant.inference_ticks
    a = b = None
    for t in range(3):
        mask = jnp.ones(5, bool) if t == 0 else jnp.array([False, True, False, False, True])
        key = jax.random.PRNGKey(t)
        a = original.update(a, raw_snapshot((5,), float(t)), mask, key)
        b = wrapper.update(b, raw_snapshot((5, 1), float(t)), mask, key)
        for name in a:
            np.testing.assert_allclose(b[name][:, 0], a[name], rtol=2e-6, atol=1e-8)


def test_mixture_is_independent_per_drone_and_fixed_between_resets():
    wrapper = profile(4096)
    raw = raw_snapshot((4096, 2))
    state = wrapper.update(None, raw, jnp.ones(4096, bool), jax.random.PRNGKey(1))
    nominal = ~np.asarray(state["enabled"])
    np.testing.assert_allclose(nominal.mean(axis=0), 0.1, atol=0.02)
    assert 0.005 < np.mean(nominal[:, 0] & nominal[:, 1]) < 0.02
    assert np.any(state["voltage"][:, 0] != state["voltage"][:, 1])
    after = wrapper.update(state, raw, jnp.zeros(4096, bool), jax.random.PRNGKey(2))
    for name in (
        "rate",
        "motor_curve",
        "roll_torque_gain",
        "pitch_torque_gain",
        "yaw_torque_gain",
        "torque_noise_std",
        "voltage",
        "initial_compensation_voltage",
        "resistance",
        "tau",
    ):
        np.testing.assert_array_equal(after[name], state[name])
    voltage = np.asarray(state["voltage"])[~nominal]
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.legacy import (
        sim_to_real_wrapper_v7_legacy as legacy,
    )

    anchors = np.asarray(legacy.calibration.BATTERY_PROFILES)
    assert np.all((voltage >= anchors[:, 0].min() - 1e-6) & (voltage <= anchors[:, 0].max() + 1e-6))


def test_filter_and_masked_reset_advance_exactly_once():
    wrapper = profile(2, probability=0)
    state = wrapper.update(None, raw_snapshot((2, 2)), jnp.ones(2, bool), jax.random.PRNGKey(0))
    state.update(tau=jnp.full((2, 2), 0.04), rate_age_s=jnp.zeros((2, 2)))
    expected = 0.0
    alpha = 1 - np.exp(-0.02 / 0.04)
    for t in range(1, 5):
        state = wrapper.update(
            state, raw_snapshot((2, 2), float(t)), jnp.zeros(2, bool), jax.random.PRNGKey(t)
        )
        expected += alpha * (t - expected)
    np.testing.assert_allclose(state["omega"], expected, rtol=1e-6)
    reset = wrapper.update(
        state,
        raw_snapshot((2, 2), 99.0),
        jnp.array([True, False]),
        jax.random.PRNGKey(9),
        advance=False,
    )
    np.testing.assert_array_equal(reset["omega"][0], 99.0)
    for name in state:
        np.testing.assert_array_equal(reset[name][1], state[name][1])


@pytest.mark.parametrize("family", ["mlp", "lstm"])
@pytest.mark.parametrize("final_probability", [0.0, 0.10, 0.25])
def test_nominal_curriculum_survives_episode_resets_and_disables_in_evaluation(
    family: str, final_probability: float
):
    wrapper = profile(2048, drones=1, family=family)
    Config = type(wrapper.config)
    wrapper.config = replace(
        wrapper.config,
        nominal_prob=0.5,
        nominal_decay_steps=4,
        nominal_final_prob=final_probability,
    )
    shape = (2048,) if family == "mlp" else (2048, 1)
    raw = raw_snapshot(shape)
    state = None
    for step in range(7):
        state = wrapper.update(state, raw, jnp.ones(2048, bool), jax.random.PRNGKey(step))
        np.testing.assert_array_equal(state["curriculum_steps"], step)
        expected = final_probability + (0.5 - final_probability) * max(0, 1 - step / 4)
        np.testing.assert_allclose(state["nominal_probability"], expected)
        np.testing.assert_allclose(np.mean(~np.asarray(state["enabled"])), expected, atol=0.035)
        if step >= 4:
            np.testing.assert_allclose(state["nominal_probability"], final_probability)
        if family == "lstm":
            frozen = wrapper.update(
                state, raw, jnp.zeros(2048, bool), jax.random.PRNGKey(99), advance=False
            )
            np.testing.assert_array_equal(frozen["curriculum_steps"], state["curriculum_steps"])
    config = Config(
        "realistic_mix", 0.5, nominal_decay_steps=100, nominal_final_prob=final_probability
    )
    for preset, probability in ((None, 0), ("realistic_mix", 0), ("none", 1)):
        evaluation = config.for_evaluation(preset)
        assert evaluation.nominal_prob == probability
        assert evaluation.nominal_decay_steps == 0
        assert evaluation.nominal_final_prob == 0
        assert evaluation.boundary_margin_xy == (0, 0)
    assert Config.from_record(asdict(config)) == config


def test_finetune_accepts_explicit_current_track_overrides(source: Path):
    custom = dict(solo_config="custom_solo.toml", multi_config="custom_multi.toml")
    options = _finetune_options(str(source), custom)
    assert all(options[key] == value for key, value in custom.items())
