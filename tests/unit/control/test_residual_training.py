"""Check real-history context, horizon curricula and comparable validation."""

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.struct import dataclass

from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import model, train


@dataclass
class States:
    """Minimal physical fixture with the simulator's per-world layout."""

    pos: Any
    quat: Any
    vel: Any
    ang_vel: Any


@dataclass
class Data:
    """Keep a latent actuator variable to test coherent branch initialization."""

    states: States
    latent: Any


class ToyPhysics:
    """Deterministic integration for testing history semantics without fitting weights."""

    def __init__(self, batch_size: int, device: str = "cpu") -> None:
        """Store the world count without allocating a real simulator."""
        self.batch_size = batch_size

    def initial(self, batch: Any) -> Data:
        """Initialize motion and latent storage at the measured segment start."""
        return Data(
            States(**{k: jnp.asarray(batch[k][0])[:, None] for k in train.KINEMATICS}),
            jnp.zeros((self.batch_size, 1, 1)),
        )

    def step(self, data: Data, commands: Any, residual: Any) -> Data:
        """Advance simple dynamics while preserving the original data layout."""
        states = data.states
        acceleration = residual[:, None, :3] + commands[:, None, 0, :3]
        return data.replace(
            states=states.replace(
                pos=states.pos + 0.02 * states.vel,
                vel=states.vel + 0.02 * acceleration,
                ang_vel=states.ang_vel + 0.02 * residual[:, None, 3:],
            ),
            latent=data.latent + 0.1 * states.pos[..., 2:3],
        )

    def close(self) -> None:
        """Expose the same cleanup interface as the real physics adapter."""
        pass


def fixture(length: int = 7, batch_size: int = 2, num_layers: int = 1) -> tuple:
    """Generate measured motion that differs from the simulator's free prediction."""
    t = jnp.arange(length, dtype=jnp.float32)[:, None, None]
    batch = dict(
        pos=jnp.broadcast_to(jnp.array([0.1, -0.2, 1.0]) + t * 0.1, (length, batch_size, 3)),
        quat=jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (length, batch_size, 1)),
        vel=jnp.broadcast_to(jnp.array([1.0, 0.3, -0.2]) + t * 0.05, (length, batch_size, 3)),
        ang_vel=jnp.broadcast_to(jnp.array([0.2, -0.1, 0.1]), (length, batch_size, 3)),
        command=jnp.tile(jnp.array([0.1, -0.1, 0.2, 0.45]), (length, batch_size, 1)),
        command_substeps=jnp.tile(jnp.array([0.1, -0.1, 0.2, 0.45]), (length, batch_size, 10, 1)),
        valid=jnp.ones((length, batch_size), bool),
        loss_mask=jnp.ones((length, batch_size), bool),
        index=jnp.broadcast_to(jnp.arange(length)[:, None], (length, batch_size)),
    )
    for key in train.KINEMATICS:
        batch["next_" + key] = batch[key] + (0.01 if key == "pos" else 0)
    network = model.ModelConfig(8, num_layers=num_layers)
    parameters = model.initialize(network, jax.random.PRNGKey(9))
    parameters["head_kernel"] = jnp.ones((8, 6)) * 0.05
    return batch, parameters, network


def calculate(batch: Any, parameters: Any, network: Any, horizon: int) -> Any:
    """Evaluate a forward pass, without an optimizer or a real flight model fit."""
    physics = ToyPhysics(batch["valid"].shape[1])
    return train.sequence_statistics(
        parameters,
        train.initial_carry(physics, batch, network),
        batch,
        physics=physics,
        mean=jnp.zeros(20),
        scale=jnp.ones(20),
        cfg=train.TrainConfig(),
        horizon=horizon,
    )


@pytest.mark.parametrize("schedule", ["fixed", "grow", "shrink"])
def test_curriculum_endpoints_monotonicity_and_plateaus(schedule: str) -> None:
    cfg = train.TrainConfig(epochs=21, rollout_steps=10, horizon_schedule=schedule)
    values = np.array([train.horizon_for_epoch(cfg, i) for i in range(cfg.epochs)])
    assert np.issubdtype(values.dtype, np.integer) and values.min() >= 1
    if schedule == "fixed":
        np.testing.assert_array_equal(values, 10)
    else:
        expected = (1, 10) if schedule == "grow" else (10, 1)
        assert (values[0], values[-1]) == expected
        assert np.all(np.diff(values) >= 0) if schedule == "grow" else np.all(np.diff(values) <= 0)
        assert len(set(values)) > 2
        np.testing.assert_array_equal(values[:5], expected[0])
        np.testing.assert_array_equal(values[-5:], expected[1])


def test_configuration_rejects_moving_or_missing_validation_target() -> None:
    with pytest.raises(ValueError, match="selection_horizon"):
        train.TrainConfig(validation_horizons=(1, 10), selection_horizon=50)
    with pytest.raises(ValueError, match="curriculum"):
        train.TrainConfig(curriculum_start=0.8, curriculum_end=0.2)
    assert train.TrainConfig().rollout_steps == 1


def test_context_always_encodes_real_history_independent_of_forecast_horizon() -> None:
    batch, parameters, network = fixture()
    one, _ = calculate(batch, parameters, network, 1)
    longer, _ = calculate(batch, parameters, network, 4)
    memory = model.zeros((2,), network)
    for i in range(len(batch["valid"])):
        features = model.features(*(batch[k][i] for k in train.KINEMATICS), batch["command"][i])
        memory, _ = model.predict(parameters, jnp.zeros(20), jnp.ones(20), features, memory)

    # lax.scan compilation and eager unrolling can differ by one float32 ULP.
    def close(a: Any, b: Any) -> None:
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)

    jax.tree.map(close, one.context_memory, memory)
    jax.tree.map(close, longer.context_memory, memory)
    jax.tree.map(np.testing.assert_allclose, one.context_memory, one.prediction_memory)
    jax.tree.map(np.testing.assert_allclose, one.context_sd, longer.context_sd)
    assert not np.allclose(longer.context_memory[0], longer.prediction_memory[0])


def test_window_restart_copies_both_memory_and_actuator_context() -> None:
    batch, parameters, network = fixture(length=4)
    physics = ToyPhysics(2)
    initial = train.initial_carry(physics, batch, network)
    args = dict(
        physics=physics, mean=jnp.zeros(20), scale=jnp.ones(20), cfg=train.TrainConfig(), horizon=3
    )
    carry, _ = train.sequence_statistics(
        parameters, initial, jax.tree.map(lambda x: x[:3], batch), **args
    )
    # Poison the old prediction stream. The next window must not inherit any of it.
    carry = carry.replace(
        prediction_memory=jax.tree.map(lambda x: x + 50, carry.prediction_memory),
        prediction_sd=carry.prediction_sd.replace(
            latent=jnp.ones_like(carry.prediction_sd.latent) * 100
        ),
    )
    carry, _ = train.sequence_statistics(
        parameters, carry, jax.tree.map(lambda x: x[3:], batch), **args
    )
    jax.tree.map(np.testing.assert_allclose, carry.context_memory, carry.prediction_memory)
    jax.tree.map(np.testing.assert_allclose, carry.context_sd, carry.prediction_sd)


def test_uninterrupted_evaluation_has_no_truth_corrections_after_start() -> None:
    batch, parameters, network = fixture()
    changed = {**batch, "pos": batch["pos"].at[1:].add(20)}
    first, _ = calculate(batch, parameters, network, 0)
    second, _ = calculate(changed, parameters, network, 0)
    jax.tree.map(np.testing.assert_allclose, first.prediction_sd, second.prediction_sd)
    jax.tree.map(np.testing.assert_allclose, first.prediction_memory, second.prediction_memory)
    assert not np.allclose(first.context_memory[0], second.context_memory[0])


def test_padding_freezes_both_histories_and_physical_streams() -> None:
    batch, parameters, network = fixture(length=6)
    padded = {
        **batch,
        "valid": batch["valid"].at[4:, 1].set(False),
        "loss_mask": batch["loss_mask"].at[4:, 1].set(False),
    }
    shorter = jax.tree.map(lambda x: x[:4], padded)
    a, _ = calculate(shorter, parameters, network, 3)
    b, _ = calculate(padded, parameters, network, 3)
    for before, after in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(before[1], after[1])


@pytest.mark.parametrize("num_layers", [1, 2])
def test_dynamic_horizon_backpropagates_into_the_real_history_lstm(num_layers: int) -> None:
    batch, parameters, network = fixture(num_layers=num_layers)
    physics = ToyPhysics(2)
    initial = train.initial_carry(physics, batch, network)

    def loss(p: Any, horizon: Any) -> Any:
        return train.sequence_loss(
            p,
            initial,
            batch,
            physics=physics,
            mean=jnp.zeros(20),
            scale=jnp.ones(20),
            cfg=train.TrainConfig(),
            horizon=horizon,
        )[0]

    gradient = jax.jit(jax.value_and_grad(loss))
    for horizon in (1, 4):
        value, derivative = gradient(parameters, jnp.int32(horizon))
        assert np.isfinite(value)
        assert all(np.isfinite(v).all() for v in jax.tree.leaves(derivative))
        assert np.linalg.norm(derivative["lstm_kernel"]) > 0
        if num_layers == 2:
            assert np.linalg.norm(derivative["lstm_kernel_1"]) > 0


def test_validation_uses_fixed_horizons_and_groups_recoveries_by_original_flight(
    monkeypatch: Any,
) -> None:
    batch, parameters, network = fixture(batch_size=3)
    batch["loss_mask"] = batch["loss_mask"].at[2:, 0].set(False)

    class Dataset:
        records = {"a0": {"session_id": "a"}, "a1": {"session_id": "a"}, "b0": {"session_id": "b"}}

        def batches(self, split: str, *args: Any, **kwargs: Any) -> Any:
            assert split == "validation"
            yield ["a0", "a1", "b0"], batch

    monkeypatch.setattr(train, "CrazyflowTransitions", ToyPhysics)
    cfg = train.TrainConfig(validation_horizons=(1, 4), selection_horizon=4)
    report = train.evaluate_horizons(
        Dataset(), parameters, jnp.zeros(20), jnp.ones(20), network, cfg, "cpu"
    )
    assert set(report) == {"1", "4"}
    assert set(report["4"]["per_flight"]) == {"a", "b"}
    _, statistics = calculate(batch, parameters, network, 4)
    expected = (
        train.summarize(np.asarray(statistics[:2]).sum(axis=0))["prediction_loss"]
        + train.summarize(np.asarray(statistics[2]))["prediction_loss"]
    ) / 2
    np.testing.assert_allclose(report["4"]["flight_weighted"]["prediction_loss"], expected)
    # A growing training horizon does not change validation's horizons or score.
    growing = replace(cfg, horizon_schedule="grow", rollout_steps=25)
    other = train.evaluate(
        Dataset(), parameters, jnp.zeros(20), jnp.ones(20), network, growing, "cpu"
    )
    np.testing.assert_allclose(other, expected)
