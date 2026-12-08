"""Fit mean residuals with real-history context and independent prediction windows.

Only explicit ``fit`` starts training. No dataset preparation, PPO, delay fitting or
sweep launch happens on import, inspect or evaluate.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.struct import dataclass as pytree_dataclass

from . import model
from .data import ResidualDataset, chunks
from .physics import CrazyflowTransitions

DEFAULT_DATA = Path(__file__).resolve().parents[5] / "single_residual_data"
SCHEDULES = ("fixed", "grow", "shrink")
KINEMATICS = ("pos", "quat", "vel", "ang_vel")
# Per-sequence sums: prediction loss, count, squared position/velocity/rate/angle,
# then the weak residual penalty. Physical metrics never include that penalty.
STAT_SIZE = 7


@dataclass(frozen=True)
class TrainConfig:
    """Specify history gradients, prediction horizon curriculum and fixed validation."""

    hidden_size: int = 64
    chunk_steps: int = 100
    rollout_steps: int = 1
    batch_size: int = 4
    epochs: int = 100
    learning_rate: float = 3e-4
    residual_penalty: float = 1e-4
    seed: int = 22
    horizon_schedule: str = "fixed"
    min_rollout_steps: int = 1
    curriculum_start: float = 0.2
    curriculum_end: float = 0.8
    validation_horizons: tuple[int, ...] = (1, 10, 50)
    selection_horizon: int = 50
    num_layers: int = 1

    def __post_init__(self) -> None:
        """Reject ambiguous schedules and validation scores that change with training."""
        sizes = (
            self.hidden_size,
            self.num_layers,
            self.chunk_steps,
            self.rollout_steps,
            self.min_rollout_steps,
            self.batch_size,
            self.epochs,
        )
        if any(not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("Training sizes must be positive integers")
        if self.horizon_schedule not in SCHEDULES:
            raise ValueError(f"horizon_schedule must be one of {SCHEDULES}")
        if self.min_rollout_steps > self.rollout_steps:
            raise ValueError("min_rollout_steps must not exceed rollout_steps")
        if not 0 <= self.curriculum_start < self.curriculum_end <= 1:
            raise ValueError("Require 0 <= curriculum_start < curriculum_end <= 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.residual_penalty) or self.residual_penalty < 0:
            raise ValueError("residual_penalty must be finite and nonnegative")
        if (
            not self.validation_horizons
            or any(not isinstance(h, int) or h < 0 for h in self.validation_horizons)
            or len(set(self.validation_horizons)) != len(self.validation_horizons)
        ):
            raise ValueError("Validation horizons must be distinct nonnegative integers")
        if self.selection_horizon not in self.validation_horizons:
            raise ValueError("selection_horizon must be a fixed validation horizon")


def horizon_for_epoch(cfg: TrainConfig, epoch: int) -> int:
    """Change the integer simulation horizon across epochs, never inside a sequence."""
    if not 0 <= epoch < cfg.epochs:
        raise ValueError("Epoch index is outside the configured training budget")
    if cfg.horizon_schedule == "fixed":
        return cfg.rollout_steps
    progress = epoch / max(cfg.epochs - 1, 1)
    progress = float(
        np.clip(
            (progress - cfg.curriculum_start) / (cfg.curriculum_end - cfg.curriculum_start), 0, 1
        )
    )
    if cfg.horizon_schedule == "shrink":
        progress = 1 - progress
    value = math.exp(
        (1 - progress) * math.log(cfg.min_rollout_steps) + progress * math.log(cfg.rollout_steps)
    )
    return max(cfg.min_rollout_steps, min(cfg.rollout_steps, int(round(value))))


@pytree_dataclass
class SequenceCarry:
    """Keep measured-history context separate from a freely predicted branch."""

    context_sd: Any
    context_memory: Any
    prediction_sd: Any
    prediction_memory: Any


def initial_carry(physics: Any, batch: Any, network: Any) -> SequenceCarry:
    """Reset both streams only at the start of an independent clean segment."""
    sd = physics.initial(batch)
    memory = model.zeros((physics.batch_size,), network)
    return SequenceCarry(sd, memory, sd, memory)


def select_worlds(new: Any, old: Any, mask: Any, batch_size: int) -> Any:
    """Copy per-world physics fields without coercing shared clocks or typed PRNG keys."""

    def select(a: Any, b: Any) -> Any:
        if hasattr(a, "shape") and a.ndim >= 2 and a.shape[:2] == (batch_size, 1):
            return jnp.where(mask.reshape((-1, 1) + (1,) * (a.ndim - 2)), a, b)
        return a

    return jax.tree.map(select, new, old)


def predict_residual(
    parameters: Any, mean: Any, scale: Any, sd: Any, command: Any, memory: Any
) -> Any:
    """Use exactly the runtime feature, units, activation mask and output bounds."""
    x = model.features(
        sd.states.pos[:, 0],
        sd.states.quat[:, 0],
        sd.states.vel[:, 0],
        sd.states.ang_vel[:, 0],
        command,
    )
    memory, residual = model.predict(parameters, mean, scale, x, memory)
    limits = jnp.array([50.0] * 3 + [1500.0] * 3)
    residual = jnp.where(command[:, 3:4] > 0, jnp.clip(residual, -limits, limits), 0.0)
    return memory, residual


def sequence_statistics(
    parameters: Any,
    carry: SequenceCarry,
    batch: Any,
    *,
    physics: Any,
    mean: Any,
    scale: Any,
    cfg: TrainConfig,
    horizon: Any,
) -> Any:
    """Run independent forecast windows initialized from causal measured history.

    Context memory always sees measured kinematics. A forecast's memory is copied
    from that context at its start and evolves on simulated states only within that
    forecast. It is never written back into the real-history context. Horizon 1 is
    teacher-forced one-step fitting; horizon 0 is an uninterrupted free simulation.
    """
    horizon = jnp.asarray(horizon, jnp.int32)

    def step(carry: SequenceCarry, row: Any) -> Any:
        valid = row["valid"]
        measured = {
            name: jnp.where(
                valid[:, None, None], row[name][:, None], getattr(carry.context_sd.states, name)
            )
            for name in KINEMATICS
        }
        context = carry.context_sd.replace(states=carry.context_sd.states.replace(**measured))
        true_memory, true_residual = predict_residual(
            parameters, mean, scale, context, row["command"], carry.context_memory
        )
        # Controller/motor latent states follow the recorded commands and measured
        # motion, instead of inheriting the final state of an unrelated forecast.
        next_context = physics.step(context, row["command_substeps"], true_residual)
        start = valid & jnp.where(
            horizon == 0, row["index"] == 0, row["index"] % jnp.maximum(horizon, 1) == 0
        )
        prediction = select_worlds(context, carry.prediction_sd, start, physics.batch_size)
        memory = model.select_memory(carry.context_memory, carry.prediction_memory, start)

        def forecast(_: Any) -> Any:
            new_memory, residual = predict_residual(
                parameters, mean, scale, prediction, row["command"], memory
            )
            return physics.step(prediction, row["command_substeps"], residual), new_memory, residual

        # One-step fitting shares the context computation; longer forecasts use a
        # separate branch. The dynamic horizon does not require changing batch shapes.
        predicted, new_memory, residual = jax.lax.cond(
            horizon == 1, lambda _: (next_context, true_memory, true_residual), forecast, None
        )
        states = predicted.states
        dp = jnp.sum((states.pos[:, 0] - row["next_pos"]) ** 2, -1)
        dv = jnp.sum((states.vel[:, 0] - row["next_vel"]) ** 2, -1)
        dw = jnp.sum((states.ang_vel[:, 0] - row["next_ang_vel"]) ** 2, -1)
        dot = jnp.clip(jnp.abs(jnp.sum(states.quat[:, 0] * row["next_quat"], -1)), 0, 1)
        angle = 2 * jnp.arctan2(jnp.sqrt(jnp.maximum(1 - dot**2, 0) + 1e-12), dot)
        prediction_loss = dp / 0.10**2 + dv / 0.30**2 + dw / 2.0**2 + 20 * (1 - dot**2)
        penalty = (
            jnp.mean((residual / jnp.array([10.0] * 3 + [100.0] * 3)) ** 2, -1)
            * cfg.residual_penalty
        )
        mask = valid & row["loss_mask"]
        stats = jnp.stack((prediction_loss, jnp.ones_like(dp), dp, dv, dw, angle**2, penalty), -1)
        stats = jnp.where(mask[:, None], stats, 0.0)
        next_context = select_worlds(next_context, carry.context_sd, valid, physics.batch_size)
        predicted = select_worlds(predicted, carry.prediction_sd, valid, physics.batch_size)
        true_memory = model.select_memory(true_memory, carry.context_memory, valid)
        new_memory = model.select_memory(new_memory, carry.prediction_memory, valid)
        return SequenceCarry(next_context, true_memory, predicted, new_memory), stats

    carry, stats = jax.lax.scan(step, carry, batch)
    return carry, jnp.sum(stats, axis=0)


def sequence_loss(
    parameters: Any,
    carry: SequenceCarry,
    batch: Any,
    *,
    physics: Any,
    mean: Any,
    scale: Any,
    cfg: TrainConfig,
    horizon: Any = None,
) -> Any:
    """Fit integrated state errors, without mixing forecast history into real context."""
    horizon = cfg.rollout_steps if horizon is None else horizon
    carry, stats = sequence_statistics(
        parameters, carry, batch, physics=physics, mean=mean, scale=scale, cfg=cfg, horizon=horizon
    )
    sums = jnp.sum(stats, axis=0)
    return (sums[0] + sums[6]) / jnp.maximum(sums[1], 1), (carry, sums[1])


def summarize(stats: Any) -> dict:
    """Report state errors in physical units, excluding residual regularization."""
    stats = np.asarray(stats)
    count = float(stats[1])
    if count == 0:
        return dict(samples=0, prediction_loss=float("inf"))
    return dict(
        samples=int(count),
        prediction_loss=float(stats[0] / count),
        position_rmse_m=float(np.sqrt(stats[2] / count)),
        velocity_rmse_m_s=float(np.sqrt(stats[3] / count)),
        angular_velocity_rmse_rad_s=float(np.sqrt(stats[4] / count)),
        orientation_rmse_rad=float(np.sqrt(stats[5] / count)),
    )


def evaluate_horizons(
    dataset: Any,
    parameters: Any,
    mean: Any,
    scale: Any,
    network: Any,
    cfg: TrainConfig,
    device: str,
    *,
    split: str = "validation",
    horizons: Any = None,
    engines: Any = None,
    compiled: Any = None,
) -> dict:
    """Evaluate fixed horizons and aggregate equally by original flight as well as time."""
    horizons = cfg.validation_horizons if horizons is None else tuple(horizons)
    if not horizons or any(not isinstance(h, int) or h < 0 for h in horizons):
        raise ValueError("Evaluation horizons must be nonnegative integers; 0 means full")
    own_engines = engines is None
    engines = {} if engines is None else engines
    compiled = {} if compiled is None else compiled
    totals = {h: np.zeros(STAT_SIZE) for h in horizons}
    flights = {h: {} for h in horizons}
    try:
        for ids, batch in dataset.batches(split, cfg.batch_size, chunk_steps=cfg.chunk_steps):
            n = len(ids)
            if n not in engines:
                engines[n] = CrazyflowTransitions(n, device)
            physics = engines[n]
            if n not in compiled:

                def compute(
                    p: Any, carry: Any, block: Any, horizon: Any, physics: Any = physics
                ) -> Any:
                    return sequence_statistics(
                        p,
                        carry,
                        block,
                        physics=physics,
                        mean=mean,
                        scale=scale,
                        cfg=cfg,
                        horizon=horizon,
                    )

                compiled[n] = jax.jit(compute)
            for horizon in horizons:
                carry = initial_carry(physics, batch, network)
                stats = np.zeros((n, STAT_SIZE))
                for block in chunks(batch, cfg.chunk_steps):
                    carry, part = compiled[n](parameters, carry, block, jnp.int32(horizon))
                    stats += np.asarray(part)
                totals[horizon] += stats.sum(axis=0)
                for ident, values in zip(ids, stats, strict=True):
                    parent = dataset.records[ident]["session_id"]
                    flights[horizon].setdefault(parent, np.zeros(STAT_SIZE))
                    flights[horizon][parent] += values
        report = {}
        for h in horizons:
            per_flight = {
                ident: summarize(values) for ident, values in flights[h].items() if values[1] > 0
            }
            if not per_flight:
                raise ValueError(f"No supervised samples in {split}")
            keys = next(iter(per_flight.values())).keys() - {"samples"}
            macro = {name: float(np.mean([v[name] for v in per_flight.values()])) for name in keys}
            report[str(h)] = dict(
                horizon_steps=h,
                horizon_seconds=None if h == 0 else h / 50,
                sample_weighted=summarize(totals[h]),
                flight_weighted=macro,
                per_flight=per_flight,
            )
        return report
    finally:
        if own_engines:
            for physics in engines.values():
                physics.close()


def evaluate(
    dataset: Any,
    parameters: Any,
    mean: Any,
    scale: Any,
    network: Any,
    cfg: TrainConfig,
    device: str,
    *,
    split: str = "validation",
    engines: Any = None,
    compiled: Any = None,
) -> float:
    """Return the same fixed-horizon score regardless of the training curriculum."""
    report = evaluate_horizons(
        dataset,
        parameters,
        mean,
        scale,
        network,
        cfg,
        device,
        split=split,
        horizons=(cfg.selection_horizon,),
        engines=engines,
        compiled=compiled,
    )
    return report[str(cfg.selection_horizon)]["flight_weighted"]["prediction_loss"]


def json_ready(value: Any) -> Any:
    """Represent failed nonfinite predictions explicitly as null in reviewable reports."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def write_report(path: Path, value: Any) -> None:
    """Write portable JSON without silently emitting nonstandard NaN values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n")


def fit(
    dataset: Any,
    output: Any,
    cfg: TrainConfig,
    device: str,
    *,
    on_epoch: Callable[[dict], None] | None = None,
) -> None:
    """Run only an explicitly requested fit; validation never uses the test split."""
    mean, scale = map(jnp.asarray, dataset.normalization())
    network = model.ModelConfig(hidden_size=cfg.hidden_size, num_layers=cfg.num_layers)
    parameters = model.initialize(network, jax.random.PRNGKey(cfg.seed))
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(cfg.learning_rate))
    optimizer_state = optimizer.init(parameters)
    engines, updates, validation_cache = {}, {}, {}

    def engine(n: int) -> Any:
        if n not in engines:
            engines[n] = CrazyflowTransitions(n, device)
        return engines[n]

    def update_for(n: int) -> Any:
        if n not in updates:
            physics = engine(n)

            def update(
                parameters: Any, opt_state: Any, carry: Any, batch: Any, horizon: Any
            ) -> Any:
                def loss(p: Any) -> Any:
                    return sequence_loss(
                        p,
                        carry,
                        batch,
                        physics=physics,
                        mean=mean,
                        scale=scale,
                        cfg=cfg,
                        horizon=horizon,
                    )

                (value, (carry, count)), grad = jax.value_and_grad(loss, has_aux=True)(parameters)

                def apply_update(state: Any) -> Any:
                    current, opt = state
                    change, opt = optimizer.update(grad, opt, current)
                    return optax.apply_updates(current, change), opt

                parameters, opt_state = jax.lax.cond(
                    count > 0, apply_update, lambda state: state, (parameters, opt_state)
                )
                return (
                    parameters,
                    opt_state,
                    jax.tree.map(jax.lax.stop_gradient, carry),
                    value,
                    count,
                )

            updates[n] = jax.jit(update)
        return updates[n]

    output = Path(output)
    manifest_hash = hashlib.sha256((dataset.root / "manifest.json").read_bytes()).hexdigest()
    write_report(
        output.with_suffix(".config.json"),
        dict(training=asdict(cfg), dataset_manifest_sha256=manifest_hash),
    )
    best, history = float("inf"), []
    try:
        for epoch in range(cfg.epochs):
            horizon = horizon_for_epoch(cfg, epoch)
            total, samples = 0.0, 0
            for ids, batch in dataset.batches(
                "train",
                cfg.batch_size,
                seed=cfg.seed + epoch,
                shuffle=True,
                chunk_steps=cfg.chunk_steps,
            ):
                physics = engine(len(ids))
                carry = initial_carry(physics, batch, network)
                for block in chunks(batch, cfg.chunk_steps):
                    parameters, optimizer_state, carry, value, count = update_for(len(ids))(
                        parameters, optimizer_state, carry, block, jnp.int32(horizon)
                    )
                    value, count = float(value), int(count)
                    if not np.isfinite(value):
                        raise FloatingPointError("Nonfinite residual loss; fitting stopped")
                    total += value * count
                    samples += count
            validation = evaluate_horizons(
                dataset,
                parameters,
                mean,
                scale,
                network,
                cfg,
                device,
                engines=engines,
                compiled=validation_cache,
            )
            score = validation[str(cfg.selection_horizon)]["flight_weighted"]["prediction_loss"]
            row = dict(
                epoch=epoch + 1,
                training_horizon_steps=horizon,
                train_loss=total / max(samples, 1),
                validation_score=score,
                selection_horizon_steps=cfg.selection_horizon,
                validation=validation,
            )
            if np.isfinite(score) and score < best:
                best = score
                model.save_checkpoint(
                    output,
                    parameters,
                    mean,
                    scale,
                    network,
                    dict(
                        trained=True,
                        epochs=epoch + 1,
                        training_config=asdict(cfg),
                        dataset_manifest_sha256=manifest_hash,
                        train_sessions=dataset.splits["train"],
                        validation_sessions=dataset.splits["validation"],
                        history_initialization="causal_measured_history_context",
                        physics=dict(
                            drone="cf21B_500",
                            frequency_hz=500,
                            command_reference="recorded_host_send",
                            imposed_post_send_delay_ms=0.0,
                            residual_scope="effective_host_command_to_measured_state_response",
                        ),
                        selection_horizon_steps=cfg.selection_horizon,
                        best_validation_loss=best,
                        validation=json_ready(validation),
                    ),
                )
            row["best_validation_score"] = best
            history.append(row)
            write_report(output.with_suffix(".training.json"), history)
            print(
                json.dumps(json_ready({k: v for k, v in row.items() if k != "validation"})),
                flush=True,
            )
            if on_epoch is not None:
                on_epoch(row)
    finally:
        for physics in engines.values():
            physics.close()


def parse_horizons(value: str) -> tuple[int, ...]:
    """Read comma-separated forecast horizons; zero denotes an uninterrupted segment."""
    try:
        result = tuple(int(v.strip()) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer horizons") from exc
    if not result or len(set(result)) != len(result) or any(v < 0 for v in result):
        raise argparse.ArgumentTypeError("Horizons must be distinct nonnegative integers")
    return result


def main() -> None:
    """Inspect, fit or evaluate explicitly; never launch a sweep or PPO job."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    inspect = commands.add_parser("inspect", help="Validate data only; never train")
    inspect.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train = commands.add_parser("fit", help="Explicitly start residual fitting")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "weights/residual.npz"
    )
    train.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--chunk-steps", type=int, default=100)
    train.add_argument("--rollout-steps", type=int, default=1)
    train.add_argument("--min-rollout-steps", type=int, default=1)
    train.add_argument("--horizon-schedule", choices=SCHEDULES, default="fixed")
    train.add_argument("--curriculum-start", type=float, default=0.2)
    train.add_argument("--curriculum-end", type=float, default=0.8)
    train.add_argument("--validation-horizons", type=parse_horizons, default=(1, 10, 50))
    train.add_argument("--selection-horizon", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--num-layers", type=int, default=1)
    train.add_argument("--seed", type=int, default=22)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--residual-penalty", type=float, default=1e-4)
    check = commands.add_parser("evaluate", help="Evaluate trained weights or the zero baseline")
    check.add_argument("--data", type=Path, default=DEFAULT_DATA)
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--baseline", action="store_true")
    check.add_argument("--split", choices=("validation", "test"), default="validation")
    check.add_argument("--horizons", type=parse_horizons, default=(1, 10, 50, 100, 0))
    check.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    check.add_argument("--batch-size", type=int, default=4)
    check.add_argument("--chunk-steps", type=int, default=100)
    check.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = ResidualDataset(args.data)
    if args.operation == "inspect":
        print(
            json.dumps(
                dict(
                    splits={k: len(v) for k, v in dataset.splits.items()},
                    sequences=len(dataset.records),
                    transitions=sum(len(dataset.load(s)["time"]) - 1 for s in dataset.records),
                    features=model.INPUT_SIZE,
                    outputs=model.OUTPUT_SIZE,
                    training_started=False,
                ),
                indent=2,
            )
        )
        return
    if args.operation == "evaluate":
        cfg = TrainConfig(batch_size=args.batch_size, chunk_steps=args.chunk_steps)
        if args.baseline:
            network = model.ModelConfig()
            parameters = model.initialize(network, jax.random.PRNGKey(0))
            mean, scale = jnp.zeros(model.INPUT_SIZE), jnp.ones(model.INPUT_SIZE)
        else:
            parameters, mean, scale, network, _ = model.load_checkpoint(args.weights)
        report = dict(
            split=args.split,
            baseline=bool(args.baseline),
            training_started=False,
            metrics=evaluate_horizons(
                dataset,
                parameters,
                mean,
                scale,
                network,
                cfg,
                args.device,
                split=args.split,
                horizons=args.horizons,
            ),
        )
        if args.output:
            write_report(args.output, report)
        print(json.dumps(json_ready(report), indent=2, allow_nan=False))
        return
    try:
        cfg = TrainConfig(
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            epochs=args.epochs,
            chunk_steps=args.chunk_steps,
            rollout_steps=args.rollout_steps,
            batch_size=args.batch_size,
            min_rollout_steps=args.min_rollout_steps,
            horizon_schedule=args.horizon_schedule,
            curriculum_start=args.curriculum_start,
            curriculum_end=args.curriculum_end,
            validation_horizons=args.validation_horizons,
            selection_horizon=args.selection_horizon,
            seed=args.seed,
            learning_rate=args.learning_rate,
            residual_penalty=args.residual_penalty,
        )
    except ValueError as exc:
        parser.error(str(exc))
    fit(dataset, args.output, cfg, args.device)


if __name__ == "__main__":
    main()
