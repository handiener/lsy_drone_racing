"""Explicit residual fitting CLI. Importing or running inspect never starts training.

Fit uses original Crazyflow with recorded host commands on a 2 ms physics grid, without
an assumed transport delay. LSTM and motor/controller state persist across ordered TBPTT
blocks; their gradients are detached between updates.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import model
from .data import ResidualDataset, chunks
from .physics import CrazyflowTransitions

DEFAULT_DATA = Path(__file__).resolve().parents[5] / "single_residual_data"


@dataclass(frozen=True)
class TrainConfig:
    """Specify explicit residual fitting and truncated gradient lengths."""

    hidden_size: int = 64
    chunk_steps: int = 100
    rollout_steps: int = 10
    batch_size: int = 4
    epochs: int = 100
    learning_rate: float = 3e-4
    residual_penalty: float = 1e-4
    seed: int = 22


def sequence_loss(
    parameters: Any, carry: Any, batch: Any, *, physics: Any, mean: Any, scale: Any, cfg: Any
) -> Any:
    """Multi-step windows let model error feed back into subsequent residual inputs."""

    def step(carry: Any, row: Any) -> Any:
        """Advance the original physics over the recorded substep command schedule."""
        sd, memory = carry
        anchor = (row["index"] % cfg.rollout_steps == 0) & row["valid"]
        measured = {
            k: jnp.where(anchor[:, None, None], row[k][:, None], getattr(sd.states, k))
            for k in ("pos", "quat", "vel", "ang_vel")
        }
        sd = sd.replace(states=sd.states.replace(**measured))
        old = sd
        x = model.features(
            sd.states.pos[:, 0],
            sd.states.quat[:, 0],
            sd.states.vel[:, 0],
            sd.states.ang_vel[:, 0],
            row["command"],
        )
        new_memory, residual = model.predict(parameters, mean, scale, x, memory)
        active = row["command"][:, 3] > 0
        limits = jnp.array([50.0] * 3 + [1500.0] * 3)
        residual = jnp.where(active[:, None], jnp.clip(residual, -limits, limits), 0.0)
        sd = physics.step(sd, row["command_substeps"], residual)
        s = sd.states
        position = jnp.sum(((s.pos[:, 0] - row["next_pos"]) / 0.10) ** 2, -1)
        velocity = jnp.sum(((s.vel[:, 0] - row["next_vel"]) / 0.30) ** 2, -1)
        omega = jnp.sum(((s.ang_vel[:, 0] - row["next_ang_vel"]) / 2.0) ** 2, -1)
        dot = jnp.sum(s.quat[:, 0] * row["next_quat"], -1)
        orientation = 20 * jnp.maximum(1 - dot**2, 0.0)
        regularizer = (
            jnp.mean((residual / jnp.array([10.0] * 3 + [100.0] * 3)) ** 2, -1)
            * cfg.residual_penalty
        )
        mask = row["loss_mask"] & row["valid"]
        loss = jnp.sum(
            jnp.where(mask, position + velocity + omega + orientation + regularizer, 0.0)
        )

        def freeze(new: Any, previous: Any) -> Any:
            """Preserve inactive worlds while padded sequence entries are evaluated."""
            if hasattr(new, "shape") and new.ndim >= 2 and new.shape[:2] == (physics.batch_size, 1):
                return jnp.where(
                    row["valid"].reshape((-1, 1) + ((1,) * (new.ndim - 2))), new, previous
                )
            return new

        sd = jax.tree.map(freeze, sd, old)
        memory = jax.tree.map(
            lambda new, previous: jnp.where(row["valid"][:, None], new, previous),
            new_memory,
            memory,
        )
        return (sd, memory), (loss, jnp.sum(mask))

    carry, (loss, count) = jax.lax.scan(step, carry, batch)
    return jnp.sum(loss) / jnp.maximum(jnp.sum(count), 1), (carry, jnp.sum(count))


def fit(dataset: Any, output: Any, cfg: Any, device: Any) -> Any:
    """Called only by the explicit 'fit' command; no PPO or W&B side effects."""
    mean, scale = map(jnp.asarray, dataset.normalization())
    network = model.ModelConfig(cfg.hidden_size)
    parameters = model.initialize(network, jax.random.PRNGKey(cfg.seed))
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(cfg.learning_rate))
    optimizer_state = optimizer.init(parameters)
    engines = {}

    def engine(n: Any) -> Any:
        """Reuse a simulator with the required batch shape."""
        if n not in engines:
            engines[n] = CrazyflowTransitions(n, device)
        return engines[n]

    updates = {}
    validation_cache = {}

    def update_for(n: Any) -> Any:
        """Reuse a compiled TBPTT update for one batch shape."""
        if n not in updates:
            physics = engine(n)

            def update(parameters: Any, opt_state: Any, carry: Any, batch: Any) -> Any:
                """Update supervised blocks and detach their carried physical and LSTM state."""

                def loss(p: Any) -> Any:
                    """Evaluate differentiable residual trajectory error for one block."""
                    return sequence_loss(
                        p, carry, batch, physics=physics, mean=mean, scale=scale, cfg=cfg
                    )

                (value, (carry, count)), grad = jax.value_and_grad(loss, has_aux=True)(parameters)

                def apply_update(state: Any) -> Any:
                    """Leave optimizer momentum unchanged during context-only warm-up blocks."""
                    current, opt = state
                    change, opt = optimizer.update(grad, opt, current)
                    return optax.apply_updates(current, change), opt

                parameters, opt_state = jax.lax.cond(
                    count > 0, apply_update, lambda state: state, (parameters, opt_state)
                )
                carry = jax.tree.map(jax.lax.stop_gradient, carry)
                return parameters, opt_state, carry, value, count

            updates[n] = jax.jit(update)
        return updates[n]

    best = float("inf")
    history = []
    output = Path(output)
    manifest_hash = hashlib.sha256((dataset.root / "manifest.json").read_bytes()).hexdigest()
    try:
        for epoch in range(cfg.epochs):
            total = 0.0
            samples = 0
            for ids, batch in dataset.batches(
                "train",
                cfg.batch_size,
                seed=cfg.seed + epoch,
                shuffle=True,
                chunk_steps=cfg.chunk_steps,
            ):
                physics = engine(len(ids))
                carry = (physics.initial(batch), model.zeros((len(ids),), network))
                for block in chunks(batch, cfg.chunk_steps):
                    parameters, optimizer_state, carry, value, count = update_for(len(ids))(
                        parameters, optimizer_state, carry, block
                    )
                    value, count = float(value), int(count)
                    if not np.isfinite(value):
                        raise FloatingPointError("Nonfinite residual loss; no checkpoint installed")
                    total += value * count
                    samples += count
            validation = evaluate(
                dataset,
                parameters,
                mean,
                scale,
                network,
                cfg,
                device,
                split="validation",
                engines=engines,
                compiled=validation_cache,
            )
            row = dict(
                epoch=epoch + 1, train_loss=total / max(samples, 1), validation_loss=validation
            )
            history.append(row)
            print(json.dumps(row), flush=True)
            if validation < best:
                best = validation
                io = dataset.manifest.get("recommended_io", {})
                model.save_checkpoint(
                    output,
                    parameters,
                    mean,
                    scale,
                    network,
                    dict(
                        trained=True,
                        epochs=epoch + 1,
                        dataset_manifest_sha256=manifest_hash,
                        train_sessions=dataset.splits["train"],
                        validation_sessions=dataset.splits["validation"],
                        physics=dict(
                            drone="cf21B_500",
                            frequency_hz=500,
                            command_reference="recorded_host_send",
                            imposed_post_send_delay_ms=0.0,
                            residual_scope="effective_host_command_to_measured_state_response",
                        ),
                        io=io,
                        best_validation_loss=best,
                    ),
                )
            output.with_suffix(".training.json").write_text(json.dumps(history, indent=2) + "\n")
    finally:
        for physics in engines.values():
            physics.close()


def evaluate(
    dataset: Any,
    parameters: Any,
    mean: Any,
    scale: Any,
    network: Any,
    cfg: Any,
    device: Any,
    *,
    split: Any = "validation",
    engines: Any = None,
    compiled: Any = None,
) -> Any:
    """Measure held-out trajectory prediction without updating model parameters."""
    total = 0.0
    samples = 0
    own_engines = engines is None
    engines = {} if engines is None else engines
    compiled = {} if compiled is None else compiled
    for ids, batch in dataset.batches(split, cfg.batch_size, chunk_steps=cfg.chunk_steps):
        n = len(ids)
        if n not in engines:
            engines[n] = CrazyflowTransitions(n, device)
        physics = engines[n]
        carry = (physics.initial(batch), model.zeros((len(ids),), network))
        if n not in compiled:

            def loss(p: Any, carry: Any, block: Any, physics: Any = physics) -> Any:
                """Evaluate a held-out block with a reused compiled physics graph."""
                return sequence_loss(
                    p, carry, block, physics=physics, mean=mean, scale=scale, cfg=cfg
                )

            compiled[n] = jax.jit(loss)
        for block in chunks(batch, cfg.chunk_steps):
            value, (carry, count) = compiled[n](parameters, carry, block)
            total += float(value) * int(count)
            samples += int(count)
    if own_engines:
        for physics in engines.values():
            physics.close()
    return total / max(samples, 1)


def main() -> None:
    """Parse the explicit command and execute the requested offline operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    inspect = commands.add_parser("inspect", help="Validate dataset and print shapes; never train")
    inspect.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train = commands.add_parser("fit", help="Explicitly begin residual fitting")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "weights/residual.npz"
    )
    train.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--chunk-steps", type=int, default=100)
    train.add_argument("--rollout-steps", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--hidden-size", type=int, default=64)
    args = parser.parse_args()
    dataset = ResidualDataset(args.data)
    if args.operation == "inspect":
        counts = {name: len(ids) for name, ids in dataset.splits.items()}
        transitions = sum(len(dataset.load(s)["time"]) - 1 for s in dataset.records)
        print(
            json.dumps(
                dict(
                    splits=counts,
                    sequences=len(dataset.records),
                    transitions=transitions,
                    features=model.INPUT_SIZE,
                    outputs=model.OUTPUT_SIZE,
                    training_started=False,
                ),
                indent=2,
            )
        )
        return
    if (
        min(args.epochs, args.chunk_steps, args.rollout_steps, args.batch_size, args.hidden_size)
        < 1
    ):
        parser.error("All training sizes must be positive")
    cfg = TrainConfig(
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        chunk_steps=args.chunk_steps,
        rollout_steps=args.rollout_steps,
        batch_size=args.batch_size,
    )
    fit(dataset, args.output, cfg, args.device)


if __name__ == "__main__":
    main()
