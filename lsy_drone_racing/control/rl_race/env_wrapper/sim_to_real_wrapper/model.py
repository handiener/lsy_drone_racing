"""Portable deterministic plant LSTM; independent of actor architecture and stack."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

SCHEMA = "cf2_residual_lstm_v2"
INPUT_SIZE, OUTPUT_SIZE = 20, 6
FEATURES = (
    "body_velocity_xyz",
    "body_angular_velocity_xyz",
    "rotation_matrix_row_major_9",
    "command_roll_pitch_yaw_thrust",
    "height_m",
)
COMMAND_SEMANTICS = "absolute_roll_pitch_yaw_rad_collective_N"


@dataclass(frozen=True)
class ModelConfig:
    """Describe the plant LSTM independently of the policy network."""

    hidden_size: int = 64
    frequency_hz: int = 50
    num_layers: int = 1

    def __post_init__(self) -> None:
        """Reject inconsistent clocks, shapes, limits, and backend settings."""
        if (
            any(not isinstance(n, int) or n < 1 for n in (self.hidden_size, self.num_layers))
            or self.frequency_hz != 50
        ):
            raise ValueError("Positive integer hidden_size/num_layers and 50 Hz are required")


def features(pos: Any, quat: Any, vel: Any, ang_vel: Any, command: Any) -> Any:
    """Physical inputs only: no horizontal position, gate IDs, or race progress."""
    rotation = Rotation.from_quat(quat).as_matrix()
    velocity = jnp.einsum("...ji,...j->...i", rotation, vel)
    return jnp.concatenate(
        (velocity, ang_vel, rotation.reshape((*pos.shape[:-1], 9)), command, pos[..., 2:3]), -1
    ).astype(jnp.float32)


def initialize(config: Any, key: Any) -> Any:
    """Create trainable LSTM parameters with a zero residual output head."""
    h = config.hidden_size
    parameters = dict(head_kernel=jnp.zeros((h, OUTPUT_SIZE)), head_bias=jnp.zeros(OUTPUT_SIZE))
    for layer in range(config.num_layers):
        suffix = f"_{layer}" if layer else ""
        size = (INPUT_SIZE if layer == 0 else h) + h
        layer_key = jax.random.fold_in(key, layer) if layer else key
        parameters[f"lstm_kernel{suffix}"] = jax.random.normal(layer_key, (size, 4 * h)) / jnp.sqrt(
            size
        )
        parameters[f"lstm_bias{suffix}"] = jnp.zeros(4 * h).at[h : 2 * h].set(1.0)
    return parameters


def zeros(shape: Any, config: Any) -> Any:
    """Create independent hidden and cell states for each leading batch element."""
    z = jnp.zeros((*shape, config.num_layers, config.hidden_size), jnp.float32)
    return z, z


def select_memory(new: Any, old: Any, mask: Any) -> Any:
    """Select all recurrent layers independently for each leading batch element."""
    return jax.tree.map(
        lambda a, b: jnp.where(mask.reshape((*mask.shape, *((1,) * (a.ndim - mask.ndim)))), a, b),
        new,
        old,
    )


def predict(parameters: Any, mean: Any, scale: Any, inputs: Any, carry: Any) -> Any:
    """Advance one causal plant-memory step and predict a six-dimensional correction."""
    h, c = carry
    x = (inputs - mean) / scale
    hidden, cells = [], []
    for layer in range(h.shape[-2]):
        suffix = f"_{layer}" if layer else ""
        gates = (
            jnp.concatenate((x, h[..., layer, :]), -1) @ parameters[f"lstm_kernel{suffix}"]
            + parameters[f"lstm_bias{suffix}"]
        )
        i, f, g, o = jnp.split(gates, 4, -1)
        cell = jax.nn.sigmoid(f) * c[..., layer, :] + jax.nn.sigmoid(i) * jnp.tanh(g)
        x = jax.nn.sigmoid(o) * jnp.tanh(cell)
        hidden.append(x)
        cells.append(cell)
    memory = jnp.stack(hidden, axis=-2), jnp.stack(cells, axis=-2)
    return memory, x @ parameters["head_kernel"] + parameters["head_bias"]


def save_checkpoint(
    path: Any, parameters: Any, mean: Any, scale: Any, config: Any, metadata: Any
) -> Any:
    """Write portable arrays and explicit provenance without pickle."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Portable residual checkpoints require .npz")
    header = dict(
        schema=SCHEMA,
        model=asdict(config),
        input_size=INPUT_SIZE,
        output_size=OUTPUT_SIZE,
        features=FEATURES,
        command_semantics=COMMAND_SEMANTICS,
        output_semantics="body_linear_acceleration_m_s2_body_angular_acceleration_rad_s2",
        **metadata,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **jax.device_get(parameters),
        mean=np.asarray(mean),
        scale=np.asarray(scale),
        metadata_json=np.asarray(json.dumps(header)),
    )


def load_checkpoint(path: Any, *, allow_untrained: Any = False) -> Any:
    """Validate a portable checkpoint before enabling residual inference."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Residual weights not found: {path}. "
            "Fit the residual first; training is never started automatically."
        )
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if (
            metadata.get("schema") not in (SCHEMA, "cf2_residual_lstm_v1")
            or metadata.get("command_semantics") != COMMAND_SEMANTICS
        ):
            raise ValueError("Incompatible residual schema or command convention")
        if not metadata.get("trained", False) and not allow_untrained:
            raise ValueError("Refusing an untrained residual checkpoint for PPO")
        config = ModelConfig(**metadata["model"])
        if metadata["schema"] == "cf2_residual_lstm_v1" and config.num_layers != 1:
            raise ValueError("The v1 checkpoint schema supports only one layer")
        h = config.hidden_size
        shapes = dict(
            lstm_kernel=(INPUT_SIZE + h, 4 * h),
            lstm_bias=(4 * h,),
            head_kernel=(h, OUTPUT_SIZE),
            head_bias=(OUTPUT_SIZE,),
        )
        for layer in range(1, config.num_layers):
            shapes[f"lstm_kernel_{layer}"] = (2 * h, 4 * h)
            shapes[f"lstm_bias_{layer}"] = (4 * h,)
        if set(archive.files) != set(shapes) | {"mean", "scale", "metadata_json"}:
            raise ValueError("Checkpoint parameter arrays do not match its architecture")
        parameters = {}
        for name, shape in shapes.items():
            value = np.asarray(archive[name], np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint array {name}")
            parameters[name] = jnp.asarray(value)
        mean, scale = np.asarray(archive["mean"]), np.asarray(archive["scale"])
        if (
            mean.shape != (INPUT_SIZE,)
            or scale.shape != (INPUT_SIZE,)
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid normalization")
    return parameters, jnp.asarray(mean), jnp.asarray(scale), config, metadata
