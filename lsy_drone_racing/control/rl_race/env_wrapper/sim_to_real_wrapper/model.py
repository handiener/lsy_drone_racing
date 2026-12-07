"""Portable deterministic plant LSTM; independent of actor architecture and stack."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

SCHEMA = "cf2_residual_lstm_v1"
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

    def __post_init__(self) -> None:
        """Reject inconsistent clocks, shapes, limits, and backend settings."""
        if self.hidden_size < 1 or self.frequency_hz != 50:
            raise ValueError("Positive hidden_size and 50 Hz residual updates are required")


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
    return dict(
        lstm_kernel=jax.random.normal(key, (INPUT_SIZE + h, 4 * h)) / jnp.sqrt(INPUT_SIZE + h),
        lstm_bias=jnp.zeros(4 * h).at[h : 2 * h].set(1.0),
        head_kernel=jnp.zeros((h, OUTPUT_SIZE)),
        head_bias=jnp.zeros(OUTPUT_SIZE),
    )


def zeros(shape: Any, config: Any) -> Any:
    """Create independent hidden and cell states for each leading batch element."""
    z = jnp.zeros((*shape, config.hidden_size), jnp.float32)
    return z, z


def predict(parameters: Any, mean: Any, scale: Any, inputs: Any, carry: Any) -> Any:
    """Advance one causal plant-memory step and predict a six-dimensional correction."""
    h, c = carry
    x = (inputs - mean) / scale
    gates = jnp.concatenate((x, h), -1) @ parameters["lstm_kernel"] + parameters["lstm_bias"]
    i, f, g, o = jnp.split(gates, 4, -1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
    h = jax.nn.sigmoid(o) * jnp.tanh(c)
    return (h, c), h @ parameters["head_kernel"] + parameters["head_bias"]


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
            metadata.get("schema") != SCHEMA
            or metadata.get("command_semantics") != COMMAND_SEMANTICS
        ):
            raise ValueError("Incompatible residual schema or command convention")
        if not metadata.get("trained", False) and not allow_untrained:
            raise ValueError("Refusing an untrained residual checkpoint for PPO")
        config = ModelConfig(**metadata["model"])
        h = config.hidden_size
        shapes = dict(
            lstm_kernel=(INPUT_SIZE + h, 4 * h),
            lstm_bias=(4 * h,),
            head_kernel=(h, OUTPUT_SIZE),
            head_bias=(OUTPUT_SIZE,),
        )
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
