"""Slow geometric reference followers, with batched SI attitude/thrust commands."""

from typing import Any

import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from ..env_wrapper import path
from ..env_wrapper.actions import ActionConfig


def load(document: dict) -> dict:
    """Validate a portable controller specification without loading network weights."""
    import math

    if document.get("reference") not in {"hermite", "polyline"}:
        raise ValueError("PD reference must be hermite or polyline")
    for key in ("speed", "lookahead", "kp", "kd"):
        value = document.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid PD {key}")
    ki = document.get("ki", 0.0)
    if not isinstance(ki, (int, float)) or not math.isfinite(ki) or ki < 0:
        raise ValueError("Invalid PID ki")
    return dict(
        kind="pd",
        format_version="reference_pd_v1",
        stage="controller",
        steps=0,
        network=dict(document),
        env=dict(action=vars(ActionConfig(80, 80, 70, thrust_min=0.0, thrust_max=0.8))),
        freq=50,
    )


def guide(config: dict, track: Any) -> Any:
    """Build local guides; reference assets are owned by this stack alone."""
    from . import pd_reference

    return pd_reference.build(track, smooth=config["reference"] == "hermite")


def command(config: dict, data: Any, reference: Any, carry: Any) -> Any:
    """Follow the current directed gate leg, including a point beyond its crossing.

    A distance-gated reference cursor prevents corner cutting and never jumps to
    a later part of a crossing leg. Cursor/leg state lives in the opponent carry,
    resets per world, and contains no neural weights.
    """
    states = data.sim_data.states
    pos, vel = states.pos[:, 1], states.vel[:, 1]
    leg = jnp.minimum(data.n_gates_passed[:, 1], data.gate_sequence.shape[0] - 1)
    args = (
        data.gates_pos,
        data.gates_quat,
        data.gate_sequence,
        data.gate_sequence_direction,
        leg,
        data.takeoff_pos[:, 1].at[:, 2].set(jnp.maximum(data.takeoff_pos[:, 1, 2], 0.35)),
    )
    points, _ = reference(*args)
    ids = data.gate_sequence[leg]
    normal = path.passing_normals(data.gates_quat, ids, data.gate_sequence_direction[leg])
    # A gate-centre-only target can converge without crossing the gate plane.
    points = jnp.concatenate((points, points[:, -1:] + normal[:, None] * 0.35), axis=1)
    segment = jnp.diff(points, axis=1)
    length = jnp.maximum(jnp.linalg.norm(segment, axis=-1), 1e-6)
    rows = jnp.arange(pos.shape[0])
    arc = jnp.concatenate((jnp.zeros_like(length[:, :1]), jnp.cumsum(length, axis=-1)), -1)
    cursor = jnp.where((carry[1][:, 1] == leg) & (carry[1][:, 2] > 0), carry[1][:, 0], 0.0)
    cursor = jnp.minimum(cursor, arc[:, -1])
    nearest = jnp.minimum(jnp.sum(arc <= cursor[:, None], -1) - 1, length.shape[-1] - 1)
    fraction = (cursor - arc[rows, nearest]) / length[rows, nearest]
    current_target = points[rows, nearest] + fraction[:, None] * segment[rows, nearest]
    error = jnp.linalg.norm(pos - current_target, axis=-1)
    tracking_radius = min(config["lookahead"] * 0.3, 0.07)
    tracking_scale = jnp.clip((tracking_radius - error) / (tracking_radius * 0.6), 0.0, 1.0)
    target_arc = jnp.minimum(cursor + tracking_scale * config["speed"] / 50.0, arc[:, -1])
    index = jnp.minimum(jnp.sum(arc <= target_arc[:, None], -1) - 1, length.shape[-1] - 1)
    fraction = (target_arc - arc[rows, index]) / length[rows, index]
    target = points[rows, index] + fraction[:, None] * segment[rows, index]
    target = target.at[:, 2].set(jnp.maximum(target[:, 2], 0.35))
    desired_vel = config["speed"] * segment[rows, index] / length[rows, index, None]
    desired_vel = jnp.where(
        (target_arc < arc[:, -1])[:, None], desired_vel * tracking_scale[:, None], 0.0
    )
    # Integral action cancels steady bias from the learned plant. Without it a
    # tight tracking gate can hold the cursor forever at a biased hover point.
    integral = jnp.clip(carry[1][:, 3:6] + jnp.clip(target - pos, -0.3, 0.3) / 50.0, -1.5, 1.5)
    acceleration = (
        config["kp"] * (target - pos)
        + config["kd"] * (desired_vel - vel)
        + config.get("ki", 0.0) * integral
    )
    acceleration = jnp.clip(acceleration, -3.0, 3.0)
    specific = acceleration + jnp.array([0.0, 0.0, 9.81])
    vertical = specific / jnp.linalg.norm(specific, axis=-1, keepdims=True)
    roll = jnp.arcsin(jnp.clip(-vertical[:, 1], -1, 1))
    pitch = jnp.arctan2(vertical[:, 0], vertical[:, 2])
    actual_z = Rotation.from_quat(states.quat[:, 1]).apply(jnp.array([0.0, 0.0, 1.0]))
    mass = jnp.broadcast_to(data.sim_data.params.mass, (*states.pos.shape[:2], 1))[:, 1, 0]
    thrust = jnp.clip(mass * jnp.sum(specific * actual_z, -1), 0.0, 0.8)
    memory = tuple(jnp.zeros_like(x) for x in carry)
    memory = (
        memory[0],
        memory[1]
        .at[:, 0]
        .set(target_arc)
        .at[:, 1]
        .set(leg)
        .at[:, 2]
        .set(1.0)
        .at[:, 3:6]
        .set(integral),
    )
    return memory, jnp.stack((roll, pitch, jnp.zeros_like(roll), thrust), -1)
