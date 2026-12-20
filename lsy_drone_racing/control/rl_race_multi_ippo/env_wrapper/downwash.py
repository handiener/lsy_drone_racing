"""Crazyflow's far-field CF2.1B downwash model for a two-drone race.

Model and coefficients from https://learnsyslab.github.io/crazyflow/examples/plugins/#downwash
Based on Bauersfeld et al. (arXiv:2403.13321) and Su et al. (arXiv:2207.09645).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from collections.abc import Callable

    from crazyflow.sim.data import SimData
    from jax import Array


ACTIVE_KEY = "downwash_active"
AIR_DENSITY = 1.225
PROPELLER_RADIUS = 0.0275
MOTOR_DISTANCE = 0.10
THRUST_DECAY = 0.07


def downwash_wrench(data: SimData, active: Array) -> tuple[Array, Array]:
    """Return the force and torque from the other drone, in world coordinates."""
    state, params = data.states, data.params
    rotation = Rotation.from_quat(state.quat).as_matrix()
    mixing = params.mixing_matrix
    roll, pitch = mixing[..., 0, :], mixing[..., 1, :]
    offsets = params.L[..., None] * jnp.stack((-pitch, roll, jnp.zeros_like(roll)), axis=-1)
    rotor_pos = state.pos[..., None, :] + jnp.einsum("...ij,...rj->...ri", rotation, offsets)
    samples = jnp.concatenate((rotor_pos, state.pos[..., None, :]), axis=-2)

    # Each drone samples the other drone's jet at its four rotors and center of mass.
    source_rotation = rotation[:, ::-1]
    toward_source = state.pos[:, ::-1, None, :] - samples
    source_frame = jnp.einsum("...ji,...sj->...si", source_rotation, toward_source)
    axial = source_frame[..., 2] / MOTOR_DISTANCE
    radial = jnp.linalg.norm(source_frame[..., :2], axis=-1) / MOTOR_DISTANCE
    jet_distance = jnp.maximum(axial + 5.817, 1e-6)
    width_ratio = radial / (0.07668 * jet_distance)
    disk_area = mixing.shape[-1] * jnp.pi * PROPELLER_RADIUS**2
    weight = jnp.broadcast_to(params.mass[..., 0] * -params.gravity_vec[..., 2], active.shape)
    hover_speed = jnp.sqrt(weight[:, ::-1] / (2 * AIR_DENSITY * disk_area))
    jet_speed = 10.11 * hover_speed[..., None] / jet_distance
    jet_speed /= (1 + (jnp.sqrt(2.0) - 1) * width_ratio**2) ** 2
    jet_speed = jnp.where(axial > 0.1, jet_speed, 0.0)

    source_up = source_rotation[..., :, 2]
    target_up = rotation[..., :, 2]
    alignment = jnp.sum(source_up * target_up, axis=-1)
    rpm = state.rotor_vel
    curve = params.rpm2thrust
    thrust = curve[..., 0] + curve[..., 1] * rpm + curve[..., 2] * rpm**2
    rotor_loss = -THRUST_DECAY * jet_speed[..., :-1] * alignment[..., None] * thrust
    lift_change = jnp.sum(rotor_loss, axis=-1, keepdims=True) * target_up

    wind_world = -jet_speed[..., -1, None] * source_up
    wind_body = jnp.einsum("...ji,...j->...i", rotation, wind_world)
    drag_body = -jnp.einsum("...ij,...j->...i", params.drag_matrix, wind_body)
    force = lift_change + jnp.einsum("...ij,...j->...i", rotation, drag_body)
    roll_pitch = jnp.einsum("...ij,...j->...i", mixing[..., :2, :], rotor_loss * params.L)
    torque = jnp.einsum("...ij,...j->...i", rotation[..., :, :2], roll_pitch)
    pair_active = (active & active[:, ::-1])[..., None]
    return jnp.where(pair_active, force, 0), jnp.where(pair_active, torque, 0)


def integrate_with_downwash(
    integrate: Callable[[SimData], SimData],
) -> Callable[[SimData], SimData]:
    """Add the pair wrench for one physics substep and restore the underlying disturbances."""

    def step(data: SimData) -> SimData:
        if ACTIVE_KEY not in data.plugins:
            return integrate(data)
        state = data.states
        force, torque = downwash_wrench(data, data.plugins[ACTIVE_KEY])
        forced = state.replace(force=state.force + force, torque=state.torque + torque)
        advanced = integrate(data.replace(states=forced))
        return advanced.replace(
            states=advanced.states.replace(force=state.force, torque=state.torque)
        )

    return step
