"""Nominal racing path: one cubic Hermite curve per leg of the gate sequence.

Leg k ends in the center of gate ``gate_sequence[k]`` and starts in the center of the previous
gate in the sequence (leg 0 starts at the official takeoff position, leaving it straight up). The
gate tangents follow the gates' passing normals, so the curve crosses each gate through its opening
in the required direction. Where a leg passes closer than ``POLE_CLEARANCE`` to an obstacle pole
(below its top), its points are pushed out horizontally to that distance, so the path goes around
the pole instead of through it. The path is used for the start states between gates and for the
arc-length progress reward. All functions are batched over worlds and jittable.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.scipy.spatial.transform import Rotation

N_SEGMENTS = 32  # Polyline resolution for arc length and projection.
POLE_CLEARANCE = 0.3  # Horizontal distance [m] the path keeps from obstacle poles.
UP = jnp.array([0.0, 0.0, 1.0])


def passing_normals(gates_quat: Array, gate_ids: Array, direction: Array) -> Array:
    """Unit normals pointing in the required passing direction, shape (n, 3)."""
    rows = jnp.arange(gate_ids.shape[0])
    normal = Rotation.from_quat(gates_quat[rows, gate_ids]).apply(jnp.array([1.0, 0.0, 0.0]))
    return normal * direction[:, None]


def leg_control_points(
    gates_pos: Array,
    gates_quat: Array,
    gate_sequence: Array,
    gate_sequence_direction: Array,
    leg: Array,
    start_pos: Array,
) -> tuple[Array, Array, Array, Array]:
    """Hermite control points (p0, t0, p1, t1) of leg ``leg`` per world.

    Args:
        gates_pos: (n, n_gates, 3) gate centers.
        gates_quat: (n, n_gates, 4) gate orientations (xyzw).
        gate_sequence: (n_seq,) gate IDs in passing order.
        gate_sequence_direction: (n_seq,) +1/-1 passing direction per entry.
        leg: (n,) leg index in [0, n_seq); leg k ends at sequence entry k.
        start_pos: (3,) or (n, 3) official takeoff position, start of leg 0.
    """
    count = leg.shape[0]
    rows = jnp.arange(count)
    leg = jnp.clip(leg, 0, gate_sequence.shape[0] - 1)
    end_ids = gate_sequence[leg]
    prev_ids = gate_sequence[jnp.maximum(leg - 1, 0)]
    p1 = gates_pos[rows, end_ids]
    n1 = passing_normals(gates_quat, end_ids, gate_sequence_direction[leg])
    first = (leg == 0)[:, None]
    p0 = jnp.where(first, jnp.broadcast_to(start_pos, (count, 3)), gates_pos[rows, prev_ids])
    n0_gate = passing_normals(
        gates_quat, prev_ids, gate_sequence_direction[jnp.maximum(leg - 1, 0)]
    )
    chord = p1 - p0
    length = jnp.linalg.norm(chord, axis=-1, keepdims=True)
    # Leg 0 leaves the takeoff pad vertically instead of skimming the floor toward the first gate.
    n0 = jnp.where(first, UP, n0_gate)
    return p0, length * n0, p1, length * n1


def avoid_poles(points: Array, obstacles_pos: Array | None, clearance: float = POLE_CLEARANCE) -> Array:
    """Bend a sampled leg sideways around every obstacle pole it passes closer than ``clearance``.

    Poles stand on the floor and end at their position's height, so only parts of the leg below
    the top (plus the clearance) count. For each pole, the leg's closest point moves away from the
    pole, perpendicular to the leg, until it is ``clearance`` from the pole's axis; neighbouring
    points follow with a smooth, flat-topped weight over about ``1.2 * clearance`` of arc length,
    and the leg's ends (the gate centers) stay fixed. A final radial projection guarantees the
    clearance where the smooth bend falls short.

    Args:
        points: (n, m, 3) points along one leg, in order.
        obstacles_pos: (n, n_obstacles, 3) pole tops, or None for no obstacles.
        clearance: Horizontal distance to keep from each pole's axis [m].
    """
    if obstacles_pos is None or obstacles_pos.shape[1] == 0:
        return points
    xy, z = points[..., :2], points[..., 2]
    step = jnp.linalg.norm(jnp.diff(xy, axis=1), axis=-1)
    cumulative = jnp.concatenate([jnp.zeros_like(step[:, :1]), jnp.cumsum(step, axis=1)], axis=1)
    length = cumulative[:, -1:]
    # Horizontal unit normals of the leg (central differences).
    tangent = jnp.concatenate([xy[:, 1:2] - xy[:, :1], xy[:, 2:] - xy[:, :-2], xy[:, -1:] - xy[:, -2:-1]], axis=1)
    tangent = tangent / jnp.maximum(jnp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
    normal = jnp.stack([-tangent[..., 1], tangent[..., 0]], axis=-1)
    ends = jnp.clip(jnp.minimum(cumulative, length - cumulative) / clearance, 0.0, 1.0)
    rows = jnp.arange(points.shape[0])
    width = 1.2 * clearance
    for j in range(obstacles_pos.shape[1]):
        pole = obstacles_pos[:, j]  # (n, 3)
        offset = xy - pole[:, None, :2]
        dist = jnp.linalg.norm(offset, axis=-1)
        below = z < pole[:, None, 2] + clearance
        closest = jnp.argmin(jnp.where(below, dist, jnp.inf), axis=1)
        gap = dist[rows, closest]
        side = jnp.sign(jnp.sum(offset[rows, closest] * normal[rows, closest], axis=-1))
        side = jnp.where(side == 0, 1.0, side)
        shift = jnp.where(below[rows, closest], jnp.maximum(clearance - gap, 0.0), 0.0)
        along = (cumulative - cumulative[rows, closest][:, None]) / width
        weight = jnp.exp(-(along**4)) * ends
        xy = xy + (side * shift)[:, None, None] * weight[..., None] * normal
    # Safety: project anything still inside a clearance circle radially onto its edge.
    for j in range(obstacles_pos.shape[1]):
        pole = obstacles_pos[:, None, j]
        offset = xy - pole[..., :2]
        dist = jnp.linalg.norm(offset, axis=-1, keepdims=True)
        away = jnp.where(dist > 1e-6, offset / jnp.maximum(dist, 1e-6), jnp.array([1.0, 0.0]))
        below = z[..., None] < pole[..., 2:] + clearance
        xy = xy + jnp.where(below, jnp.maximum(clearance - dist, 0.0), 0.0) * away
    return jnp.concatenate([xy, z[..., None]], axis=-1)


def leg_point(
    p0: Array, t0: Array, p1: Array, t1: Array, s: Array, obstacles_pos: Array | None = None
) -> tuple[Array, Array]:
    """Point and unit tangent at s in [0, 1] of the leg routed around the poles, (n, 3) each.

    Interpolates the leg's polyline (see ``polyline``), so the start states lie on the same path
    as the progress reward.
    """
    points, _ = polyline(p0, t0, p1, t1, obstacles_pos)
    x = s * N_SEGMENTS
    i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, N_SEGMENTS - 1)
    frac = (x - i)[:, None]
    rows = jnp.arange(points.shape[0])
    a, b = points[rows, i], points[rows, i + 1]
    tangent = (b - a) / jnp.maximum(jnp.linalg.norm(b - a, axis=-1, keepdims=True), 1e-9)
    return a + frac * (b - a), tangent


def hermite(p0: Array, t0: Array, p1: Array, t1: Array, s: Array) -> tuple[Array, Array]:
    """Point and derivative d/ds of the cubic Hermite curve at s in [0, 1].

    ``s`` broadcasts against the leading axes of the control points: (n,) gives (n, 3),
    (n, m) gives (n, m, 3).
    """
    extra = s.ndim - p0.ndim + 1
    p0, t0, p1, t1 = (x.reshape(x.shape[:1] + (1,) * extra + x.shape[1:]) for x in (p0, t0, p1, t1))
    s = s[..., None]
    s2, s3 = s * s, s * s * s
    point = (
        (2 * s3 - 3 * s2 + 1) * p0
        + (s3 - 2 * s2 + s) * t0
        + (-2 * s3 + 3 * s2) * p1
        + (s3 - s2) * t1
    )
    tangent = (6 * s2 - 6 * s) * p0 + (3 * s2 - 4 * s + 1) * t0 + (6 * s - 6 * s2) * p1
    tangent = tangent + (3 * s2 - 2 * s) * t1
    return point, tangent


def polyline(
    p0: Array, t0: Array, p1: Array, t1: Array, obstacles_pos: Array | None = None
) -> tuple[Array, Array]:
    """Sample each leg as a polyline: points (n, N+1, 3) and cumulative arc length (n, N+1).

    With ``obstacles_pos`` (n, n_obstacles, 3), the points keep ``POLE_CLEARANCE`` from the poles.
    """
    s = jnp.broadcast_to(jnp.linspace(0.0, 1.0, N_SEGMENTS + 1), (p0.shape[0], N_SEGMENTS + 1))
    points, _ = hermite(p0, t0, p1, t1, s)
    points = avoid_poles(points, obstacles_pos)
    seg = jnp.linalg.norm(jnp.diff(points, axis=1), axis=-1)
    cumulative = jnp.concatenate([jnp.zeros_like(seg[:, :1]), jnp.cumsum(seg, axis=1)], axis=1)
    return points, cumulative


def project(points: Array, cumulative: Array, pos: Array) -> tuple[Array, Array]:
    """Arc length of the closest point on the polyline, and the distance to it.

    Args:
        points: (n, N+1, 3) polyline vertices.
        cumulative: (n, N+1) arc length at each vertex.
        pos: (n, 3) query positions.
    """
    a, b = points[:, :-1], points[:, 1:]
    ab = b - a
    t = jnp.sum((pos[:, None] - a) * ab, axis=-1) / jnp.maximum(jnp.sum(ab * ab, axis=-1), 1e-12)
    t = jnp.clip(t, 0.0, 1.0)
    closest = a + t[..., None] * ab
    dist = jnp.linalg.norm(pos[:, None] - closest, axis=-1)
    best = jnp.argmin(dist, axis=1)
    rows = jnp.arange(pos.shape[0])
    seg_len = cumulative[:, 1:] - cumulative[:, :-1]
    arc = cumulative[rows, best] + t[rows, best] * seg_len[rows, best]
    return arc, dist[rows, best]


def arc_progress(
    gates_pos: Array,
    gates_quat: Array,
    gate_sequence: Array,
    gate_sequence_direction: Array,
    leg: Array,
    start_pos: Array,
    prev_pos: Array,
    pos: Array,
    lateral_weight: float = 0.0,
    obstacles_pos: Array | None = None,
) -> Array:
    """Change of the path potential arc(p) - lateral_weight * dist(p, path), shape (n,).

    Without the lateral term, any position beyond the gate's plane projects onto the end of
    the leg, so flying past the gate *beside* the opening would collect the full progress
    without passing the gate. Subtracting the distance to the path removes that shortcut; as a
    potential difference it only rewards changes, so a constant offset (e.g. a cut corner) costs
    nothing over time.
    ``obstacles_pos`` (n, n_obstacles, 3) routes the path around the poles (see ``avoid_poles``).
    """
    controls = leg_control_points(
        gates_pos, gates_quat, gate_sequence, gate_sequence_direction, leg, start_pos
    )
    points, cumulative = polyline(*controls, obstacles_pos=obstacles_pos)
    arc_before, dist_before = project(points, cumulative, prev_pos)
    arc_after, dist_after = project(points, cumulative, pos)
    return (arc_after - lateral_weight * dist_after) - (arc_before - lateral_weight * dist_before)
