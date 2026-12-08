"""A slow gate-following PID controller, as a pure JAX function (batched, jittable).

It flies the configured gate order without a planned path, so it is a predictable, beatable
opponent for multi-drone training and runs inside the vectorized training env as well as behind
the official controller interface (``lsy_drone_racing/control/pid_race_controller.py``).

The path to the current gate-order entry is a polyline ``A -> W0 -> W1 -> W2 -> B -> C``: ``A``
the previous gate's exit point (the start position for the first gate), ``W*`` detour waypoints
beside obstacle poles a straight leg would pass within ``clearance`` (else midpoints), ``B`` the
entry point ``entry`` before the gate on its axis and ``C`` the exit point ``exit`` after it.
Per step:

1. Velocity reference: along the followed segment at ``speed``, slowed before corners by their
   angle, plus a cross-track pull back onto the segment and a short-range repulsion from poles.
2. PID on the velocity error (the integral is the position error relative to the moving
   reference; it absorbs mass and thrust errors) -> desired acceleration with a tilt limit ->
   collective thrust and roll/pitch at yaw 0.

It ignores other drones.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation as R

GRAVITY = 9.81
TAKEOFF_HEIGHT = 0.4  # m, the path to the first gate starts this high above the floor


@dataclass(frozen=True)
class PIDConfig:
    """Gains and path parameters; ``speed`` sets how fast (and how beatable) it is."""

    speed: float = 1.6  # m/s cruise speed on straight segments (default of init_state callers)
    entry: float = 0.6  # m, entry point distance before the gate plane (straight approach)
    exit: float = 0.25  # m, exit point distance after the gate plane
    lead: float = 0.15  # m, switch to the next segment this far before its end
    corner_speed: float = 0.5  # m/s at a 90-degree (or sharper) corner
    vertical_speed: float = 1.0  # m/s cap on steep legs (the split-S turnarounds)
    brake_accel: float = 2.5  # m/s^2, deceleration planned before corners
    lag: float = 0.25  # s, velocity-loop lag the braking accounts for
    tube: float = 0.1  # m, a drone this close to the gate axis in front of it goes through
    cross_gain: float = 2.5  # 1/s, pull back onto the segment
    straight_exit: bool = False  # see reference_velocity
    align_width: float = 0.15  # m, on the gate axis the speed drops linearly to 0 at this offset
    funnel_slope: float = 2.0  # back-off distance from the gate plane per metre of offset
    clearance: float = 0.4  # m, detour waypoints keep this horizontal distance to poles
    arena: tuple[float, float, float] = (2.2, 1.45, 1.8)  # m, |x|, |y| and top of path points
    obstacle_radius: float = 0.25  # m, emergency horizontal repulsion range of a pole
    obstacle_gain: float = 1.0  # m/s at the pole
    obstacle_top_margin: float = 0.15  # m, poles end at the obstacle z; above that, no repulsion
    kp: tuple[float, float, float] = (4.0, 4.0, 4.0)  # 1/s, on the velocity error
    ki: tuple[float, float, float] = (1.0, 1.0, 2.0)  # 1/s^2, on the integrated velocity error
    i_limit: tuple[float, float, float] = (0.3, 0.3, 0.3)  # m, integral clamp
    max_tilt_deg: float = 35.0
    max_accel_z: float = 4.0  # m/s^2 up
    min_accel_z: float = -4.0  # m/s^2 down (relative to gravity compensation)


def gate_entry(obs: dict, k: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Center and passing direction (unit) of gate-order entry ``k`` (clipped to the course)."""
    n_seq = obs["gate_sequence"].shape[-1]
    k = jnp.clip(k, 0, n_seq - 1)
    gate = jnp.take_along_axis(obs["gate_sequence"], k[..., None], axis=-1)[..., 0]
    sign = jnp.take_along_axis(obs["gate_sequence_direction"], k[..., None], axis=-1)[..., 0]
    center = jnp.take_along_axis(obs["gates_pos"], gate[..., None, None], axis=-2)[..., 0, :]
    quat = jnp.take_along_axis(obs["gates_quat"], gate[..., None, None], axis=-2)[..., 0, :]
    axis = R.from_quat(quat.reshape(-1, 4)).as_matrix()[..., :, 0].reshape(center.shape)
    return center, axis * jnp.sign(sign)[..., None]


def inside(cfg: PIDConfig, point: jax.Array) -> jax.Array:
    """Clip a path point into the arena (entry points of gates near a wall come closer)."""
    high = jnp.asarray(cfg.arena)
    low = jnp.asarray([-cfg.arena[0], -cfg.arena[1], 0.2])
    return jnp.clip(point, low, high)


def _unit(v: jax.Array) -> tuple[jax.Array, jax.Array]:
    norm = jnp.linalg.norm(v, axis=-1, keepdims=True)
    return v / jnp.maximum(norm, 1e-6), norm[..., 0]


def detour(cfg: PIDConfig, a: jax.Array, b: jax.Array, poles: jax.Array) -> jax.Array:
    """Waypoint between ``a`` and ``b``: the midpoint, or beside the closest pole it passes."""
    d = b - a
    dd = jnp.maximum(jnp.sum(d[..., :2] ** 2, axis=-1), 1e-9)
    rel = poles[..., :2] - a[..., None, :2]  # (..., n_obstacles, 2)
    t = jnp.clip(jnp.sum(rel * d[..., None, :2], -1) / dd[..., None], 0.0, 1.0)
    closest = a[..., None, :] + t[..., None] * d[..., None, :]  # (..., n_obstacles, 3)
    off = closest[..., :2] - poles[..., :2]
    dist = jnp.linalg.norm(off, axis=-1)
    below = closest[..., 2] < poles[..., 2] + cfg.obstacle_top_margin
    dist = jnp.where(below, dist, jnp.inf)
    i = jnp.argmin(dist, axis=-1)
    pick = lambda x: jnp.take_along_axis(x, i[..., None, None], axis=-2)[..., 0, :]  # noqa: E731
    near, pole = pick(closest), pick(poles)
    perp = jnp.stack([-d[..., 1], d[..., 0]], -1) / jnp.sqrt(dd)[..., None]
    side = jnp.sign(jnp.sum((near[..., :2] - pole[..., :2]) * perp, -1) + 1e-6)[..., None]
    around = jnp.concatenate([pole[..., :2] + cfg.clearance * side * perp, near[..., 2:]], -1)
    blocked = jnp.take_along_axis(dist, i[..., None], -1) < cfg.clearance
    return jnp.where(blocked, around, a + 0.5 * d)


def reference_velocity(
    cfg: PIDConfig, obs: dict, origin: jax.Array, segment: jax.Array, speed: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Velocity to fly now and the index of the followed segment (the last is the gate axis).

    The path to the current gate is ``A -> W0 -> W1 -> W2 -> B -> C``: ``A`` the previous gate's
    exit point (``origin`` for the first gate), ``W*`` detour waypoints (midpoints where no pole
    is in the way), ``B`` the entry point and ``C`` the exit point on the gate axis. ``segment``
    is the lowest segment index allowed (progress kept by the caller), ``speed`` the cruise speed.
    """
    pos, k = obs["pos"], obs["n_gates_passed"]
    n_seq = obs["gate_sequence"].shape[-1]
    poles = obs["obstacles_pos"]
    center, n = gate_entry(obs, k)
    prev_center, prev_n = gate_entry(obs, k - 1)
    a = jnp.where((k > 0)[..., None], inside(cfg, prev_center + cfg.exit * prev_n), origin)
    b, c = inside(cfg, center - cfg.entry * n), inside(cfg, center + cfg.exit * n)
    # Detours: around the closest pole on A -> B, then on each of the two resulting legs.
    w1 = detour(cfg, a, b, poles)
    w0, w2 = detour(cfg, a, w1, poles), detour(cfg, w1, b, poles)
    next_center, next_n = gate_entry(obs, k + 1)
    b2 = jnp.where((k + 1 < n_seq)[..., None], inside(cfg, next_center - cfg.entry * next_n), c + n)
    points = (a, w0, w1, w2, b, c, detour(cfg, c, b2, poles))
    segments = []
    for p0, p1, p2 in zip(points[:-2], points[1:-1], points[2:]):
        t, length = _unit(p1 - p0)
        t_next, _ = _unit(p2 - p1)
        s = jnp.sum((pos - p0) * t, -1)
        segments.append((p0, t, length, s, t_next))
    gate_axis = len(segments) - 1
    # Follow the first segment not yet (nearly) completed, never going back to an earlier one
    # (``segment``: the one followed at the last step for this gate).
    choice = jnp.full(k.shape, gate_axis)
    for j in reversed(range(gate_axis)):
        choice = jnp.where(segments[j][3] < segments[j][2] - cfg.lead, j, choice)
    choice = jnp.maximum(choice, segment)
    # Already lined up in front of the gate (between entry point and plane, near the axis):
    # go through, whatever the earlier legs say.
    b0, t_axis, len_axis, s_axis, _ = segments[gate_axis]
    off = pos - (b0 + s_axis[..., None] * t_axis)
    lined_up = (s_axis >= 0) & (s_axis <= len_axis) & (jnp.linalg.norm(off, axis=-1) < cfg.tube)
    choice = jnp.where(lined_up, gate_axis, choice)

    def pick(j: int) -> jax.Array:
        out = segments[gate_axis][j]
        mask = choice if out.ndim == choice.ndim else choice[..., None]
        for i in reversed(range(gate_axis)):
            out = jnp.where(mask == i, segments[i][j], out)
        return out

    p0, t, length, s, t_next = (pick(j) for j in range(5))
    remaining = length - s
    cos = jnp.clip(jnp.sum(t * t_next, -1), 0.0, 1.0)
    corner = jnp.minimum(cfg.corner_speed + (speed - cfg.corner_speed) * cos, speed)
    speed_now = jnp.sum(obs["vel"] * t, -1)
    room = jnp.maximum(remaining - cfg.lag * jnp.maximum(speed_now, 0.0), 0.0)
    along = jnp.minimum(speed, jnp.sqrt(corner**2 + 2 * cfg.brake_accel * room))
    steep = jnp.abs(t[..., 2]) > 0.7
    along = jnp.where(steep, jnp.minimum(along, cfg.vertical_speed), along)
    on_axis = choice == gate_axis
    closest = p0 + jnp.clip(s, 0.0, length)[..., None] * t
    # On the gate axis, creep until aligned (the opening leaves ~0.12 m for the drone), and pull
    # towards a point the further back from the gate plane the larger the offset, so a drone
    # beside the gate backs off instead of sliding sideways into the frame.
    off_axis = jnp.linalg.norm(closest - pos, axis=-1)
    plane = jnp.sum((center - b) * n, -1)
    back = jnp.clip(jnp.minimum(s, plane - cfg.funnel_slope * off_axis), 0.0, length)
    closest = jnp.where(on_axis[..., None], p0 + back[..., None] * t, closest)
    align = jnp.clip(1.0 - off_axis / cfg.align_width, 0.0, 1.0)
    along = jnp.where(on_axis, along * align, along)
    cross = cfg.cross_gain * (closest - pos)
    cross_dir, cross_norm = _unit(cross)
    cross = cross_dir * jnp.minimum(cross_norm, speed)[..., None]
    v_ref = along[..., None] * t + cross
    # With straight_exit, before a segment's start (e.g. just through a gate, short of its exit
    # point), fly to the start first instead of already turning along the next leg (the MPC,
    # which anticipates the turn, needs it; the PID is safer without).
    to_start, _ = _unit(p0 - pos)
    v_ref = jnp.where((cfg.straight_exit & (s < 0))[..., None], along[..., None] * to_start, v_ref)
    v_ref = v_ref + obstacle_velocity(cfg, obs)
    finished = k >= n_seq
    return jnp.where(finished[..., None], 0.0, v_ref), choice


def obstacle_velocity(cfg: PIDConfig, obs: dict) -> jax.Array:
    """Horizontal push away from obstacle poles within ``obstacle_radius`` (a safety net)."""
    pos = obs["pos"][..., None, :]  # (..., 1, 3)
    poles = obs["obstacles_pos"]  # (..., n_obstacles, 3)
    rel = (pos - poles)[..., :2]
    dist = jnp.linalg.norm(rel, axis=-1, keepdims=True)
    away = rel / jnp.maximum(dist, 1e-6)
    weight = jnp.clip(1.0 - dist / cfg.obstacle_radius, 0.0, 1.0)
    weight = weight * (pos[..., 2:3] < poles[..., 2:3] + cfg.obstacle_top_margin)
    push = jnp.sum(cfg.obstacle_gain * weight * away, axis=-2)
    return jnp.concatenate([push, jnp.zeros_like(push[..., :1])], axis=-1)


def init_state(
    obs: dict, speed: float | jax.Array, cfg: PIDConfig | None = None
) -> dict[str, jax.Array]:
    """Controller memory at the start of an episode (``obs`` of the controlled drone(s)).

    ``speed`` is the cruise speed, a float or one per drone (it may differ between worlds);
    ``cfg`` is unused (the MPC's ``init_state`` has the same signature).
    """
    shape = obs["n_gates_passed"].shape
    return {
        "integral": jnp.zeros((*shape, 3), jnp.float32),
        # The path starts above the start position: take off steeply (the training env counts
        # the floor margin as a crash after 0.5 s).
        "origin": jnp.asarray(obs["pos"], jnp.float32).at[..., 2].max(TAKEOFF_HEIGHT),
        "gate": jnp.asarray(obs["n_gates_passed"]).astype(jnp.int32),
        "segment": jnp.zeros(shape, jnp.int32),
        "speed": jnp.broadcast_to(jnp.asarray(speed, jnp.float32), shape),
    }


def control(
    cfg: PIDConfig, mass: float, freq: float, obs: dict, state: dict[str, jax.Array]
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """[roll, pitch, yaw, thrust] commands and the new state, batched over leading dims."""
    k = obs["n_gates_passed"]
    segment = jnp.where(k == state["gate"], state["segment"], 0)
    v_ref, segment = reference_velocity(cfg, obs, state["origin"], segment, state["speed"])
    integral = state["integral"]
    error = v_ref - obs["vel"]
    limit = jnp.asarray(cfg.i_limit)
    integral = jnp.clip(integral + error / freq, -limit, limit)
    accel = jnp.asarray(cfg.kp) * error + jnp.asarray(cfg.ki) * integral
    command = attitude_command(cfg, mass, accel, obs["quat"])
    state = {**state, "integral": integral, "gate": k.astype(jnp.int32), "segment": segment}
    return command, state


def attitude_command(cfg: PIDConfig, mass: float, accel: jax.Array, quat: jax.Array) -> jax.Array:
    """[roll, pitch, 0, thrust] for a desired acceleration (world frame, without gravity).

    The vertical part is clipped to [min_accel_z, max_accel_z] and the tilt to max_tilt_deg.
    """
    accel = accel.at[..., 2].set(jnp.clip(accel[..., 2], cfg.min_accel_z, cfg.max_accel_z))
    # Limit the tilt: horizontal acceleration at most tan(max_tilt) * vertical.
    vertical = accel[..., 2] + GRAVITY
    max_h = jnp.tan(jnp.deg2rad(cfg.max_tilt_deg)) * vertical
    h = jnp.linalg.norm(accel[..., :2], axis=-1)
    scale = jnp.minimum(1.0, max_h / jnp.maximum(h, 1e-6))
    force = mass * jnp.concatenate([accel[..., :2] * scale[..., None], vertical[..., None]], -1)
    z_des = force / jnp.linalg.norm(force, axis=-1, keepdims=True)
    roll = -jnp.arcsin(jnp.clip(z_des[..., 1], -1.0, 1.0))
    pitch = jnp.arctan2(z_des[..., 0], z_des[..., 2])
    # Collective thrust along the current body z (as the official example controller).
    body_z = R.from_quat(quat.reshape(-1, 4)).as_matrix()[..., :, 2]
    thrust = jnp.maximum(jnp.sum(force * body_z.reshape(force.shape), axis=-1), 0.0)
    return jnp.stack([roll, pitch, jnp.zeros_like(roll), thrust], axis=-1)
