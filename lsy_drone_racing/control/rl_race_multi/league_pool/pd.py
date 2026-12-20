"""Slow analytic opponents: a PID tracker on one of three collision-checked routes.

A controller is a small JSON file (``weights/pd/*.pd.json``) with its route, gains and the course
time at both ends of the aggressiveness knob. The knob ``a`` sets the cruise speed exactly as it
sets the speed of a knob policy: a = 0 flies the course in ``lap_time[0]`` seconds, a = 1 in
``lap_time[1]``. Routes are planned once on the host:

    racing   the time-optimal guide, moved clear of poles and gate frames
    high     the Hermite guide, pulled up between the gates, around the outside of the left pole
    low      the Hermite guide, pulled down between the gates, inside of the left pole

Along each route the speed is limited by the turn radius; velocity and acceleration are stored as
feedforward. At runtime a cursor moves along the route, waits when the drone lags behind, and goes
back in front of a gate that was missed (for example after a push by the other drone). Commands use
the ordinary attitude/thrust interface, so PD drones obey the same physics and rules as policies.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation as JRotation
from scipy.spatial.transform import Rotation

from ..env_wrapper import path
from ..env_wrapper.actions import ActionConfig

ROUTES = ("racing", "high", "low")
NODES = path.N_SEGMENTS  # Intervals per gate-to-gate leg.
LEVELS = 9  # Knob values with a stored speed profile; linear in between.
POLE_CLEARANCE = 0.30  # Poles move by up to 0.15 m per axis; the runtime push covers the rest.
FRAME_CLEARANCE = 0.30
ACCELERATION = (5.0, 3.0)  # Lateral and longitudinal limits of the speed profile, m/s^2.
LEAD = 0.08  # Seconds.


def load(document: dict) -> dict:
    """Validate one controller specification (no network weights)."""
    if document.get("route") not in ROUTES:
        raise ValueError(f"PD route must be one of {ROUTES}")
    slow, fast = document["lap_time"]
    values = [slow, fast, document["kp"], document["kd"], document["ki"]]
    if not all(math.isfinite(v) and v >= 0 for v in values) or not slow >= fast > 0:
        raise ValueError("PD needs lap_time [slow, fast] and finite nonnegative gains")
    return dict(
        kind="pd",
        stage="controller",
        steps=0,
        network=dict(document),
        env=dict(action=vars(ActionConfig(80, 80, 70, thrust_min=0.0, thrust_max=0.8))),
        freq=50,
    )


def plan_route(track: Any, route: str) -> np.ndarray:
    """Relax a guide into a smooth line with clearance; returns (legs * NODES + 1, 3) points."""
    gates = np.array([g["pos"] for g in track.gates])
    rotation = Rotation.from_euler("xyz", np.array([g["rpy"] for g in track.gates]))
    frames = rotation.as_matrix()
    poles = np.array([o["pos"] for o in track.obstacles])[:, :2]
    order = np.array(track.gate_order)
    ids, sign = np.abs(order) - 1, np.sign(order)
    legs = len(order)
    start = np.array(track.drones[0]["pos"], float)
    low = np.array(track.safety_limits.pos_limit_low) + [0.2, 0.2, 0.3]
    high = np.array(track.safety_limits.pos_limit_high) - [0.2, 0.2, 0.2]

    def batch(x: Any) -> jax.Array:
        return jnp.broadcast_to(jnp.asarray(x, jnp.float32), (legs, *np.shape(x)))

    args = (
        batch(gates),
        batch(rotation.as_quat()),
        jnp.asarray(ids),
        jnp.asarray(sign),
        jnp.arange(legs),
        jnp.asarray(start),
    )
    if route == "racing":
        points, _ = path.build_dynamic_polyline(track)(*args)
    else:
        points, _ = path.polyline(*path.leg_control_points(*args))
    p = np.concatenate([np.asarray(points)[:, :-1].reshape(-1, 3), np.asarray(points)[-1, -1:]])
    gate_nodes = np.arange(1, legs + 1) * NODES
    # Straight crossing: the nodes next to a gate sit on its normal.
    fixed = {0: start}
    for node, gate, direction in zip(gate_nodes, ids, sign):
        for offset in (-2, -1, 0, 1, 2):
            if node + offset < len(p):
                fixed[node + offset] = gates[gate] + frames[gate][:, 0] * direction * 0.07 * offset
    index, value = np.array(list(fixed)), np.array(list(fixed.values()))
    # Side of each pole: the racing guide keeps its own; the other routes split at the left pole.
    left = int(np.argmin(poles[:, 0]))
    side = {"high": -1.0, "low": 1.0}.get(route)
    if side is not None:
        near = np.linalg.norm(p[:, :2] - poles[left], axis=-1) < 0.5
        p[near, 0] = poles[left, 0] + side * 0.35
    height = {"high": 1.6, "low": 0.5}.get(route)
    # Minimum bending with a little tension, pushed out of poles, frames and boundaries.
    for _ in range(8000):
        curve = np.zeros_like(p)
        curve[1:-1] = p[:-2] + p[2:] - 2 * p[1:-1]
        bend = np.zeros_like(p)
        bend[1:-1] = curve[:-2] + curve[2:] - 2 * curve[1:-1]
        p += 0.06 * (0.1 * curve - bend)
        if height is not None:
            p[:, 2] += 0.0002 * (height - p[:, 2])
        for pole in poles:
            away = p[:, :2] - pole
            distance = np.linalg.norm(away, axis=-1, keepdims=True)
            push = np.maximum(POLE_CLEARANCE - distance, 0.0)
            p[:, :2] += 0.1 * push * away / np.maximum(distance, 1e-6)
        for center, frame in zip(gates, frames):
            local = (p - center) @ frame
            lateral = np.abs(local[:, 1:]).max(-1)
            # Keep 0.3 m away from the plane of the 0.72 m frame, except through the opening.
            solid = (lateral > 0.10) & (lateral < 0.50)
            push = np.maximum(FRAME_CLEARANCE - np.abs(local[:, 0]), 0.0) * solid
            p += (0.1 * push * np.where(local[:, 0] >= 0, 1.0, -1.0))[:, None] * frame[:, 0]
        p = np.clip(p, low, high)
        p[index] = value
    return p


def speed_profile(p: np.ndarray, cruise: float, lateral: float, longitudinal: float) -> np.ndarray:
    """Cruise speed limited by curvature, acceleration and braking; zero at the start."""
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    a, b = p[1:-1] - p[:-2], p[2:] - p[1:-1]
    bend = np.linalg.norm(np.cross(a, b), axis=-1)
    chord = np.linalg.norm(p[2:] - p[:-2], axis=-1)
    curvature = 2 * bend / np.maximum(step[:-1] * step[1:] * chord, 1e-9)
    curvature = np.convolve(np.pad(curvature, 3, mode="edge"), np.ones(5) / 5, "same")[2:-2]
    v = np.minimum(cruise, np.sqrt(lateral / np.maximum(curvature, 1e-6)))
    v[0] = 0.1
    for i in range(len(step)):
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * longitudinal * step[i]))
    for i in reversed(range(len(step))):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * longitudinal * step[i]))
    return v


def prepare(config: dict, track: Any) -> dict:
    """Plan the route once and store the speed at LEVELS knob values between both lap times."""
    p = plan_route(track, config["route"])
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)

    def duration(cruise: float) -> float:
        v = speed_profile(p, cruise, *ACCELERATION)
        return float(np.sum(2 * step / (v[:-1] + v[1:])))

    tables = []
    slow, fast = config["lap_time"]
    for level in np.linspace(0, 1, LEVELS):
        # Linear in mean speed, so the knob feels even over its whole range.
        target = 1 / ((1 - level) / slow + level / fast)
        a, b = 0.1, 8.0
        for _ in range(40):
            middle = 0.5 * (a + b)
            a, b = (middle, b) if duration(middle) > target else (a, middle)
        tables.append(speed_profile(p, b, *ACCELERATION))
    tangent = np.gradient(p, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
    arc = np.r_[0, np.cumsum(step)]
    bend = np.gradient(tangent, arc, axis=0)
    speed = np.stack(tables)
    thrust = np.gradient(speed, arc, axis=1) * speed  # dv/dt = v dv/ds
    order = np.array(track.gate_order)
    return dict(
        points=jnp.asarray(p, jnp.float32),
        arc=jnp.asarray(arc, jnp.float32),
        tangent=jnp.asarray(tangent, jnp.float32),
        bend=jnp.asarray(bend, jnp.float32),
        speed=jnp.asarray(speed, jnp.float32),
        accel=jnp.asarray(np.clip(thrust, -3, 3), jnp.float32),
        gates=jnp.asarray([g["pos"] for g in track.gates], jnp.float32),
        ids=jnp.asarray(np.abs(order) - 1, jnp.int32),
    )


def command(config: dict, data: Any, plan: dict, carry: Any, a: Any, drone: int = 1) -> tuple:
    """One 50 Hz step of the tracker: new memory and (n, 4) attitude/thrust commands."""
    states = data.sim_data.states
    pos, vel = states.pos[:, drone], states.vel[:, drone]
    count = plan["points"].shape[0]
    arc, rows = plan["arc"], jnp.arange(pos.shape[0])
    passed = jnp.minimum(data.n_gates_passed[:, drone], plan["ids"].shape[0] - 1)
    cursor, integral = carry[1][:, 0], carry[1][:, 1:4]

    def at(s: Any) -> tuple:
        """Interpolate the stored route at arc length s, moved with gates and poles."""
        i = jnp.clip(jnp.searchsorted(arc, s, side="right") - 1, 0, count - 2)
        f = (s - arc[i]) / jnp.maximum(arc[i + 1] - arc[i], 1e-6)

        def mix(x: Any) -> Any:
            return x[i] + f[:, None] * (x[i + 1] - x[i])

        leg = i // NODES
        w = (i % NODES + f)[:, None] / NODES
        w = w * w * (3 - 2 * w)
        shift = data.gates_pos - plan["gates"]
        before = jnp.where((leg > 0)[:, None], shift[rows, plan["ids"][jnp.maximum(leg - 1, 0)]], 0)
        point = mix(plan["points"]) + (1 - w) * before + w * shift[rows, plan["ids"][leg]]
        away = point[:, None, :2] - data.obstacles_pos[..., :2]
        distance = jnp.linalg.norm(away, axis=-1, keepdims=True)
        push = jnp.maximum(0.26 - distance, 0.0) * away / jnp.maximum(distance, 1e-6)
        return point.at[:, :2].add(push.sum(1)), i, f, mix

    # The cursor may lead into the next leg, but not far beyond a gate that is not passed yet.
    gate_arc = arc[(passed + 1) * NODES]
    finished = data.n_gates_passed[:, drone] >= plan["ids"].shape[0]
    missed = (cursor > gate_arc + 0.30) & ~finished
    cursor = jnp.where(missed, jnp.maximum(gate_arc - 0.6, 0.0), cursor)
    target, i, f, mix = at(cursor)
    error = jnp.linalg.norm(target - pos, axis=-1)
    patience = jnp.clip((0.35 - error) / 0.2, 0.0, 1.0)
    level = jnp.clip(a, 0, 1) * (LEVELS - 1)
    j = jnp.minimum(level.astype(jnp.int32), LEVELS - 2)

    def table(x: Any) -> Any:
        at_level = x[j] + (level - j)[:, None] * (x[j + 1] - x[j])
        return at_level[rows, i] + f * (at_level[rows, i + 1] - at_level[rows, i])

    speed = table(plan["speed"]) * patience
    tangent = mix(plan["tangent"])
    # Attitude lags the command, so the feedforward acceleration is read slightly ahead.
    _, i, f, mix = at(jnp.minimum(cursor + LEAD * speed, arc[-1]))
    ahead = table(plan["speed"]) * patience
    forward = (
        table(plan["accel"])[:, None] * mix(plan["tangent"])
        + ahead[:, None] ** 2 * mix(plan["bend"])
    ) * patience[:, None]
    cursor = jnp.minimum(cursor + jnp.maximum(speed, 0.05 * patience) / 50, arc[-1])
    offset = target - pos
    integral = jnp.clip(integral + jnp.clip(offset, -0.2, 0.2) / 50, -0.5, 0.5)
    offset = offset * jnp.minimum(1.0, 0.5 / jnp.maximum(error, 1e-6))[:, None]
    acceleration = (
        forward
        + config["kp"] * offset
        + config["kd"] * (speed[:, None] * tangent - vel)
        + config["ki"] * integral
    )
    sideways = jnp.linalg.norm(acceleration[:, :2], axis=-1, keepdims=True)
    acceleration = acceleration.at[:, :2].multiply(jnp.minimum(1, 8 / jnp.maximum(sideways, 1e-6)))
    specific = acceleration.at[:, 2].set(jnp.clip(acceleration[:, 2], -5, 7) + 9.81)
    up = specific / jnp.linalg.norm(specific, axis=-1, keepdims=True)
    roll = jnp.arcsin(jnp.clip(-up[:, 1], -1, 1))
    pitch = jnp.arctan2(up[:, 0], up[:, 2])
    body_up = JRotation.from_quat(states.quat[:, drone]).apply(jnp.array([0.0, 0.0, 1.0]))
    mass = jnp.broadcast_to(data.sim_data.params.mass, (*states.pos.shape[:2], 1))[:, drone, 0]
    thrust = jnp.clip(mass * jnp.sum(specific * body_up, -1), 0.0, 0.8)
    memory = jnp.zeros_like(carry[1]).at[:, 0].set(cursor).at[:, 1:4].set(integral)
    return (jnp.zeros_like(carry[0]), memory), jnp.stack(
        (roll, pitch, jnp.zeros_like(roll), thrust), -1
    )
