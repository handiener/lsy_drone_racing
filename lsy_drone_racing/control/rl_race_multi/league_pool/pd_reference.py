"""Collision-aware nominal routes for slow opponents, independent of policy guides.

Use a clearance grid and line-of-sight shortcuts between directed gate approaches.
Hermite smoothing is retained only when all sampled points keep clearance; the
second route retains the checked polyline. Physical rollout validation is still
required: a point route cannot certify tracking error or arbitrary randomization.
"""

import heapq
from functools import lru_cache
from typing import Any

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation


def build(track: Any, smooth: bool) -> Any:
    """Plan host-side once, then deform gate endpoints in a batched JAX guide."""
    gates = np.array([g["pos"] for g in track.gates])
    rotations = Rotation.from_euler("xyz", np.array([g["rpy"] for g in track.gates])).as_matrix()
    obstacles = np.array([o["pos"] for o in track.obstacles])
    order = np.array(track.gate_order)
    ids = np.abs(order) - 1
    normals = rotations[:, :, 0]
    low = np.array(track.safety_limits.pos_limit_low) + [0.14, 0.14, 0.22]
    high = np.array(track.safety_limits.pos_limit_high) - [0.14, 0.14, 0.12]
    start = np.array(track.drones[0]["pos"])
    start[2] = 0.35
    step = 0.1
    shape = np.floor((high - low) / step).astype(int) + 1

    def clear(points: Any) -> np.ndarray:
        p = np.asarray(points).reshape(-1, 3)
        good = np.ones(len(p), bool)
        for center, rot in zip(gates, rotations):
            v = (p - center) @ rot
            for offset, half in [
                ([0, 0, 0.28], [0.01, 0.36, 0.08]),
                ([0, 0, -0.28], [0.01, 0.36, 0.08]),
                ([0, 0.28, 0], [0.01, 0.08, 0.36]),
                ([0, -0.28, 0], [0.01, 0.08, 0.36]),
            ]:
                good &= ~np.all(np.abs(v - offset) < np.array(half) + 0.06, axis=-1)
        for o in obstacles:
            good &= ~((np.linalg.norm(p[:, :2] - o[:2], axis=-1) < 0.30) & (p[:, 2] < o[2] + 0.12))
        return good

    grid = np.stack(
        np.meshgrid(*[low[k] + np.arange(shape[k]) * step for k in range(3)], indexing="ij"), -1
    )
    free = clear(grid).reshape(tuple(shape))
    offsets = [(x, y, z) for x in [-1, 0, 1] for y in [-1, 0, 1] for z in [-1, 0, 1] if x or y or z]

    def visible(a: Any, b: Any) -> bool:
        return clear(
            a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.025) + 1))[:, None]
        ).all()

    @lru_cache(maxsize=64)
    def route(aa: tuple, bb: tuple) -> np.ndarray:
        a, b = np.array(aa), np.array(bb)
        if visible(a, b):
            return np.array([a, b])
        src = tuple(np.clip(np.round((a - low) / step).astype(int), 0, shape - 1))
        dst = tuple(np.clip(np.round((b - low) / step).astype(int), 0, shape - 1))
        queue = [(0.0, src)]
        cost = {src: 0.0}
        parent = {}
        while queue:
            _, u = heapq.heappop(queue)
            if u == dst:
                break
            for delta in offsets:
                v = tuple(u[k] + delta[k] for k in range(3))
                if any(v[k] < 0 or v[k] >= shape[k] for k in range(3)) or not free[v]:
                    continue
                new = cost[u] + float(np.linalg.norm(delta))
                if new < cost.get(v, float("inf")):
                    # Reject diagonal corner cutting against the inflated geometry.
                    if not visible(low + np.array(u) * step, low + np.array(v) * step):
                        continue
                    cost[v] = new
                    parent[v] = u
                    heapq.heappush(queue, (new + np.linalg.norm(np.array(v) - dst), v))
        else:
            raise ValueError("No collision-clear PD reference route")
        chain = [dst]
        while chain[-1] != src:
            chain.append(parent[chain[-1]])
        points = np.vstack([a, *[low + np.array(v) * step for v in reversed(chain)], b])
        short = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not visible(points[i], points[j]):
                j -= 1
            short.append(points[j])
            i = j
        return np.array(short)

    # race_core removes the upper stand for stacked gates. Their openings
    # remain centred; adding a lateral offset would reduce tracking clearance.
    crossings = [gates[gate].copy() for gate in ids]
    routes = []
    for k, (gate, sign, cross) in enumerate(zip(ids, np.sign(order), crossings)):
        n = normals[gate] * sign
        if k:
            p0 = crossings[k - 1]
            prev_n = normals[ids[k - 1]] * np.sign(order[k - 1])
            exit0 = p0 + prev_n * 0.30
        else:
            p0 = start
            exit0 = start
        entry = cross - n * 0.30
        middle = route(tuple(exit0), tuple(entry))
        knots = np.vstack([p0, middle, cross, cross + n * 0.30])
        knots = knots[np.r_[True, np.linalg.norm(np.diff(knots, axis=0), axis=-1) > 1e-6]]
        dense = np.vstack(
            [
                a
                + (b - a)
                * np.linspace(0, 1, max(3, int(np.linalg.norm(b - a) / 0.02) + 1))[:, None]
                for a, b in zip(knots[:-1], knots[1:])
            ]
        )
        if smooth:
            from scipy.interpolate import CubicHermiteSpline

            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=-1))]
            tangent = np.gradient(knots, arc, axis=0)
            candidate = CubicHermiteSpline(arc, knots, tangent)(np.linspace(0, arc[-1], len(dense)))
            if clear(candidate).all():
                dense = candidate
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=-1))]
        sample = np.linspace(0, arc[-1], 129)
        routes.append(np.stack([np.interp(sample, arc, dense[:, j]) for j in range(3)], -1))
    nodes = jnp.array(np.stack(routes), jnp.float32)
    nominal = jnp.array(gates, jnp.float32)
    nominal_start = jnp.array(start, jnp.float32)
    weights = jnp.linspace(0, 1, nodes.shape[1])[None, :, None]

    def guide(
        gates_pos: Any, gates_quat: Any, sequence: Any, direction: Any, leg: Any, start_pos: Any
    ) -> Any:
        rows = jnp.arange(leg.shape[0])
        last = sequence[leg]
        prev = sequence[jnp.maximum(leg - 1, 0)]
        first = (leg == 0)[:, None]
        shift0 = jnp.where(first, start_pos - nominal_start, gates_pos[rows, prev] - nominal[prev])
        shift1 = gates_pos[rows, last] - nominal[last]
        points = nodes[leg] + (1 - weights) * shift0[:, None] + weights * shift1[:, None]
        # A local orientation correction aligns the final crossing and exit with
        # the sampled gate, while leaving most of the obstacle detour unchanged.
        from jax.scipy.spatial.transform import Rotation as JRotation

        actual = JRotation.from_quat(gates_quat[rows, last]).as_matrix()
        delta = jnp.einsum("bij,bkj->bik", actual, jnp.array(rotations)[last])
        relative = nodes[leg] - nominal[last, None]
        rotated = jnp.einsum("bij,bpj->bpi", delta, relative)
        fade = jnp.clip((weights - 0.65) / 0.35, 0, 1)
        points = points + fade * (rotated - relative)
        lengths = jnp.linalg.norm(jnp.diff(points, axis=1), axis=-1)
        return points, jnp.concatenate(
            [jnp.zeros_like(lengths[:, :1]), jnp.cumsum(lengths, axis=1)], 1
        )

    return guide
