"""A linear MPC racer, as a pure JAX function (batched, jittable), on the PID racer's path.

Like ``pid.py`` it runs inside the vectorized training env (as an opponent pool entry
``"mpc:LOW-HIGH"``) and behind the official controller interface
(``lsy_drone_racing/control/mpc_race_controller.py``).

Per step:

1. Reference: a point starts at the drone's position and is moved for ``horizon`` steps along
   the PID's velocity field (``pid.reference_velocity``: gate funnels, detours around poles,
   braking before corners at the cruise speed), switching to the next gate once it crosses
   the gate plane. This gives reference positions and velocities over the horizon.
2. Model: per axis a point mass whose acceleration follows the command with a first-order lag
   ``tau`` (the attitude loop). The axes decouple, so each is a small box-constrained QP over
   the ``horizon`` accelerations: position and velocity tracking, effort, a heavier terminal
   cost. It is solved by ``iterations`` steps of accelerated projected gradient, warm-started
   from the last plan shifted by one step.
3. The first planned acceleration plus an integral of the velocity error (mass and thrust
   errors) goes through the PID's attitude mapping (tilt limit, collective thrust).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.rl_race import pid


@dataclass(frozen=True)
class MPCConfig:
    """Horizon, model and weights; ``speed`` is the path's cruise speed (as for the PID)."""

    speed: float = 1.6  # m/s, default of init_state callers
    horizon: int = 25  # steps at the control frequency (0.5 s at 50 Hz)
    tau: float = 0.08  # s, lag of the acceleration behind the command
    q_pos: float = 20.0
    q_vel: float = 2.0
    r: float = 0.05  # on the commanded acceleration (m/s^2)
    terminal: float = 5.0  # factor on the last step's tracking weights
    iterations: int = 30
    accel_xy: float = 6.0  # m/s^2 box per horizontal axis (the tilt limit then clips the norm)
    path: pid.PIDConfig = field(default_factory=lambda: pid.PIDConfig(straight_exit=True))


@lru_cache(maxsize=8)
def _matrices(cfg: MPCConfig, freq: float) -> tuple[np.ndarray, ...]:
    """Condensed prediction of one axis: outputs [p_1, v_1, ..., p_N, v_N] = Sx x0 + Su u."""
    dt, n = 1.0 / freq, cfg.horizon
    a = np.array([[1, dt, 0.5 * dt**2], [0, 1, dt], [0, 0, 1 - dt / cfg.tau]])
    b = np.array([0.0, 0.0, dt / cfg.tau])
    c = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    sx = np.zeros((2 * n, 3))
    su = np.zeros((2 * n, n))
    power = np.eye(3)
    for k in range(n):
        power = a @ power
        sx[2 * k : 2 * k + 2] = c @ power
        for j in range(k + 1):
            su[2 * k : 2 * k + 2, j] = c @ np.linalg.matrix_power(a, k - j) @ b
    q = np.tile([cfg.q_pos, cfg.q_vel], n)
    q[-2:] *= cfg.terminal
    h = su.T @ (q[:, None] * su) + cfg.r * np.eye(n)
    step = 1.0 / np.linalg.eigvalsh(h).max()
    return sx, su.T * q, h, step


def reference(
    cfg: MPCConfig, freq: float, obs: dict, state: dict[str, jax.Array]
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reference positions and velocities (..., N, 3) and the segment at the start point."""
    dt = 1.0 / freq
    n_seq = obs["gate_sequence"].shape[-1]

    def advance(carry: tuple, _: None) -> tuple:
        pos, vel, k, segment = carry
        virtual = {**obs, "pos": pos, "vel": vel, "n_gates_passed": k}
        v, segment = pid.reference_velocity(
            cfg.path, virtual, state["origin"], segment, state["speed"]
        )
        new = pos + dt * v
        # Next gate once the point crosses the current gate's plane in the passing direction.
        center, n = pid.gate_entry(obs, k)
        crossed = (jnp.sum((pos - center) * n, -1) < 0) & (jnp.sum((new - center) * n, -1) >= 0)
        crossed = crossed & (k < n_seq)
        k = k + crossed
        segment = jnp.where(crossed, 0, segment)
        return (new, v, k, segment), (new, v)

    k = obs["n_gates_passed"]
    segment = jnp.where(k == state["gate"], state["segment"], 0)
    _, first = pid.reference_velocity(cfg.path, obs, state["origin"], segment, state["speed"])
    carry = (obs["pos"], obs["vel"], k, jnp.maximum(segment, first))
    _, (positions, velocities) = jax.lax.scan(advance, carry, None, length=cfg.horizon)
    # scan stacks the horizon first: move it next to the xyz axis.
    return jnp.moveaxis(positions, 0, -2), jnp.moveaxis(velocities, 0, -2), first


def init_state(obs: dict, speed: float | jax.Array, cfg: MPCConfig) -> dict[str, jax.Array]:
    """PID path memory plus the warm-start plan and the modelled acceleration."""
    state = pid.init_state(obs, speed)
    shape = obs["n_gates_passed"].shape
    state["plan"] = jnp.zeros((*shape, 3, cfg.horizon), jnp.float32)
    state["accel"] = jnp.zeros((*shape, 3), jnp.float32)
    return state


def control(
    cfg: MPCConfig, mass: float, freq: float, obs: dict, state: dict[str, jax.Array]
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """[roll, pitch, yaw, thrust] commands and the new state, batched over leading dims."""
    sx, su_q, h, step = (jnp.asarray(m, jnp.float32) for m in _matrices(cfg, freq))
    ref_pos, ref_vel, segment = reference(cfg, freq, obs, state)
    # Per axis: x0 = [p, v, a], Y = [p_1, v_1, ...]; batch over (..., 3).
    x0 = jnp.stack([obs["pos"], obs["vel"], state["accel"]], -1)  # (..., 3, 3)
    y_ref = jnp.stack([ref_pos, ref_vel], -1)  # (..., N, 3, 2)
    y_ref = jnp.moveaxis(y_ref, -2, -3).reshape(*x0.shape[:-1], 2 * cfg.horizon)  # (..., 3, 2N)
    f = jnp.einsum("nk,...k->...n", su_q, jnp.einsum("kx,...x->...k", sx, x0) - y_ref)
    p = cfg.path
    low = jnp.asarray([-cfg.accel_xy, -cfg.accel_xy, p.min_accel_z])[:, None]
    high = jnp.asarray([cfg.accel_xy, cfg.accel_xy, p.max_accel_z])[:, None]
    warm = jnp.concatenate([state["plan"][..., 1:], state["plan"][..., -1:]], -1)

    def fista(carry: tuple, _: None) -> tuple:
        u, y, t = carry
        grad = jnp.einsum("nm,...m->...n", h, y) + f
        u_new = jnp.clip(y - step * grad, low, high)
        t_new = 0.5 * (1 + jnp.sqrt(1 + 4 * t**2))
        y = u_new + ((t - 1) / t_new) * (u_new - u)
        return (u_new, y, t_new), None

    (plan, _, _), _ = jax.lax.scan(fista, (warm, warm, 1.0), None, length=cfg.iterations)
    u0 = plan[..., 0]
    # Offset-free: integrate the velocity error to the reference (mass, thrust errors).
    limit = jnp.asarray(p.i_limit)
    integral = jnp.clip(state["integral"] + (ref_vel[..., 0, :] - obs["vel"]) / freq, -limit, limit)
    accel_cmd = u0 + jnp.asarray(p.ki) * integral
    command = pid.attitude_command(p, mass, accel_cmd, obs["quat"])
    accel = state["accel"] + (1.0 / freq / cfg.tau) * (u0 - state["accel"])
    k = obs["n_gates_passed"]
    new = {
        **state,
        "integral": integral,
        "gate": k.astype(jnp.int32),
        "segment": segment,
        "plan": plan,
        "accel": accel,
    }
    return command, new
