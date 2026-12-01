"""Scripted vertical jump to measure the maximum upward acceleration of the real drone.

Sequence (all in attitude mode, see ``docs/jump_test.md``):

1. ``takeoff``: PID tracking of a smooth path from the start to ``hover_height`` above the start.
2. ``hover``: PID hold for ``hover_s``. The mean commanded thrust here estimates the hover thrust.
3. ``burn``: level attitude (roll = pitch = yaw = 0) at ``burn_thrust_fraction`` of the maximum
   collective thrust for ``burn_s``. Ends early if the drone rises more than ``burn_max_rise``
   or climbs faster than ``burn_max_vz``.
4. ``brake``: level attitude at ``brake_thrust`` until the vertical speed falls below
   ``brake_end_vz`` or the drone reaches ``brake_max_z``.
5. ``recover``: PID hold at the apex height (at most ``hold_max_z``) for ``recover_s``.
   With ``n_jumps > 1`` the drone then moves back to ``hover_height`` (``rehover``) and
   phases 2-5 repeat, so every jump starts from the same height.
6. ``drift``: slow PID move towards the arena centre for ``drift_s``, then the controller reports
   finished. The environment then flies its usual return-to-start and landing. The drift makes
   the environment's braking manoeuvre (1 m along the current velocity) point into the arena
   instead of a random direction.

Parameters come from an optional ``[jump]`` table in the config (``config/jump_test.toml``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Named explicitly: load_controller imports this file by path, and deploy.py shows INFO logs
# of the "lsy_drone_racing" logger tree only.
logger = logging.getLogger("lsy_drone_racing.control.jump_controller")

DEFAULTS = {
    "hover_height": 0.5,  # m above the start position
    "takeoff_s": 3.0,
    "hover_s": 2.5,
    "burn_thrust_fraction": 1.0,  # of the maximum collective thrust (4 * thrust_max)
    "burn_s": 0.3,
    "burn_max_rise": 0.5,  # m above the burn start; ends the burn early
    "burn_max_vz": 2.8,  # m/s; ends the burn early
    "brake_thrust": 0.2,  # N, collective, level attitude
    "brake_end_vz": 0.2,  # m/s
    "brake_max_z": 1.5,  # m absolute; ends the brake (PID takes over)
    "hold_max_z": 1.4,  # m absolute; highest PID hold height after the brake
    "recover_s": 2.5,
    "rehover_s": 3.0,  # PID move back down to hover_height between jumps
    "n_jumps": 1,
    "drift_speed": 0.25,  # m/s towards the arena centre
    "drift_s": 1.5,
}


def _min_jerk(s: float) -> tuple[float, float]:
    """Position and velocity shape of a minimum-jerk segment at normalised time s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4


class JumpController(Controller):
    """Hover, full-thrust vertical burn, brake, hover; finishes so the env can land."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Read parameters, the drone model and the arena; start at the current position."""
        super().__init__(obs, info, config)
        self._freq = float(config.env.freq)
        params = dict(DEFAULTS)
        overrides = config.get("jump", None)
        if overrides is not None:
            unknown = set(overrides) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown [jump] parameters: {sorted(unknown)}")
            params.update({k: overrides[k] for k in overrides})
        self.p = params

        drone = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.mass = float(drone["mass"])
        self.thrust_max = 4.0 * float(drone["thrust_max"])
        self.thrust_min = 4.0 * float(drone["thrust_min"])
        self.g = 9.81
        self.kp = np.array([0.4, 0.4, 1.25])
        self.ki = np.array([0.05, 0.05, 0.05])
        self.kd = np.array([0.2, 0.2, 0.4])
        self.ki_range = np.array([2.0, 2.0, 0.4])
        self.i_error = np.zeros(3)

        limits = config.env.track.safety_limits
        low = np.asarray(limits["pos_limit_low"], float)
        high = np.asarray(limits["pos_limit_high"], float)
        self.arena_centre = 0.5 * (low[:2] + high[:2])
        self.ceiling = float(high[2])

        self.start = np.asarray(obs["pos"], float).copy()
        self.hover_pos = self.start + np.array([0.0, 0.0, self.p["hover_height"]])
        hover_z = self.hover_pos[2]
        if not hover_z + self.p["burn_max_rise"] < self.p["brake_max_z"] < self.ceiling - 0.2:
            raise ValueError("Need hover + burn_max_rise < brake_max_z < ceiling - 0.2 m")
        if self.p["hold_max_z"] > self.p["brake_max_z"]:
            raise ValueError("hold_max_z must not exceed brake_max_z")

        self._tick = 0
        self._phase = "takeoff"
        self._phase_t0 = 0.0
        self._target = self.hover_pos.copy()
        self._jump = 0
        self._finished = False
        self._hover_thrust: list[float] = []
        self._burn_start: dict | None = None
        self._last_thrust = 0.0
        self.results: list[dict] = []

    # Controller interface ---------------------------------------------------------------------

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Return [roll, pitch, yaw, collective thrust] for the current phase."""
        t = self._tick / self._freq
        self._advance(t, obs)
        tau = t - self._phase_t0
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)

        if self._phase in ("burn", "brake"):
            thrust = (
                self.p["burn_thrust_fraction"] * self.thrust_max
                if self._phase == "burn"
                else self.p["brake_thrust"]
            )
            thrust = float(np.clip(thrust, self.thrust_min, self.thrust_max))
            action = np.array([0.0, 0.0, 0.0, thrust], dtype=np.float32)
        else:
            des_pos, des_vel = self._reference(tau)
            action = self._pid(des_pos, des_vel, pos, vel, obs["quat"])
            if self._phase == "hover" and tau > 0.5 * self.p["hover_s"]:
                self._hover_thrust.append(float(action[3]))
        self._last_thrust = float(action[3])
        return action

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Advance the clock; True once the drift phase is over."""
        self._tick += 1
        return self._finished

    def episode_callback(self):
        """Reset the clock and the integral term."""
        self._tick = 0
        self.i_error[:] = 0.0

    def deployment_diagnostics(self) -> dict:
        """Recorded with every control step by ``scripts/deploy.py --record``."""
        return {
            "phase": self._phase,
            "jump": self._jump,
            "commanded_thrust": self._last_thrust,
            "target": self._target.tolist(),
        }

    def enable_deployment_recording(self, obs: dict) -> dict:
        """Recorded once at the start of a recorded deployment."""
        return {
            "controller": "jump_controller",
            "params": self.p,
            "mass": self.mass,
            "thrust_max": self.thrust_max,
            "start": self.start.tolist(),
        }

    # Phases -----------------------------------------------------------------------------------

    def _enter(self, phase: str, t: float, pos: NDArray | None = None) -> None:
        self._phase, self._phase_t0 = phase, t
        z = f"  z = {pos[2]:.2f} m" if pos is not None else ""
        logger.info(f"t = {t:5.2f} s  phase -> {phase}{z}")

    def _advance(self, t: float, obs: dict) -> None:
        """Switch phases on time or state."""
        tau = t - self._phase_t0
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        p = self.p
        if self._phase == "takeoff" and tau >= p["takeoff_s"]:
            self._target = self.hover_pos.copy()
            self._enter("hover", t, pos)
        elif self._phase == "hover" and tau >= p["hover_s"]:
            self._burn_start = {"t": t, "z": pos[2], "vz": vel[2]}
            self._enter("burn", t, pos)
        elif self._phase == "burn":
            rise = pos[2] - self._burn_start["z"]
            if tau >= p["burn_s"] - 1e-9 or rise > p["burn_max_rise"] or vel[2] > p["burn_max_vz"]:
                self._burn_start.update(t_end=t, z_end=pos[2], vz_end=vel[2])
                self._enter("brake", t, pos)
        elif self._phase == "brake":
            if vel[2] < p["brake_end_vz"] or pos[2] > p["brake_max_z"]:
                hold_z = min(pos[2], p["hold_max_z"])
                self._target = np.array([self.hover_pos[0], self.hover_pos[1], hold_z])
                self._report(pos)
                self.i_error[:] = 0.0
                self._enter("recover", t, pos)
        elif self._phase == "recover" and tau >= p["recover_s"]:
            self._jump += 1
            if self._jump < p["n_jumps"]:
                self._rehover_from = self._target.copy()
                self._enter("rehover", t, pos)
            else:
                self._drift_from = self._target.copy()
                self._enter("drift", t, pos)
        elif self._phase == "rehover" and tau >= p["rehover_s"]:
            self._target = self.hover_pos.copy()
            self._enter("hover", t, pos)
        elif self._phase == "drift" and tau >= p["drift_s"]:
            self._finished = True

    def _reference(self, tau: float) -> tuple[NDArray, NDArray]:
        """Desired position and velocity of the PID phases."""
        p = self.p
        if self._phase == "takeoff":
            s, ds = _min_jerk(tau / p["takeoff_s"])
            delta = self.hover_pos - self.start
            return self.start + s * delta, ds * delta / p["takeoff_s"]
        if self._phase == "rehover":
            s, ds = _min_jerk(tau / p["rehover_s"])
            delta = self.hover_pos - self._rehover_from
            return self._rehover_from + s * delta, ds * delta / p["rehover_s"]
        if self._phase == "drift":
            direction = self.arena_centre - self._drift_from[:2]
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm > 1e-3 else np.zeros(2)
            vel = np.array([*direction * p["drift_speed"], 0.0])
            return self._drift_from + vel * tau, vel
        return self._target, np.zeros(3)

    def _pid(
        self, des_pos: NDArray, des_vel: NDArray, pos: NDArray, vel: NDArray, quat: NDArray
    ) -> NDArray[np.floating]:
        """Position PID with gravity compensation (same law as attitude_controller.py)."""
        pos_error = des_pos - pos
        self.i_error = np.clip(self.i_error + pos_error / self._freq, -self.ki_range, self.ki_range)
        target = self.kp * pos_error + self.ki * self.i_error + self.kd * (des_vel - vel)
        target[2] += self.mass * self.g
        z_axis = R.from_quat(quat).as_matrix()[:, 2]
        thrust = float(np.clip(target.dot(z_axis), self.thrust_min, self.thrust_max))
        z_des = target / np.linalg.norm(target)
        x_c = np.array([1.0, 0.0, 0.0])  # yaw 0
        y_des = np.cross(z_des, x_c)
        y_des /= np.linalg.norm(y_des)
        x_des = np.cross(y_des, z_des)
        euler = R.from_matrix(np.vstack([x_des, y_des, z_des]).T).as_euler("xyz")
        return np.array([*euler, thrust], dtype=np.float32)

    def _report(self, pos: NDArray) -> None:
        """Log a rough acceleration estimate from the estimator velocity (see analyze_jump.py)."""
        b = self._burn_start
        dt = b["t_end"] - b["t"]
        hover = float(np.mean(self._hover_thrust)) if self._hover_thrust else math.nan
        result = {
            "jump": self._jump,
            "burn_s": dt,
            "vz_end": b["vz_end"],
            "rough_acc": (b["vz_end"] - b["vz"]) / dt if dt > 0 else math.nan,
            "apex_z": float(pos[2]),
            "hover_thrust_N": hover,
            "hover_thrust_fraction": hover / self.thrust_max,
        }
        self.results.append(result)
        self._hover_thrust = []
        logger.info(
            "Jump %d: burn %.2f s, vz %.2f m/s, rough acc %.1f m/s^2 (includes motor spin-up and "
            "estimator lag; use scripts/analyze_jump.py), apex %.2f m, PID hover thrust %.3f N "
            "(%.0f %% of max)",
            self._jump,
            dt,
            b["vz_end"],
            result["rough_acc"],
            pos[2],
            hover,
            100 * result["hover_thrust_fraction"],
        )
