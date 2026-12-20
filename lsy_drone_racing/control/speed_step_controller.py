"""Scripted accelerate-then-brake runs along x to reproduce the over-rotation at speed.

On 20 Dec the race policies over-rotated by 25-50 deg past the commanded pitch when they swung
from a large forward tilt into braking at 4.7-4.9 m/s (gate 5 -> 6). This controller repeats
that manoeuvre at increasing speeds, alternating direction along x:

1. ``takeoff``: PID straight up to ``z``, then ``goto`` the first run's start point
   (``-run_start_x`` or ``+run_start_x``, y = ``y``, z = ``z``), the end nearer to the start.
2. Per target speed in ``speeds``:
   ``settle``: PID hold at the run's start point for ``settle_s``.
   ``accel``: pitch ``accel_tilt_deg`` towards the far end until the speed along x reaches
   the target (or the drone passes ``accel_limit_x``).
   ``brake``: pitch ``brake_tilt_deg`` the other way (an instant swing) until the speed along x
   falls below ``brake_end_v`` (or after ``brake_max_s`` / outside [``x_min``, ``x_max``]).
   ``recover``: PID hold where the brake ended (clipped to the arena) for ``recover_s``.
   ``goto``: PID along a minimum-jerk path to the next run's start point (the near end).
3. Finishes, so the environment flies its usual return and landing.

Thrust during accel/brake holds height: (hover thrust + the PID's z feedback) / cos(tilt), at
most ``thrust_cap`` (at accel_tilt 55 deg this saturates, as in the race); the pitch is open
loop. Parameters come from an optional ``[speed]`` table in the config (``config/speed_test.toml``).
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

logger = logging.getLogger("lsy_drone_racing.control.speed_step_controller")

DEFAULTS = {
    "speeds": [1.5, 2.5, 3.5, 3.0, 4.0],  # m/s at the swing; runs alternate -x, +x, -x, ...
    "run_start_x": 1.7,  # m; runs start at -run_start_x or +run_start_x
    "y": -0.45,  # >= 0.3 m from the gate frames of real_track.toml
    "z": 1.2,
    "takeoff_s": 4.0,
    "settle_s": 1.5,
    "accel_tilt_deg": 45.0,
    "brake_tilt_deg": 30.0,
    "thrust_cap": 0.72,  # N, collective (race policies' cap)
    "accel_limit_x": 0.5,  # m past the arena centre; accel ends here at the latest
    "x_min": -2.2,  # m; the brake hands over to the PID outside [x_min, x_max]
    "x_max": 1.9,  # stacked gates at x = 2 in real_track.toml
    "brake_end_v": 0.3,  # m/s
    "brake_max_s": 1.5,
    "recover_s": 2.0,
    "goto_s": 3.5,
}


def _min_jerk(s: float) -> tuple[float, float]:
    """Position and velocity shape of a minimum-jerk segment at normalised time s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4


class SpeedStepController(Controller):
    """Accelerate along x, swing into braking, recover; alternate direction per run."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Read parameters and the drone model; start at the current position."""
        super().__init__(obs, info, config)
        self._freq = float(config.env.freq)
        params = dict(DEFAULTS)
        overrides = config.get("speed", None)
        if overrides is not None:
            unknown = set(overrides) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown [speed] parameters: {sorted(unknown)}")
            params.update({k: overrides[k] for k in overrides})
        self.p = params

        drone = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.mass = float(drone["mass"])
        self.thrust_max = min(4.0 * float(drone["thrust_max"]), float(params["thrust_cap"]))
        self.thrust_min = 4.0 * float(drone["thrust_min"])
        self.g = 9.81
        self.kp = np.array([0.4, 0.4, 1.25])
        self.ki = np.array([0.05, 0.05, 0.05])
        self.kd = np.array([0.2, 0.2, 0.4])
        self.ki_range = np.array([2.0, 2.0, 0.4])
        self.i_error = np.zeros(3)

        limits = config.env.track.safety_limits
        self.low = np.asarray(limits["pos_limit_low"], float)
        self.high = np.asarray(limits["pos_limit_high"], float)
        inside = self.low[0] < params["x_min"] < -params["run_start_x"]
        inside &= params["run_start_x"] < params["x_max"] < self.high[0]
        if not inside:
            raise ValueError("Need x_min < -run_start_x < run_start_x < x_max inside the limits")

        self.start = np.asarray(obs["pos"], float).copy()
        self.speeds = list(params["speeds"])
        self._i = 0
        # first run starts at the end nearer to the take-off position
        self._dir = 1.0 if self.start[0] <= 0 else -1.0
        self._tick = 0
        self._phase = "takeoff"
        self._phase_t0 = 0.0
        self._from = self.start.copy()
        # climb straight up first, then fly to the first run's start point (goto)
        self._target = np.array([self.start[0], self.start[1], self.p["z"]])
        self._hover_thrust: list[float] = []
        self._hover_T = self.mass * self.g
        self._cmd_pitch = 0.0
        self._finished = False
        self._last = np.zeros(4)
        self._run_log: dict = {}

    def _run_start(self) -> NDArray:
        return np.array([-self._dir * self.p["run_start_x"], self.p["y"], self.p["z"]])

    # Controller interface ---------------------------------------------------------------------

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Return [roll, pitch, yaw, collective thrust] for the current phase."""
        t = self._tick / self._freq
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        self._advance(t, pos, vel)
        tau = t - self._phase_t0
        if self._phase in ("accel", "brake"):
            accel = self._phase == "accel"
            tilt_deg = self.p["accel_tilt_deg"] if accel else -self.p["brake_tilt_deg"]
            self._cmd_pitch = self._dir * tilt_deg  # +pitch accelerates towards +x
            tilt = math.radians(self._cmd_pitch)
            # height feedback (the PID's z gains) on the thrust; the pitch stays open loop
            vertical = self._hover_T + self.kp[2] * (self.p["z"] - pos[2]) - self.kd[2] * vel[2]
            thrust = vertical / max(math.cos(tilt), 0.3)
            thrust = float(np.clip(thrust, self.thrust_min, self.thrust_max))
            action = np.array([0.0, tilt, 0.0, thrust], dtype=np.float32)
        else:
            des_pos, des_vel = self._reference(tau)
            action = self._pid(des_pos, des_vel, pos, vel, obs["quat"])
            if self._phase == "settle" and tau > 0.5 * self.p["settle_s"]:
                self._hover_thrust.append(float(action[3]))
        self._last = action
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
        """Advance the clock; True once all runs are done."""
        self._tick += 1
        return self._finished

    def episode_callback(self):
        """Reset the clock and the integral term."""
        self._tick = 0
        self.i_error[:] = 0.0

    def deployment_diagnostics(self) -> dict:
        """Recorded with every control step by ``scripts/deploy.py --log``."""
        return {
            "phase": self._phase,
            "run_index": int(self._i),
            "target_speed": float(self.speeds[min(self._i, len(self.speeds) - 1)]),
            "direction": float(self._dir),
            "cmd_pitch_deg": float(self._cmd_pitch) if self._phase in ("accel", "brake") else None,
            "commanded_thrust": float(self._last[3]),
        }

    def enable_deployment_recording(self, obs: dict) -> dict:
        """Recorded once at the start of a recorded deployment."""
        return {
            "controller": "speed_step_controller",
            "params": self.p,
            "mass": self.mass,
            "thrust_max": self.thrust_max,
            "start": self.start.tolist(),
        }

    # Phases -----------------------------------------------------------------------------------

    def _enter(self, phase: str, t: float, pos: NDArray, note: str = "") -> None:
        self._phase, self._phase_t0 = phase, t
        logger.info(
            f"t = {t:5.2f} s  run {self._i}  phase -> {phase}  x = {pos[0]:.2f} z = {pos[2]:.2f} m"
            f" {note}"
        )

    def _advance(self, t: float, pos: NDArray, vel: NDArray) -> None:
        tau = t - self._phase_t0
        p = self.p
        v = self._dir * vel[0]  # speed towards the far end
        x = self._dir * pos[0]  # position towards the far end
        if self._phase == "takeoff" and tau >= p["takeoff_s"]:
            self._from, self._target = self._target.copy(), self._run_start()
            self._enter("goto", t, pos)
        elif self._phase == "settle" and tau >= p["settle_s"]:
            if self._hover_thrust:
                self._hover_T = float(np.mean(self._hover_thrust))
                self._hover_thrust = []
            self._enter("accel", t, pos, f"(target {self.speeds[self._i]:.1f} m/s)")
        elif self._phase == "accel":
            if v >= self.speeds[self._i] or x >= p["accel_limit_x"]:
                self._enter("brake", t, pos, f"(v = {v:.2f} m/s)")
        elif self._phase == "brake":
            out = not p["x_min"] <= pos[0] <= p["x_max"]
            if v < p["brake_end_v"] or tau >= p["brake_max_s"] or out:
                hold = np.clip(pos, self.low + 0.3, self.high - 0.3)
                hold[2] = max(hold[2], 0.8)
                self._target = hold
                self.i_error[:] = 0.0
                self._enter("recover", t, pos, f"(v = {v:.2f} m/s)")
        elif self._phase == "recover" and tau >= p["recover_s"]:
            self._i += 1
            if self._i >= len(self.speeds):
                self._i = len(self.speeds) - 1
                self._finished = True
                return
            self._dir = -self._dir
            self._from = self._target.copy()
            self._target = self._run_start()
            self._enter("goto", t, pos)
        elif self._phase == "goto" and tau >= p["goto_s"]:
            self._enter("settle", t, pos)

    def _reference(self, tau: float) -> tuple[NDArray, NDArray]:
        if self._phase in ("takeoff", "goto"):
            dur = self.p["takeoff_s"] if self._phase == "takeoff" else self.p["goto_s"]
            s, ds = _min_jerk(tau / dur)
            delta = self._target - self._from
            return self._from + s * delta, ds * delta / dur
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
