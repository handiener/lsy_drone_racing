"""Scripted attitude steps at hover to reproduce the real drone's over-rotation.

On 20 Dec the race policies over-rotated by 25-50 deg past the commanded pitch when they swung the
attitude quickly from a large forward tilt into braking (gate 5 -> 6, real pitch rates > 200 deg/s).
The simulation stops at the command. This controller isolates the swing from speed:

1. ``takeoff``: PID along a minimum-jerk path from the start to ``hover_pos`` (default arena
   centre at 1.2 m).
2. ``hover``: PID hold for ``hover_s``; the mean PID thrust estimates the hover thrust.
3. For every amplitude A in ``amplitudes_deg`` (``repeats`` times each):
   ``tilt``: command ``axis`` = +A (or -A, chosen to move back towards ``hover_pos``) for
   ``hold_s``; ``swing``: command the opposite sign for ``hold_s`` (a 2A step, slewed at
   ``ramp_deg_s`` if > 0); ``recover``: PID back to ``hover_pos`` for ``recover_s``.
   Thrust during tilt/swing: ``thrust_mode = "level"`` holds height (hover thrust / cos(tilt),
   at most ``thrust_cap``); ``"cap"`` commands ``thrust_cap`` to saturate the motors.
4. Finishes, so the environment flies its usual return and landing.

Safety: any open-loop phase ends early (PID recovery) if the drone leaves a ``max_excursion``
box around ``hover_pos`` in x/y, rises more than ``max_rise`` above it or falls below ``min_z``.
With ``ramp_deg_s`` the swing lasts ``hold_s`` plus the ramp time for the 2A change.

Parameters come from an optional ``[step]`` table in the config (``config/step_test.toml``).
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
logger = logging.getLogger("lsy_drone_racing.control.step_controller")

DEFAULTS = {
    "hover_pos": [0.0, 0.0, 1.2],  # m, absolute
    "takeoff_s": 4.0,
    "hover_s": 2.5,
    "axis": "pitch",  # "pitch" (moves along x) or "roll" (moves along y)
    "amplitudes_deg": [15.0, 25.0, 35.0, 45.0],
    "repeats": 1,
    "hold_s": 0.2,  # per half of the doublet
    "ramp_deg_s": 0.0,  # slew of the swing; 0 = instant step
    "thrust_mode": "level",  # "level" or "cap"
    "thrust_cap": 0.72,  # N, collective (race policies' cap)
    "recover_s": 3.0,
    "max_excursion": 0.6,  # m around hover_pos in x and y; ends tilt/swing early
    "max_rise": 0.4,  # m above hover_pos; ends tilt/swing early
    "min_z": 0.6,  # m; ends tilt/swing early
}


def _min_jerk(s: float) -> tuple[float, float]:
    """Position and velocity shape of a minimum-jerk segment at normalised time s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4


class StepController(Controller):
    """Hover, then attitude doublets with PID recovery in between; finishes so the env can land."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Read parameters and the drone model; start at the current position."""
        super().__init__(obs, info, config)
        self._freq = float(config.env.freq)
        params = dict(DEFAULTS)
        overrides = config.get("step", None)
        if overrides is not None:
            unknown = set(overrides) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown [step] parameters: {sorted(unknown)}")
            params.update({k: overrides[k] for k in overrides})
        if params["axis"] not in ("pitch", "roll"):
            raise ValueError("axis must be 'pitch' or 'roll'")
        if params["thrust_mode"] not in ("level", "cap"):
            raise ValueError("thrust_mode must be 'level' or 'cap'")
        if max(params["amplitudes_deg"]) > 70:
            raise ValueError("amplitudes above 70 deg are not allowed")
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
        low = np.asarray(limits["pos_limit_low"], float)
        high = np.asarray(limits["pos_limit_high"], float)
        self.hover_pos = np.asarray(params["hover_pos"], float)
        exc = float(params["max_excursion"])
        if np.any(self.hover_pos - exc < low) or np.any(self.hover_pos + exc > high):
            raise ValueError("hover_pos +- max_excursion must lie inside the safety limits")

        self.start = np.asarray(obs["pos"], float).copy()
        self.steps = [a for a in params["amplitudes_deg"] for _ in range(int(params["repeats"]))]
        self._i = 0  # index of the current step
        self._tick = 0
        self._phase = "takeoff"
        self._phase_t0 = 0.0
        self._sign = 1.0
        self._cmd_tilt = 0.0  # deg, current open-loop command on the chosen axis
        self._hover_thrust: list[float] = []
        self._hover_T = self.mass * self.g
        self._finished = False
        self._last = np.zeros(4)

    # Controller interface ---------------------------------------------------------------------

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Return [roll, pitch, yaw, collective thrust] for the current phase."""
        t = self._tick / self._freq
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        self._advance(t, pos)
        tau = t - self._phase_t0
        if self._phase in ("tilt", "swing"):
            amp = self.steps[self._i]
            target = self._sign * amp * (1.0 if self._phase == "tilt" else -1.0)
            ramp = float(self.p["ramp_deg_s"])
            if ramp > 0 and self._phase == "swing":
                step = ramp / self._freq
                lo, hi = self._cmd_tilt - step, self._cmd_tilt + step
                self._cmd_tilt = float(np.clip(target, lo, hi))
            else:
                self._cmd_tilt = target
            tilt = math.radians(self._cmd_tilt)
            if self.p["thrust_mode"] == "cap":
                thrust = self.thrust_max
            else:
                thrust = self._hover_T / max(math.cos(tilt), 0.3)
            thrust = float(np.clip(thrust, self.thrust_min, self.thrust_max))
            rp = [0.0, tilt] if self.p["axis"] == "pitch" else [tilt, 0.0]
            action = np.array([*rp, 0.0, thrust], dtype=np.float32)
        else:
            des_pos, des_vel = self._reference(tau)
            action = self._pid(des_pos, des_vel, pos, vel, obs["quat"])
            if self._phase == "hover" and tau > 0.5 * self.p["hover_s"]:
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
        """Advance the clock; True once all steps are done."""
        self._tick += 1
        return self._finished

    def episode_callback(self):
        """Reset the clock and the integral term."""
        self._tick = 0
        self.i_error[:] = 0.0

    def deployment_diagnostics(self) -> dict:
        """Recorded with every control step by ``scripts/deploy.py --log``."""
        amp = self.steps[self._i] if self._phase in ("tilt", "swing", "recover") else 0.0
        return {
            "phase": self._phase,
            "doublet_index": int(self._i),
            "amplitude_deg": float(amp),
            "cmd_tilt_deg": float(self._cmd_tilt) if self._phase in ("tilt", "swing") else None,
            "commanded_thrust": float(self._last[3]),
        }

    def enable_deployment_recording(self, obs: dict) -> dict:
        """Recorded once at the start of a recorded deployment."""
        return {
            "controller": "step_controller",
            "params": self.p,
            "mass": self.mass,
            "thrust_max": self.thrust_max,
            "start": self.start.tolist(),
        }

    # Phases -----------------------------------------------------------------------------------

    def _enter(self, phase: str, t: float, pos: NDArray, note: str = "") -> None:
        self._phase, self._phase_t0 = phase, t
        logger.info(f"t = {t:5.2f} s  step {self._i}  phase -> {phase}  z = {pos[2]:.2f} m {note}")

    def _unsafe(self, pos: NDArray) -> bool:
        off = np.abs(pos - self.hover_pos)
        rise = pos[2] - self.hover_pos[2]
        return bool(
            np.any(off[:2] > self.p["max_excursion"])
            or rise > self.p["max_rise"]
            or pos[2] < self.p["min_z"]
        )

    def _swing_s(self) -> float:
        """Swing duration: the hold plus the time the ramp needs for the 2A change."""
        ramp = float(self.p["ramp_deg_s"])
        extra = 2.0 * self.steps[self._i] / ramp if ramp > 0 else 0.0
        return float(self.p["hold_s"]) + extra

    def _advance(self, t: float, pos: NDArray) -> None:
        tau = t - self._phase_t0
        p = self.p
        if self._phase == "takeoff" and tau >= p["takeoff_s"]:
            self._enter("hover", t, pos)
        elif self._phase == "hover" and tau >= p["hover_s"]:
            if self._hover_thrust:
                self._hover_T = float(np.mean(self._hover_thrust))
            logger.info(f"hover thrust {self._hover_T:.3f} N")
            self._start_step(t, pos)
        elif self._phase in ("tilt", "swing") and self._unsafe(pos):
            self._enter("recover", t, pos, "(safety box: ended early)")
            self.i_error[:] = 0.0
        elif self._phase == "tilt" and tau >= p["hold_s"] - 1e-9:
            self._enter("swing", t, pos)
        elif self._phase == "swing" and tau >= self._swing_s() - 1e-9:
            self.i_error[:] = 0.0
            self._enter("recover", t, pos)
        elif self._phase == "recover" and tau >= p["recover_s"]:
            self._i += 1
            if self._i < len(self.steps):
                self._start_step(t, pos)
            else:
                self._i = len(self.steps) - 1
                self._finished = True

    def _start_step(self, t: float, pos: NDArray) -> None:
        """Tilt first towards the hover point so the doublet stays centred."""
        k = 0 if self.p["axis"] == "pitch" else 1
        off = pos[k] - self.hover_pos[k]
        # +pitch accelerates towards +x, +roll towards -y
        towards = -np.sign(off) if abs(off) > 0.05 else (1.0 if self._i % 2 == 0 else -1.0)
        self._sign = towards if self.p["axis"] == "pitch" else -towards
        self._enter("tilt", t, pos, f"(amplitude {self.steps[self._i]:.0f} deg)")

    def _reference(self, tau: float) -> tuple[NDArray, NDArray]:
        if self._phase == "takeoff":
            s, ds = _min_jerk(tau / self.p["takeoff_s"])
            delta = self.hover_pos - self.start
            return self.start + s * delta, ds * delta / self.p["takeoff_s"]
        return self.hover_pos, np.zeros(3)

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
