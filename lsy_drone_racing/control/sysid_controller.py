"""Scripted system-identification flight: thrust curve, motor dynamics, torque authority, drag.

The sequence (attitude interface, 50 Hz; see ``docs/sys_id.md``):

1. ``takeoff`` to ``hover_height`` above the start, ``hover`` to estimate the hover thrust.
2. For each of ``n_cycles`` cycles, the maneuvers of ``sequence`` in order. Before each maneuver
   a ``settle`` phase moves the drone with the PID to the maneuver's start point and holds it.
   Maneuvers:

   - ``staircase``: one open-loop level burn per collective thrust in ``step_levels``, each up to
     ``step_max_s``. Burns above the hover thrust start ``step_offset_z`` below the hover point,
     those below it start ``step_offset_z`` above. A burn ends early once the drone has moved
     ``step_max_dz`` or reaches ``step_max_vz_up`` / ``step_max_vz_down``. The order is
     shuffled per cycle (``shuffle``), so thrust level and battery voltage are not correlated.
   - ``prbs``: PID hold of the hover point plus a pseudo-random collective offset of
     +-``prbs_amp`` that switches after 1 to ``prbs_max_hold`` control steps: motor dynamics and
     delay near hover.
   - ``doublets``: open-loop attitude doublets around hover: +A, -A, 0 for ``doublet_half_s``
     each, roll and pitch with each amplitude in ``doublet_deg``, collective = hover thrust /
     cos(A). Yaw: +-``doublet_yaw_deg`` around the current heading.
   - ``sat_doublets``: level burn at ``sat_thrust`` for ``sat_pre_s``, then a roll and a pitch
     doublet of ``sat_deg`` while keeping that collective, so motors saturate while torque is
     demanded (torque authority at the thrust limit). Starts ``step_offset_z`` below hover.
   - ``dash``: PID-tracked straight lines between ``dash_a`` and ``dash_b`` at each speed in
     ``dash_speeds`` (trapezoid, ``dash_accel``), alternating direction: horizontal drag.
     Not in the default sequence: the line must be free of gates and obstacles.

   After an open-loop maneuver, ``catch`` brakes level at ``brake_thrust`` while the drone still
   climbs faster than ``brake_end_vz`` (up to ``max_z``), then the next ``settle`` takes over.
   Any open-loop phase ends early (-> ``catch``) when the drone leaves the box given by
   ``min_z``, ``max_z`` and ``max_xy_dev`` around the hover point.
3. ``drift`` towards the arena centre, then the controller reports finished and the environment
   flies its return-to-start and landing.

Every control step records the phase and the maneuver label (``deployment_diagnostics``), so the
analysis can cut the recording into maneuvers. Nothing is estimated in flight: the lags (radio +
firmware, motor + propeller, attitude loop, mocap age) are fitted afterwards from the recording and
the onboard log, see "Lag estimation" in ``docs/sys_id.md``. Parameters come from the ``[sysid]`` table of the
config (``config/sysid.toml``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger("lsy_drone_racing.control.sysid_controller")

DEFAULTS = {
    "hover_height": 1.0,  # m above the start
    "takeoff_s": 4.0,
    "hover_s": 3.0,
    "settle_move_s": 1.5,  # PID move to the next maneuver's start point
    "settle_hold_s": 1.5,  # PID hold there before the maneuver
    "n_cycles": 2,
    "sequence": ["staircase", "prbs", "doublets", "sat_doublets"],
    "shuffle": True,  # shuffle the staircase levels per cycle
    "seed": 0,
    # staircase: open-loop level burns
    "step_levels": [0.30, 0.36, 0.42, 0.50, 0.58, 0.66, 0.74, 0.80],  # N collective
    "step_max_s": 0.8,
    "step_offset_z": 0.3,  # m: up-steps start this far below the hover point, down-steps above
    "step_max_dz": 0.4,  # m moved during the burn; ends it
    "step_max_vz_up": 1.8,  # m/s
    "step_max_vz_down": 1.2,  # m/s
    # prbs: collective offset on top of the PID
    "prbs_s": 6.0,
    "prbs_amp": 0.08,  # N
    "prbs_max_hold": 4,  # control steps
    # doublets around hover
    "doublet_deg": [10.0, 20.0, 30.0],
    "doublet_yaw_deg": 45.0,
    "doublet_half_s": 0.2,
    # doublets at high collective
    "sat_thrust": 0.72,  # N
    "sat_pre_s": 0.1,
    "sat_deg": 20.0,
    "sat_half_s": 0.12,
    # dash: horizontal straight lines (not in the default sequence)
    "dash_a": [-0.5, 0.0],  # m, x/y; the height is the hover height
    "dash_b": [1.5, 0.0],
    "dash_speeds": [1.0, 2.0, 3.0],  # m/s; capped by what the line length allows
    "dash_accel": 3.0,  # m/s^2
    # brake and safety box for the open-loop phases
    "brake_thrust": 0.2,  # N, level
    "brake_end_vz": 0.2,  # m/s
    "min_z": 0.45,  # m absolute
    "max_z": 1.7,  # m absolute
    "max_xy_dev": 0.7,  # m from the hover point
    # hand-over
    "drift_speed": 0.25,
    "drift_s": 1.5,
}
MANEUVERS = ("staircase", "prbs", "doublets", "sat_doublets", "dash")


def _min_jerk(s: float) -> tuple[float, float, float]:
    """Position, velocity and acceleration shape of a minimum-jerk segment at s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return (
        10 * s**3 - 15 * s**4 + 6 * s**5,
        30 * s**2 - 60 * s**3 + 30 * s**4,
        60 * s - 180 * s**2 + 120 * s**3,
    )


def _trapezoid(dist: float, v: float, a: float) -> tuple[float, float, float]:
    """Peak speed, accel time and total time of a rest-to-rest trapezoid over dist."""
    v = min(v, math.sqrt(dist * a))  # triangle if the line is too short for v
    t_acc = v / a
    return v, t_acc, 2 * t_acc + (dist - v * t_acc) / v


@dataclass
class Maneuver:
    """One maneuver: kind, label for the recording, start point and parameters."""

    kind: str
    label: str
    start: NDArray
    params: dict = field(default_factory=dict)


class SysIdController(Controller):
    """Scripted maneuvers for system identification; finishes so the env can land."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Read parameters, the drone model and the arena; build the maneuver list."""
        super().__init__(obs, info, config)
        self._freq = float(config.env.freq)
        self.p = dict(DEFAULTS)
        overrides = config.get("sysid", None)
        if overrides is not None:
            unknown = set(overrides) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown [sysid] parameters: {sorted(unknown)}")
            self.p.update({k: overrides[k] for k in overrides})
        bad = set(self.p["sequence"]) - set(MANEUVERS)
        if bad:
            raise ValueError(f"Unknown maneuvers in sequence: {sorted(bad)}; known: {MANEUVERS}")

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
        self.start = np.asarray(obs["pos"], float).copy()
        self.hover_pos = self.start + np.array([0.0, 0.0, self.p["hover_height"]])
        self._check_heights(float(high[2]))
        self.hover_thrust = self.mass * self.g  # replaced by the measured PID hover thrust
        self.maneuvers = self.build_schedule()

        self._tick = 0
        self._phase = "takeoff"
        self._phase_t0 = 0.0
        self._phase_from = self.start.copy()
        self._k = -1  # index of the current maneuver
        self._finished = False
        self._hold_thrust: list[float] = []
        self._last_action = np.zeros(4)
        self._yaw0 = 0.0
        self._prbs: NDArray | None = None
        self._z0 = 0.0

    def _check_heights(self, ceiling: float) -> None:
        p, z = self.p, self.hover_pos[2]
        if not p["min_z"] + 0.1 < z - p["step_offset_z"]:
            raise ValueError("Up-steps would start too low: need min_z + 0.1 < hover - step_offset_z")
        if not z + p["step_offset_z"] < p["max_z"] - 0.1:
            raise ValueError("Down-steps would start too high: need hover + step_offset_z < max_z - 0.1")
        if not p["max_z"] < ceiling - 0.2:
            raise ValueError("max_z must stay 0.2 m below the arena ceiling (pos_limit_high z)")

    # Schedule ---------------------------------------------------------------------------------

    def build_schedule(self) -> list[Maneuver]:
        """All maneuvers of all cycles, in flight order."""
        p, hover = self.p, self.hover_pos
        rng = np.random.default_rng(p["seed"])
        up, down = hover - [0, 0, p["step_offset_z"]], hover + [0, 0, p["step_offset_z"]]
        out: list[Maneuver] = []
        for cycle in range(p["n_cycles"]):
            for kind in p["sequence"]:
                if kind == "staircase":
                    levels = list(p["step_levels"])
                    if p["shuffle"]:
                        rng.shuffle(levels)
                    for f in levels:
                        above = f > self.mass * self.g
                        out.append(Maneuver(kind, f"c{cycle} step {f:.2f} N", up if above else down,
                                            {"thrust": float(f), "up": above}))  # fmt: skip
                elif kind == "prbs":
                    out.append(Maneuver(kind, f"c{cycle} prbs", hover.copy(), {"seed": int(rng.integers(1 << 31))}))
                elif kind == "doublets":
                    for axis in ("roll", "pitch"):
                        for deg in p["doublet_deg"]:
                            out.append(Maneuver(kind, f"c{cycle} doublet {axis} {deg:g} deg", hover.copy(),
                                                {"axis": axis, "deg": float(deg), "half": p["doublet_half_s"]}))  # fmt: skip
                    if p["doublet_yaw_deg"] > 0:
                        out.append(Maneuver(kind, f"c{cycle} doublet yaw {p['doublet_yaw_deg']:g} deg", hover.copy(),
                                            {"axis": "yaw", "deg": float(p["doublet_yaw_deg"]), "half": p["doublet_half_s"]}))  # fmt: skip
                elif kind == "sat_doublets":
                    for axis in ("roll", "pitch"):
                        out.append(Maneuver(kind, f"c{cycle} sat {axis} {p['sat_deg']:g} deg at {p['sat_thrust']:.2f} N", up.copy(),
                                            {"axis": axis, "deg": float(p["sat_deg"]), "half": p["sat_half_s"],
                                             "thrust": float(p["sat_thrust"]), "pre": p["sat_pre_s"]}))  # fmt: skip
                elif kind == "dash":
                    a = np.array([*p["dash_a"], hover[2]], float)
                    b = np.array([*p["dash_b"], hover[2]], float)
                    for i, v in enumerate(p["dash_speeds"]):
                        p0, p1 = (a, b) if i % 2 == 0 else (b, a)
                        dist = float(np.linalg.norm(p1 - p0))
                        v_peak, t_acc, t_tot = _trapezoid(dist, float(v), p["dash_accel"])
                        out.append(Maneuver(kind, f"c{cycle} dash {v_peak:.1f} m/s", p0,
                                            {"to": p1, "v": v_peak, "t_acc": t_acc, "t_tot": t_tot}))  # fmt: skip
        return out

    # Controller interface ---------------------------------------------------------------------

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Return [roll, pitch, yaw, collective thrust] for the current phase."""
        t = self._tick / self._freq
        self._advance(t, obs)
        tau = t - self._phase_t0
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        ph = self._phase
        if ph == "maneuver":
            action = self._maneuver_action(tau, obs)
        elif ph == "catch":
            action = np.array([0.0, 0.0, self._yaw0, self.p["brake_thrust"]])
        else:
            des_pos, des_vel, des_acc = self._reference(tau)
            action = self._pid(des_pos, des_vel, des_acc, pos, vel, obs["quat"])
            if ph in ("hover", "settle") and self._holding(tau):
                self._hold_thrust.append(float(action[3]))
        action[3] = float(np.clip(action[3], self.thrust_min, self.thrust_max))
        self._last_action = action
        return action.astype(np.float32)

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

    @property
    def maneuver(self) -> Maneuver | None:
        """The current (or, while settling, the next) maneuver."""
        return self.maneuvers[self._k] if 0 <= self._k < len(self.maneuvers) else None

    def deployment_diagnostics(self) -> dict:
        """Recorded with every control step by ``scripts/deploy.py --record``."""
        m = self.maneuver
        return {
            "phase": self._phase,
            "maneuver": m.label if m else "",
            "maneuver_index": self._k,
            "commanded_thrust": float(self._last_action[3]),
            "hover_thrust": self.hover_thrust,
        }

    def enable_deployment_recording(self, obs: dict) -> dict:
        """Recorded once at the start of a recorded deployment."""
        return {
            "controller": "sysid_controller",
            "params": self.p,
            "mass": self.mass,
            "thrust_max": self.thrust_max,
            "start": self.start.tolist(),
            "maneuvers": [m.label for m in self.maneuvers],
        }

    # Phases -----------------------------------------------------------------------------------

    def _enter(self, phase: str, t: float, pos: NDArray) -> None:
        self._phase, self._phase_t0, self._phase_from = phase, t, pos.copy()
        m = self.maneuver
        label = f"  [{m.label}]" if m and phase in ("settle", "maneuver", "catch") else ""
        logger.info(f"t = {t:6.2f} s  {phase}{label}  z = {pos[2]:.2f} m")

    def _holding(self, tau: float) -> bool:
        if self._phase == "hover":
            return tau > 0.5 * self.p["hover_s"]
        return tau > self.p["settle_move_s"] + 0.5 * self.p["settle_hold_s"]

    def _update_hover_thrust(self) -> None:
        """Hover thrust = mean PID thrust in the second half of the last hold (level, at rest)."""
        if self._hold_thrust:
            self.hover_thrust = float(np.mean(self._hold_thrust))
        self._hold_thrust = []

    def _out_of_box(self, pos: NDArray) -> bool:
        p = self.p
        return bool(
            pos[2] < p["min_z"]
            or pos[2] > p["max_z"]
            or np.linalg.norm(pos[:2] - self.hover_pos[:2]) > p["max_xy_dev"]
        )

    def _advance(self, t: float, obs: dict) -> None:
        tau = t - self._phase_t0
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        p, ph = self.p, self._phase
        if ph == "takeoff" and tau >= p["takeoff_s"]:
            self._enter("hover", t, pos)
        elif ph == "hover" and tau >= p["hover_s"]:
            self._update_hover_thrust()
            logger.info(f"PID hover thrust {self.hover_thrust:.3f} N")
            self._next(t, pos)
        elif ph == "settle" and tau >= p["settle_move_s"] + p["settle_hold_s"]:
            self._update_hover_thrust()
            self._start_maneuver(t, obs)
        elif ph == "maneuver":
            if self._maneuver_done(tau, pos, vel):
                # closed loop, or not climbing: no brake needed, the PID takes over
                if self.maneuver.kind in ("prbs", "dash") or vel[2] < p["brake_end_vz"]:
                    self._next(t, pos)
                else:
                    self._enter("catch", t, pos)
        elif ph == "catch" and (vel[2] < p["brake_end_vz"] or pos[2] > p["max_z"]):
            self.i_error[:] = 0.0
            self._next(t, pos)
        elif ph == "drift" and tau >= p["drift_s"]:
            self._finished = True

    def _next(self, t: float, pos: NDArray) -> None:
        self._k += 1
        if self._k < len(self.maneuvers):
            self._enter("settle", t, pos)
        else:
            self._enter("drift", t, pos)

    def _start_maneuver(self, t: float, obs: dict) -> None:
        m = self.maneuver
        pos = np.asarray(obs["pos"], float)
        self._yaw0 = float(R.from_quat(obs["quat"]).as_euler("xyz")[2])
        self._z0 = float(pos[2])
        if m.kind == "prbs":
            rng = np.random.default_rng(m.params["seed"])
            n = int(round(self.p["prbs_s"] * self._freq))
            levels, i = np.empty(n), 0
            sign = 1.0
            while i < n:
                hold = int(rng.integers(1, self.p["prbs_max_hold"] + 1))
                levels[i : i + hold] = sign * self.p["prbs_amp"]
                sign, i = -sign, i + hold
            self._prbs = levels
        self._enter("maneuver", t, pos)

    def _maneuver_done(self, tau: float, pos: NDArray, vel: NDArray) -> bool:
        m, p = self.maneuver, self.p
        if m.kind == "staircase":
            vz_max = p["step_max_vz_up"] if m.params["up"] else p["step_max_vz_down"]
            if abs(pos[2] - self._z0) > p["step_max_dz"] or abs(vel[2]) > vz_max:
                return True
            return tau >= p["step_max_s"] - 1e-9 or self._out_of_box(pos)
        if m.kind == "prbs":
            return tau >= p["prbs_s"] - 1e-9
        if m.kind == "doublets":
            return tau >= 3 * m.params["half"] - 1e-9 or self._out_of_box(pos)
        if m.kind == "sat_doublets":
            if vel[2] > p["step_max_vz_up"] or pos[2] - self._z0 > p["step_max_dz"]:
                return True
            return tau >= m.params["pre"] + 2 * m.params["half"] - 1e-9 or self._out_of_box(pos)
        if m.kind == "dash":
            return tau >= m.params["t_tot"] + 0.5
        raise AssertionError(m.kind)

    def _maneuver_action(self, tau: float, obs: dict) -> NDArray:
        m, p = self.maneuver, self.p
        pos, vel = np.asarray(obs["pos"], float), np.asarray(obs["vel"], float)
        if m.kind == "staircase":
            return np.array([0.0, 0.0, self._yaw0, m.params["thrust"]])
        if m.kind == "prbs":
            k = min(int(round(tau * self._freq)), len(self._prbs) - 1)
            action = self._pid(m.start, np.zeros(3), np.zeros(3), pos, vel, obs["quat"])
            action[3] += self._prbs[k]
            return action
        if m.kind == "dash":
            des_pos, des_vel, des_acc = self._dash_reference(m, tau)
            return self._pid(des_pos, des_vel, des_acc, pos, vel, obs["quat"])
        # doublets: +A, -A, 0 (sat_doublets after a level pre-burn)
        pre = m.params.get("pre", 0.0)
        half = m.params["half"]
        s = 0.0 if tau < pre else (1.0 if tau < pre + half else (-1.0 if tau < pre + 2 * half else 0.0))
        a = math.radians(m.params["deg"]) * s
        rpy = [0.0, 0.0, self._yaw0]
        rpy[{"roll": 0, "pitch": 1, "yaw": 2}[m.params["axis"]]] += a
        if m.kind == "sat_doublets":
            thrust = m.params["thrust"]
        elif m.params["axis"] == "yaw":
            thrust = self.hover_thrust
        else:
            thrust = self.hover_thrust / math.cos(a)  # keep the vertical component
        return np.array([*rpy, thrust])

    def _dash_reference(self, m: Maneuver, tau: float) -> tuple[NDArray, NDArray, NDArray]:
        p0, p1 = m.start, m.params["to"]
        v, t_acc, t_tot = m.params["v"], m.params["t_acc"], m.params["t_tot"]
        dist = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / dist
        a = v / t_acc
        t = min(max(tau, 0.0), t_tot)
        if t < t_acc:
            s, ds, dds = 0.5 * a * t**2, a * t, a
        elif t < t_tot - t_acc:
            s, ds, dds = 0.5 * a * t_acc**2 + v * (t - t_acc), v, 0.0
        else:
            r = t_tot - t
            s, ds, dds = dist - 0.5 * a * r**2, a * r, -a if tau < t_tot else 0.0
        return p0 + s * u, ds * u, dds * u

    def _reference(self, tau: float) -> tuple[NDArray, NDArray, NDArray]:
        """Desired position, velocity and acceleration of the PID phases."""
        p, z3 = self.p, np.zeros(3)
        if self._phase in ("takeoff", "settle"):
            dur = p["takeoff_s"] if self._phase == "takeoff" else p["settle_move_s"]
            goal = self.hover_pos if self._phase == "takeoff" else self.maneuver.start
            s, ds, dds = _min_jerk(tau / dur)
            delta = goal - self._phase_from
            return self._phase_from + s * delta, ds * delta / dur, dds * delta / dur**2
        if self._phase == "drift":
            direction = self.arena_centre - self._phase_from[:2]
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm > 1e-3 else np.zeros(2)
            vel = np.array([*direction * p["drift_speed"], 0.0])
            return self._phase_from + vel * tau, vel, z3
        return self.hover_pos, z3, z3

    def _pid(
        self, des_pos: NDArray, des_vel: NDArray, des_acc: NDArray, pos: NDArray, vel: NDArray, quat: NDArray
    ) -> NDArray[np.floating]:
        """Position PID with gravity and acceleration feedforward (law of attitude_controller.py)."""
        pos_error = des_pos - pos
        self.i_error = np.clip(self.i_error + pos_error / self._freq, -self.ki_range, self.ki_range)
        target = self.kp * pos_error + self.ki * self.i_error + self.kd * (des_vel - vel)
        target += self.mass * des_acc
        target[2] += self.mass * self.g
        z_axis = R.from_quat(quat).as_matrix()[:, 2]
        thrust = float(np.clip(target.dot(z_axis), self.thrust_min, self.thrust_max))
        z_des = target / np.linalg.norm(target)
        x_c = np.array([1.0, 0.0, 0.0])  # yaw 0
        y_des = np.cross(z_des, x_c)
        y_des /= np.linalg.norm(y_des)
        x_des = np.cross(y_des, z_des)
        euler = R.from_matrix(np.vstack([x_des, y_des, z_des]).T).as_euler("xyz")
        return np.array([*euler, thrust])
