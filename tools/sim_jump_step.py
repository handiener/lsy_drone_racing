"""Simulate one jump-test hop in crazyflow with the training dynamics and save the thrust.

Hover (m·g) -> 0.8 N burn for 0.5 s -> 0.2 N brake, commanded at 50 Hz as deployed, physics at
500 Hz, cf21B_500 with first_principles dynamics (per-motor rotor spin-up/down, no command delay).
Saved: the rotor thrust (from the simulated rotor speeds) and the specific force along body z,
i.e. what an accelerometer would read: (thrust + linear body drag) / m, with first_principles'
drag_matrix. It is checked against the second derivative of the simulated position.

This needs crazyflow, which the lsy_drone_racing environment has (this branch's does not):
    JAX_PLATFORMS=cpu ../lsy_drone_racing/.pixi/envs/gpu/bin/python tools/sim_jump_step.py
Writes analysis/jump_sim_step.json, which tools/jump_thrust.py overlays on the real burns.
"""

import json
from pathlib import Path

import numpy as np
from crazyflow.dynamics import load_params
from crazyflow.sim import Sim
from crazyflow.sim.sim import Control, Drone, Dynamics
from scipy.spatial.transform import Rotation  # after crazyflow, which sets SCIPY_ARRAY_API

OUT = Path(__file__).resolve().parents[1] / "analysis" / "jump_sim_step.json"
CMD_HZ, SIM_HZ = 50, 500
BURN_S, BRAKE_N, BURN_N = 0.5, 0.2, 0.8


def main() -> None:
    p = load_params(Dynamics.first_principles, Drone.cf21B_500)
    k = np.asarray(p["rpm2thrust"]).reshape(-1)
    sim = Sim(n_worlds=1, n_drones=1, drone=Drone.cf21B_500, dynamics=Dynamics.first_principles,
              control=Control.attitude, freq=SIM_HZ, attitude_freq=SIM_HZ, device="cpu")  # fmt: skip
    sim.reset()
    mass, drag_zz = float(p["mass"]), float(np.asarray(p["drag_matrix"])[2, 2])
    hover = mass * 9.81
    # start at rest with the rotors at hover speed (spinning up from 0 would leave the drone sinking)
    rpm_hover = float(max(np.roots([k[2], k[1], k[0] - hover / 4]).real))
    states = sim.data.states
    sim.data = sim.data.replace(states=states.replace(
        pos=states.pos.at[..., 2].set(1.0), rotor_vel=states.rotor_vel.at[...].set(rpm_hover)))
    thrust, cmd, vz_body, acc, vel_w, quat = [], [], [], [], [], []
    for value, seconds in ((hover, 1.5), (BURN_N, BURN_S), (BRAKE_N, 0.4)):
        for _ in range(int(round(seconds * CMD_HZ))):
            sim.attitude_control(np.array([[[0.0, 0.0, 0.0, value]]], dtype=np.float32))
            for _ in range(SIM_HZ // CMD_HZ):
                sim.step(1)
                rpm = np.asarray(sim.data.states.rotor_vel)[0, 0]
                T = float(np.sum(k[0] + k[1] * rpm + k[2] * rpm**2))
                q = np.asarray(sim.data.states.quat)[0, 0]
                v = np.asarray(sim.data.states.vel)[0, 0]
                vbz = float(Rotation.from_quat(q).inv().apply(v)[2])
                thrust.append(T)
                cmd.append(value)
                vz_body.append(vbz)
                acc.append((T + drag_zz * vbz) / mass)
                vel_w.append(v)
                quat.append(q)
    t = np.arange(len(thrust)) / SIM_HZ - 1.5  # burn starts at t = 0
    # check: body-z component of (dv/dt + g) from the simulated velocity
    a_w = np.gradient(np.asarray(vel_w), 1 / SIM_HZ, axis=0) + [0, 0, 9.81]
    bz = Rotation.from_quat(np.asarray(quat)).as_matrix()[:, :, 2]
    check = np.einsum("nj,nj->n", bz, a_w)
    d = np.abs(check[5:-5] - np.asarray(acc)[5:-5])
    print(f"specific force vs. check: median {np.median(d):.4f}, 99th pct {np.percentile(d, 99):.3f}, max {d.max():.3f} m/s^2, "
          f"drag_zz {drag_zz:.4f} N/(m/s), vz at burn end {vz_body[int(round((1.5 + BURN_S) * SIM_HZ)) - 1]:.2f} m/s")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "crazyflow first_principles, cf21B_500, attitude control, 50 Hz command, 500 Hz physics; "
        "T rotor thrust [N], acc specific force along body z incl. drag [m/s^2]",
        "t": np.round(t, 4).tolist(), "T": np.round(thrust, 5).tolist(), "cmd": np.round(cmd, 4).tolist(),
        "acc": np.round(acc, 4).tolist(), "vz_body": np.round(vz_body, 4).tolist(), "mass": mass, "drag_zz": drag_zz,
        "t_brake": BURN_S,
    }))  # fmt: skip
    print("wrote", OUT)


if __name__ == "__main__":
    main()
