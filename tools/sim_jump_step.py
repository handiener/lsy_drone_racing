"""Simulate one jump-test hop in crazyflow with the training dynamics and save the thrust.

Hover (m·g) -> 0.8 N burn for 0.5 s -> 0.2 N brake, commanded at 50 Hz as deployed, physics at
500 Hz, cf21B_500 with first_principles dynamics (per-motor rotor spin-up/down, no command delay).
The thrust is computed from the simulated rotor speeds.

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

OUT = Path(__file__).resolve().parents[1] / "analysis" / "jump_sim_step.json"
CMD_HZ, SIM_HZ = 50, 500
BURN_S, BRAKE_N, BURN_N = 0.5, 0.2, 0.8


def main() -> None:
    p = load_params(Dynamics.first_principles, Drone.cf21B_500)
    k = np.asarray(p["rpm2thrust"]).reshape(-1)
    sim = Sim(n_worlds=1, n_drones=1, drone=Drone.cf21B_500, dynamics=Dynamics.first_principles,
              control=Control.attitude, freq=SIM_HZ, attitude_freq=SIM_HZ, device="cpu")  # fmt: skip
    sim.reset()
    sim.data = sim.data.replace(states=sim.data.states.replace(pos=sim.data.states.pos.at[..., 2].set(1.0)))
    hover = float(p["mass"]) * 9.81
    thrust, cmd = [], []
    for value, seconds in ((hover, 1.5), (BURN_N, BURN_S), (BRAKE_N, 0.4)):
        for _ in range(int(round(seconds * CMD_HZ))):
            sim.attitude_control(np.array([[[0.0, 0.0, 0.0, value]]], dtype=np.float32))
            for _ in range(SIM_HZ // CMD_HZ):
                sim.step(1)
                rpm = np.asarray(sim.data.states.rotor_vel)[0, 0]
                thrust.append(float(np.sum(k[0] + k[1] * rpm + k[2] * rpm**2)))
                cmd.append(value)
    t = np.arange(len(thrust)) / SIM_HZ - 1.5  # burn starts at t = 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "crazyflow first_principles, cf21B_500, attitude control, 50 Hz command, 500 Hz physics",
        "t": np.round(t, 4).tolist(), "T": np.round(thrust, 5).tolist(), "cmd": np.round(cmd, 4).tolist(),
        "t_brake": BURN_S,
    }))  # fmt: skip
    print("wrote", OUT)


if __name__ == "__main__":
    main()
