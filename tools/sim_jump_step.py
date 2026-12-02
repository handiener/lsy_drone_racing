"""Simulate one jump-test hop in crazyflow with the training dynamics and save the thrust.

Hover (m·g) -> 0.8 N burn for 0.5 s -> 0.2 N brake, commanded at 50 Hz as deployed, physics at
500 Hz, cf21B_500 with first_principles dynamics (per-motor rotor spin-up/down, no command delay).
Saved: the rotor thrust (from the simulated rotor speeds) and the specific force along body z,
i.e. what an accelerometer would read: (thrust + linear body drag) / m, with first_principles'
drag_matrix. It is checked against the second derivative of the simulated position.

A second run caps each motor at CAP_N / 4 (0.67 N in total) by overriding thrust_max in the
force-torque stage only (crazyflow clips each motor force there before converting it to rotor
speed). The PWM mapping and attitude gains of the attitude stage, and the installed crazyflow
parameter files, stay unchanged.

A third run uses the fixed_gain training model (thrust_curve.py on the exp/thrust-curve branch
of lsy_drone_racing: the firmware motor chain with pack gain 0.93, rest voltage 4.2 V, no sag),
which replaces crazyflow's attitude stage. It is skipped when that module is not importable.

This needs crazyflow, which the lsy_drone_racing environment has (this branch's does not):
    JAX_PLATFORMS=cpu PYTHONPATH=../lsy_drone_racing ../lsy_drone_racing/.pixi/envs/gpu/bin/python tools/sim_jump_step.py
(the fixed_gain run needs that checkout on a branch with thrust_curve.py, e.g. exp/thrust-curve)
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
CAP_N = 0.67  # total thrust cap of the experiment [N], from the fit to the 1 Dec hops


FIXED_GAIN = {"tc_gain": 0.93, "tc_v_rest": 4.2, "tc_sag": 0.0}  # thrust_curve_fixed_gain.yaml


def simulate(cap: float | None, thrust_curve: dict | None = None) -> dict:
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
    if thrust_curve is not None:  # fixed_gain: firmware motor chain instead of crazyflow's attitude stage
        from crazyflow.sim.pipeline import replace_fn
        from lsy_drone_racing.control.rl_race.env_wrapper import thrust_curve as tc

        replace_fn(sim.step_pipeline, tc.firmware_attitude2force_torque, "attitude_controller")
        sim.build_step_fn()
        att = sim.data.controls.attitude
        params = dict(att.params, **{key: np.full((1, 1), v, dtype=np.float32) for key, v in thrust_curve.items()})
        sim.data = sim.data.replace(controls=sim.data.controls.replace(attitude=att.replace(params=params)))
    if cap is not None:  # per-motor force clip of the force-torque stage
        ft = sim.data.controls.force_torque
        params = dict(ft.params, thrust_max=cap / 4)
        sim.data = sim.data.replace(controls=sim.data.controls.replace(force_torque=ft.replace(params=params)))
    thrust, cmd, vz_body, acc, vel_w, quat = [], [], [], [], [], []
    # hover command that holds the weight (a closed loop, like the jump controller, finds it too)
    hover_cmd = hover / thrust_curve["tc_gain"] if thrust_curve else hover
    for value, seconds in ((hover_cmd, 1.5), (BURN_N, BURN_S), (BRAKE_N, 0.4)):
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
    print(f"cap {cap}, thrust curve {thrust_curve}: specific force vs. check: median {np.median(d):.4f}, 99th pct {np.percentile(d, 99):.3f}, max {d.max():.3f} m/s^2, "
          f"drag_zz {drag_zz:.4f} N/(m/s), vz at burn end {vz_body[int(round((1.5 + BURN_S) * SIM_HZ)) - 1]:.2f} m/s")
    return {
        "t": np.round(t, 4).tolist(), "T": np.round(thrust, 5).tolist(), "cmd": np.round(cmd, 4).tolist(),
        "acc": np.round(acc, 4).tolist(), "vz_body": np.round(vz_body, 4).tolist(), "mass": mass, "drag_zz": drag_zz,
        "t_brake": BURN_S,
    }  # fmt: skip


def main() -> None:
    out = simulate(None)
    capped = simulate(CAP_N)
    print(f"plateau 0.15-0.5 s: sim {np.mean(np.asarray(out['acc'])[(np.asarray(out['t']) >= 0.15) & (np.asarray(out['t']) < 0.5)]):.2f}, "
          f"capped {np.mean(np.asarray(capped['acc'])[(np.asarray(capped['t']) >= 0.15) & (np.asarray(capped['t']) < 0.5)]):.2f} m/s^2; "
          f"max rotor thrust capped {max(capped['T']):.4f} N")
    out["source"] = ("crazyflow first_principles, cf21B_500, attitude control, 50 Hz command, 500 Hz physics; "
                     "T rotor thrust [N], acc specific force along body z incl. drag [m/s^2]")  # fmt: skip
    out["capped"] = dict(capped, cap=CAP_N, note="force-torque stage thrust_max = cap / 4 per motor")
    try:
        fixed = simulate(None, FIXED_GAIN)
    except ImportError as e:
        print("fixed_gain model skipped:", e)
    else:
        print(f"fixed_gain: max rotor thrust {max(fixed['T']):.4f} N")
        out["fixed_gain"] = dict(fixed, note="thrust_curve.py, gain 0.93, rest 4.2 V, no sag", **FIXED_GAIN)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
