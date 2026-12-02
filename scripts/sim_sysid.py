"""Fly the sys-id sequence in simulation and summarise every maneuver.

    pixi run python scripts/sim_sysid.py                       # config/sysid.toml, clean sim
    pixi run python scripts/sim_sysid.py --cap=0.65            # real drone's thrust cap (1 Dec fit)
    pixi run python scripts/sim_sysid.py --clean=False --render=True

Checks before a flight that the sequence finishes, stays inside the arena, and that each maneuver
ends the way it should (time, or one of its limits). ``--cap`` clips each motor at cap / 4 in
crazyflow's force-torque stage, as fitted to the 1 Dec flights (0.63-0.67 N), so the sequence is
also checked with the weaker real drone. ``--clean`` switches off the random disturbance force and
the randomizations of the config.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lsy_drone_racing.utils import load_config, load_controller  # isort: skip  (first: sets SCIPY_ARRAY_API)

import fire
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.envs.drone_race import DroneRaceEnv

logger = logging.getLogger(__name__)


def main(config: str = "sysid.toml", clean: bool = True, cap: float | None = None, render: bool = False):
    """Run one sys-id flight in the simulator and print a per-maneuver table."""
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(Path(__file__).parents[1] / "config" / config)
    cfg.sim.render = render
    ctrl_cls = load_controller(Path(__file__).parents[1] / "lsy_drone_racing/control" / cfg.controller.file)
    # built directly: gymnasium.make would keep the registered 30 s limit of DroneRacing-v0
    env = DroneRaceEnv(
        freq=cfg.env.freq,
        sim_config=cfg.sim,
        sensor_range=cfg.env.sensor_range,
        control_mode=cfg.env.control_mode,
        track=cfg.env.track,
        disturbances=None if clean else cfg.env.get("disturbances"),
        randomizations=None if clean else cfg.env.get("randomizations"),
        seed=cfg.env.seed,
        max_episode_steps=int(cfg.env.freq * 900),
    )
    env = JaxToNumpy(env)
    obs, info = env.reset()
    if cap is not None:
        core = env.unwrapped  # the env keeps the sim state in data.sim_data (reset copies it from the sim)
        sd = core.data.sim_data
        ft = sd.controls.force_torque
        ft = ft.replace(params=dict(ft.params, thrust_max=ft.params["thrust_max"] * 0 + cap / 4))
        core.data = core.data.replace(sim_data=sd.replace(controls=sd.controls.replace(force_torque=ft)))
    ctrl = ctrl_cls(obs, info, cfg)
    print(f"{len(ctrl.maneuvers)} maneuvers")
    rows, cur, t = [], None, 0.0
    extremes = dict(z_min=np.inf, z_max=-np.inf, tilt=0.0, xy=0.0)
    terminated = truncated = finished = False
    while not (terminated or truncated or finished):
        action = ctrl.compute_control(obs, info)
        d = ctrl.deployment_diagnostics()
        pos, vel = obs["pos"], obs["vel"]
        tilt = np.degrees(np.arccos(np.clip(R.from_quat(obs["quat"]).as_matrix()[2, 2], -1, 1)))
        key = (d["maneuver_index"], d["phase"])
        if d["phase"] not in ("takeoff", "drift"):
            extremes.update(z_min=min(extremes["z_min"], pos[2]), z_max=max(extremes["z_max"], pos[2]),
                            tilt=max(extremes["tilt"], tilt), xy=max(extremes["xy"], np.linalg.norm(pos[:2] - ctrl.hover_pos[:2])))  # fmt: skip
        if d["phase"] in ("maneuver", "catch"):
            if cur is None or cur["key"] != key:
                cur = dict(key=key, label=d["maneuver"], phase=d["phase"], t0=t, z=[pos[2]], vz=[vel[2]], tilt=[tilt],
                           xy=[np.linalg.norm(pos[:2] - ctrl.hover_pos[:2])], thrust=[action[3]])  # fmt: skip
                rows.append(cur)
            else:
                for k, v in (("z", pos[2]), ("vz", vel[2]), ("tilt", tilt), ("thrust", action[3]),
                             ("xy", np.linalg.norm(pos[:2] - ctrl.hover_pos[:2]))):  # fmt: skip
                    cur[k].append(v)
            cur["t1"] = t + 1 / cfg.env.freq
        obs, reward, terminated, truncated, info = env.step(action)
        finished = ctrl.step_callback(action, obs, reward, terminated, truncated, info)
        if render:
            env.render()
        t += 1 / cfg.env.freq
    print(f"{'maneuver':42s} {'phase':8s} {'dur s':>6s} {'z min':>6s} {'z max':>6s} {'vz min':>7s} {'vz max':>7s} "
          f"{'tilt':>5s} {'xy dev':>6s} {'cmd':>5s}")  # fmt: skip
    for r in rows:
        print(f"{r['label']:42s} {r['phase']:8s} {r['t1'] - r['t0']:6.2f} {min(r['z']):6.2f} {max(r['z']):6.2f} "
              f"{min(r['vz']):7.2f} {max(r['vz']):7.2f} {max(r['tilt']):5.0f} {max(r['xy']):6.2f} {np.mean(r['thrust']):5.2f}")  # fmt: skip
    status = "finished" if finished else ("TERMINATED (crash or out of bounds)" if terminated else "truncated")
    print("after takeoff, before drift: z {z_min:.2f}-{z_max:.2f} m, max tilt {tilt:.0f} deg, max xy deviation {xy:.2f} m".format(**extremes))
    print(f"{status} after {t:.1f} s, final pos {np.round(obs['pos'], 2)}, hover thrust {ctrl.hover_thrust:.3f} N")
    env.close()


if __name__ == "__main__":
    fire.Fire(main)
