"""Race a multi-drone config in the official sim and record a video of every race.

The race loop is the one of ``scripts/multi_sim.py`` (rank-aware controllers, disabled drones are
skipped, finish times when all gates are passed); on top it renders a chase and a top view at the
video frame rate, tints each drone in its own colour with a one-second trail, and writes one
``seed<N>.mp4`` per seed plus ``results.json`` with times, gates and finish flags.

    python personal_tools/multi_race_video.py --config real_track_multi_vs_pid.toml \
        --labels "multi_pool3_s1" "PID 2.0" --races 3 --output outputs/videos/race_vs_pid
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gymnasium  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from crazyflow.sim.sim import sync_sim2mjx  # noqa: E402
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from lsy_drone_racing.utils import load_config, load_controller  # noqa: E402
from personal_tools._run_io import VideoWriter  # noqa: E402
from personal_tools.overlay_runs import COLORS, _drone_bodies, _sphere  # noqa: E402

MIN_START_GAP = 0.22  # m, same as the training env's start resampling
VIEWS = ((200.0, -28.0, 5.6, (0.0, 0.0, 0.7)), (90.0, -90.0, 7.0, (0.35, 0.0, 0.0)))


def _cameras() -> list[mujoco.MjvCamera]:
    cams = []
    for az, el, dist, look in VIEWS:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = look
        cams.append(cam)
    return cams


def race(config_name: str, labels: list[str], seed: int, output: Path | None, fps: float = 30.0,
         height: int = 720, hold: tuple[int, float] | None = None) -> dict | None:
    """Run one race with ``seed`` and write ``output``; return the race statistics.

    ``hold = (rank, seconds)`` keeps that drone on the ground (zero command, controller not
    called) for the first ``seconds``: a head start for the other drone. ``output = None``
    races without rendering.
    """
    config = load_config(REPO_ROOT / "config" / config_name)
    config.env.seed = seed
    config.sim.render = False
    control_path = REPO_ROOT / "lsy_drone_racing/control"
    names = [c["file"] for c in config.controller]
    classes = [load_controller(control_path / name) for name in names]
    freqs = np.array([kwargs["freq"] for kwargs in config.env.kwargs], dtype=np.int64)
    base_freq = int(freqs.max())
    periods = base_freq // freqs
    env = gymnasium.make(
        "MultiDroneRacing-v0",
        freq=base_freq,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.kwargs[0]["sensor_range"],
        control_mode=config.env.kwargs[0]["control_mode"],
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=seed,
    )
    env = JaxToNumpy(env)
    core = env.unwrapped
    sim = core.sim
    n_drones = sim.n_drones
    obs, info = env.reset()
    start = np.asarray(obs["pos"]).reshape(n_drones, 3)
    gap = min(np.linalg.norm(start[a, :2] - start[b, :2])
              for a in range(n_drones) for b in range(a + 1, n_drones))
    if gap < MIN_START_GAP:  # shared nominal start: drones would touch (upstream issue)
        env.close()
        return None
    controllers = []
    for rank, cls in enumerate(classes):
        ctrl_config = copy.deepcopy(config)
        ctrl_config.env.freq = np.int64(ctrl_config.env.kwargs[rank]["freq"])
        controllers.append(cls(obs, info | {"rank": rank}, ctrl_config))

    model, data = sim.mj_model, sim.mj_data
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1920)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 1080)
    width_main = int(height * 4 / 3)
    renderers = [mujoco.Renderer(model, height, width_main), mujoco.Renderer(model, height, height)]
    cams = _cameras()
    mocap_ids = np.asarray(sim.data.core.drone_mocap_ids).ravel()
    bodies = [_drone_bodies(model, int(np.nonzero(model.body_mocapid == m)[0][0])) for m in mocap_ids]
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
        small = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = small = ImageFont.load_default()
    n_seq = obs["gate_sequence"].shape[-1]
    trails: list[list[np.ndarray]] = [[] for _ in range(n_drones)]
    finish = np.full(n_drones, np.nan)
    end = np.full(n_drones, np.nan)  # time a drone was disabled (crash) or finished
    actions = np.zeros((n_drones, env.action_space.shape[1]), np.float32)
    done = np.zeros(n_drones, bool)
    held = np.zeros(n_drones, bool)
    hold_rank, hold_s = hold if hold is not None else (-1, 0.0)
    t_pass = np.full((n_drones, n_seq), np.nan)  # time each drone passed each gate
    passed_prev = np.zeros(n_drones, int)
    if output is not None:
        output.unlink(missing_ok=True)
    writer = (VideoWriter(output, fps, width_main + height, height) if output is not None
              else contextlib.nullcontext())
    i, next_frame = 0, 0.0
    min_gap = [np.inf, np.nan]  # closest approach of the two flying drones after 1 s, and when
    with writer:
        while True:
            t = i / base_freq
            disabled = np.asarray(core.data.disabled_drones[0])
            infos = [info | {"rank": r} for r in range(n_drones)]
            mask = (i % periods) == 0
            held[:] = False
            if hold_rank >= 0 and t < hold_s:
                held[hold_rank] = True
            for r, ctrl in enumerate(controllers):
                if held[r]:
                    actions[r] = 0.0  # zero attitude and minimum thrust: stays on the ground
                    continue
                if disabled[r]:
                    done[r] = True
                    if np.isnan(end[r]):
                        end[r] = t
                    continue
                if mask[r]:
                    actions[r] = ctrl.compute_control(obs, infos[r])
            obs, reward, terminated, truncated, info = env.step(actions)
            passed = np.asarray(obs["n_gates_passed"])
            new = (passed == n_seq) & np.isnan(finish)
            finish[new] = t
            for r in range(n_drones):
                t_pass[r, passed_prev[r]:passed[r]] = t
            passed_prev = passed.astype(int).copy()
            for r, ctrl in enumerate(controllers):
                if not disabled[r] and mask[r] and not held[r]:
                    done[r] = ctrl.step_callback(actions[r], obs, reward, terminated, truncated,
                                                 infos[r])
            pos = np.asarray(obs["pos"]).reshape(n_drones, 3)
            alive = ~np.asarray(core.data.disabled_drones[0])
            if n_drones == 2 and alive.all() and t > 1.0:
                gap = float(np.linalg.norm(pos[0] - pos[1]))
                if gap < min_gap[0]:
                    min_gap[:] = gap, t
            for r in range(n_drones):
                if not disabled[r]:
                    trails[r].append(pos[r].copy())
            if output is not None and t + 1e-9 >= next_frame:
                next_frame += 1.0 / fps
                _render_frame(core, sim, model, data, renderers, cams, bodies, trails, disabled, writer,
                              t, labels, passed, n_seq, finish, end, font, small, base_freq,
                              hold_rank, hold_s)
            i += 1
            if terminated | truncated | done.all():
                break
    env.close()
    for r in range(n_drones):
        if np.isnan(end[r]) and not np.isnan(finish[r]):
            end[r] = finish[r]
    passed = np.asarray(obs["n_gates_passed"])
    # Leader at every gate both drones passed (gate order is path independent); a change of
    # leader between consecutive gates is an overtake.
    lead_changes = []
    if n_drones == 2:
        both = np.flatnonzero(~np.isnan(t_pass).any(axis=0))
        leader = [int(np.argmin(t_pass[:, k])) for k in both]
        lead_changes = [{"gate": int(both[j]) + 1, "leader": labels[leader[j]],
                         "time": round(float(t_pass[leader[j], both[j]]), 2)}
                        for j in range(1, len(both)) if leader[j] != leader[j - 1]]
    return {
        "seed": seed,
        "labels": labels,
        "finished": [bool(p == n_seq) for p in passed],
        "finish_time": [None if np.isnan(f) else round(float(f), 2) for f in finish],
        "gates": [int(p) for p in passed],
        "crashed": [bool(p < n_seq and not np.isnan(e)) for p, e in zip(passed, end)],
        "duration": round(i / base_freq, 2),
        "min_gap": round(float(min_gap[0]), 3),
        "min_gap_time": round(float(min_gap[1]), 2),
        "hold": None if hold is None else {"drone": labels[hold_rank], "seconds": round(hold_s, 2)},
        "lead_changes": lead_changes,
    }


def _render_frame(core, sim, model, data, renderers, cams, bodies, trails, disabled, writer, t, labels,
                  passed, n_seq, finish, end, font, small, base_freq, hold_rank=-1,
                  hold_s=0.0) -> None:
    sim.data = core.data.sim_data  # the env steps its own copy of the sim data
    if not sim.data.core.mjx_synced:
        sim.data, sim.mjx_data = sync_sim2mjx(sim.data, sim.mjx_data, sim.mjx_model)
    data.qpos[:] = sim.mjx_data.qpos[0, :]
    data.mocap_pos[:] = sim.mjx_data.mocap_pos[0, :]
    data.mocap_quat[:] = sim.mjx_data.mocap_quat[0, :]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    images = []
    for renderer, cam in zip(renderers, cams):
        renderer.update_scene(data, cam)
        scene = renderer.scene
        for g in range(scene.ngeom):
            geom = scene.geoms[g]
            if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM:
                continue
            body = model.geom_bodyid[geom.objid]
            for r, drone in enumerate(bodies):
                if body in drone:
                    geom.rgba[:] = (*COLORS[r % len(COLORS)], 0.0 if disabled[r] else 1.0)
                    geom.matid = -1
        n_trail = int(base_freq)  # one second
        for r, trail in enumerate(trails):
            if disabled[r]:
                continue
            color = np.array([*COLORS[r % len(COLORS)], 1.0])
            recent = trail[-n_trail:]
            for j in range(0, len(recent), 3):
                _sphere(scene, recent[j], 0.006 + 0.01 * (j + n_trail - len(recent)) / n_trail,
                        color)
        images.append(renderer.render())
    frame = Image.fromarray(np.concatenate(images, axis=1))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((12, 12, 470, 54 + 34 * len(labels)), fill=(10, 20, 35))
    draw.text((24, 20), f"t = {t:5.2f} s", font=font, fill=(255, 255, 255))
    for r, label in enumerate(labels):
        y = 56 + 34 * r
        if not np.isnan(finish[r]):
            status = f"finished {finish[r]:.2f} s"
        elif disabled[r]:
            status = "crashed"
        elif r == hold_rank and t < hold_s:
            status = f"starts in {hold_s - t:.1f} s"
        else:
            status = ""
        rgb = tuple(int(255 * c) for c in COLORS[r % len(COLORS)])
        draw.rectangle((24, y + 4, 42, y + 22), fill=rgb)
        draw.text((52, y), f"{label}  {int(passed[r])}/{n_seq} gates  {status}", font=small,
                  fill=(255, 255, 255))
    writer.write(np.asarray(frame))


def main() -> None:
    """Parse arguments, race every seed and write the videos and results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--races", type=int, default=3, help="Races to run")
    parser.add_argument("--first_seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no_video_after", type=int, default=None,
                        help="Only write videos for the first N seeds (the rest: stats only)")
    parser.add_argument("--hold_drone", type=int, default=None,
                        help="Drone (rank) that waits on the ground: a head start for the other")
    parser.add_argument("--hold_range", type=float, nargs=2, default=(0.0, 0.0),
                        help="Its waiting time in s, uniform per seed (seeded by the race seed)")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    seed = args.first_seed
    while len(results) < args.races:
        render = args.no_video_after is None or len(results) < args.no_video_after
        video = out / f"seed{seed}.mp4" if render else None
        hold = None
        if args.hold_drone is not None:
            low, high = args.hold_range
            hold = (args.hold_drone, float(np.random.default_rng(seed).uniform(low, high)))
        result = race(args.config, args.labels, seed, video, hold=hold)
        seed += 1
        if result is None:
            print(f"seed {seed - 1}: drones start closer than {MIN_START_GAP} m, skipped")
            continue
        results.append(result)
        print(json.dumps(result), flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
