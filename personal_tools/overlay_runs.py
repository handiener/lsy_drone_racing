"""Overlay several recorded single-drone runs (``record_run.py`` outputs) in one video.

The runs must share the track instance (same seed): gates and obstacles come from the first run.
Each drone is drawn in its own colour with a one-second trail; a drone that crashed disappears,
one that finished stays where it finished. Two views side by side: chase camera and top view.

    python personal_tools/overlay_runs.py --runs RUN_A RUN_B RUN_C --labels A B C --output out.mp4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from personal_tools._run_io import VideoWriter, load_model, load_trajectory  # noqa: E402
from personal_tools.replay_run import restore_state  # noqa: E402

COLORS = [(0.93, 0.33, 0.23), (0.25, 0.55, 0.95), (0.25, 0.8, 0.35), (0.95, 0.75, 0.2)]


def _drone_bodies(model: mujoco.MjModel, root: int) -> set[int]:
    """The drone body and all bodies below it."""
    bodies = {root}
    for b in range(model.nbody):
        p = b
        while p > 0:
            if p == root:
                bodies.add(b)
                break
            p = model.body_parentid[p]
    return bodies


def _add_geom(scene: mujoco.MjvScene, src: mujoco.MjvGeom, pos: np.ndarray, mat: np.ndarray,
              rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, src.type, src.size, pos, mat.ravel(), rgba)
    g.dataid = src.dataid
    g.matid = -1
    g.category = src.category
    scene.ngeom += 1


def _sphere(scene: mujoco.MjvScene, pos: np.ndarray, size: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, size), pos, np.eye(3).ravel(), rgba
    )
    scene.ngeom += 1


def _pose(trajectory: dict, i: int, slot: int) -> tuple[np.ndarray, np.ndarray]:
    pos = trajectory["mocap_pos"][i, slot]
    quat = trajectory["mocap_quat"][i, slot]  # MuJoCo order (w, x, y, z)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return pos, mat.reshape(3, 3)


def overlay(runs: list[Path], labels: list[str], output: Path, fps: float = 30.0,
            height: int = 720) -> None:
    """Render the overlay video."""
    loaded = [load_trajectory(Path(r) / "trajectory.npz") for r in runs]
    trajs = [t for t, _ in loaded]
    base, meta = loaded[0]
    model = load_model(base["model_mjb"], meta["mujoco_version"])
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1920)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 1080)
    data = mujoco.MjData(model)
    slot = int(np.asarray(base["drone_mocap_ids"]).ravel()[0])
    drone_body = int(np.nonzero(model.body_mocapid == slot)[0][0])
    bodies = _drone_bodies(model, drone_body)
    width_main, width_top = int(height * 4 / 3), height
    renderer = mujoco.Renderer(model, height, width_main)
    renderer_top = mujoco.Renderer(model, height, width_top)
    cams = []
    views = ((200.0, -28.0, 5.6, (0.0, 0.0, 0.7)), (90.0, -90.0, 7.0, (0.35, 0.0, 0.0)))
    for az, el, dist, look in views:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = look
        cams.append(cam)
    ends = [float(t["time"][-1]) for t in trajs]
    finished = [bool(np.asarray(t["n_gates_passed"]).ravel()[-1] >= t["gate_sequence"].shape[-1])
                for t in trajs]
    n_seq = base["gate_sequence"].shape[-1]
    duration = max(ends)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
        small = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = small = ImageFont.load_default()
    output.unlink(missing_ok=True)  # the writer refuses to overwrite
    with VideoWriter(output, fps, width_main + width_top, height) as writer:
        for frame_t in np.arange(0.0, duration + 1.0 / fps, 1.0 / fps):
            i0 = min(int(round(frame_t * 50)), len(base["time"]) - 1)
            state = {k: base[k][i0] for k in ("qpos", "qvel", "mocap_pos", "mocap_quat")}
            state["mocap_pos"] = state["mocap_pos"].copy()
            state["mocap_quat"] = state["mocap_quat"].copy()
            # Park the recorded drone out of sight in the identity pose: its geoms are the
            # template the drones are drawn from.
            state["mocap_pos"][slot] = (0.0, 0.0, -5.0)
            state["mocap_quat"][slot] = (1.0, 0.0, 0.0, 0.0)
            restore_state(model, data, state, frame_t)
            images = []
            for renderer_, cam in ((renderer, cams[0]), (renderer_top, cams[1])):
                renderer_.update_scene(data, cam)
                scene = renderer_.scene
                # Template geoms of the (hidden) recorded drone, in its hidden pose.
                hidden_pos = np.array([0.0, 0.0, -5.0])
                template = [
                    scene.geoms[g] for g in range(scene.ngeom)
                    if scene.geoms[g].objtype == mujoco.mjtObj.mjOBJ_GEOM
                    and model.geom_bodyid[scene.geoms[g].objid] in bodies
                ]
                for g in template:  # move the template out of sight
                    g.rgba[3] = 0.0
                for k, traj in enumerate(trajs):
                    color = np.array([*COLORS[k % len(COLORS)], 1.0])
                    i = min(int(round(frame_t * 50)), len(traj["time"]) - 1)
                    if frame_t > ends[k] and not finished[k]:
                        continue  # crashed: gone
                    pos, mat = _pose(traj, i, slot)
                    if pos[2] < -0.5:
                        continue
                    for g in template:
                        rel = np.asarray(g.pos) - hidden_pos
                        _add_geom(scene, g, mat @ rel + pos, mat @ np.asarray(g.mat), color)
                    for j in range(max(0, i - 50), i, 3):  # one-second trail
                        p, _ = _pose(traj, j, slot)
                        size = 0.006 + 0.01 * (j - i + 50) / 50  # grows towards the drone
                        _sphere(scene, p, size, color)
                images.append(renderer_.render())
            frame = Image.fromarray(np.concatenate(images, axis=1))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((12, 12, 390, 54 + 34 * len(trajs)), fill=(10, 20, 35))
            draw.text((24, 20), f"t = {frame_t:5.2f} s", font=font, fill=(255, 255, 255))
            for k, traj in enumerate(trajs):
                y = 56 + 34 * k
                i = min(int(round(frame_t * 50)), len(traj["time"]) - 1)
                gates = int(np.asarray(traj["n_gates_passed"]).ravel()[i])
                if frame_t > ends[k]:
                    status = "finished" if finished[k] else "crashed"
                else:
                    status = ""
                rgb = tuple(int(255 * c) for c in COLORS[k % len(COLORS)])
                draw.rectangle((24, y + 4, 42, y + 22), fill=rgb)
                text = f"{labels[k]}  {gates}/{n_seq} gates  {status}"
                draw.text((52, y), text, font=small, fill=(255, 255, 255))
            writer.write(np.asarray(frame))
    print(f"Wrote {output}")


def main() -> None:
    """Parse arguments and render."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    if len(args.runs) != len(args.labels):
        raise SystemExit("One label per run")
    overlay([Path(r) for r in args.runs], args.labels, Path(args.output), args.fps)


if __name__ == "__main__":
    main()
