#!/usr/bin/env python
"""Launch script for the real race with multiple drones.

Usage:

python deploy.py <path/to/controller.py> <path/to/config.toml>

"""

from __future__ import annotations

import logging
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import rclpy

from lsy_drone_racing.utils import load_config, load_controller
from lsy_drone_racing.utils.deploy_recorder import DeploymentRecorder, code_identity, file_identity

if TYPE_CHECKING:
    from multiprocessing.synchronize import Barrier

    from ml_collections import ConfigDict

    from lsy_drone_racing.envs.real_race_env import RealMultiDroneRaceEnv

logger = logging.getLogger(__name__)


def control_loop(
    rank: int,
    config: ConfigDict,
    start_barrier: Barrier,
    record: bool = False,
    onboard_log: bool = False,
    output_dir: str | None = None,
    config_path: str | None = None,
):
    """Run one drone, recording to its own directory when requested."""
    root = Path(__file__).resolve().parents[1]
    config.env.freq = config.env.kwargs[rank]["freq"]
    config.env.sensor_range = config.env.kwargs[rank]["sensor_range"]
    config.env.control_mode = config.env.kwargs[rank]["control_mode"]
    controller_path = root / "lsy_drone_racing/control" / config.controller[rank]["file"]
    recorder = None
    if record:
        metadata = {
            "config": config.to_dict(),
            "rank": rank,
            "drone": dict(config.deploy.drones[rank]),
            "controller_file": file_identity(controller_path),
            "code": code_identity(root),
            "argv": sys.argv,
            "onboard_log": onboard_log,
            "notes": "Full two-drone snapshots; onboard data and raw own-drone mocap are separate.",
        }
        if config_path is not None:
            metadata["config_file"] = file_identity(Path(config_path))
        destination = Path(output_dir) / f"drone_{rank}" if output_dir is not None else None
        recorder = DeploymentRecorder(destination, metadata)
    env: RealMultiDroneRaceEnv | None = None
    node = None
    try:
        rclpy.init()
        node = rclpy.create_node(f"drone{rank}")
        env = gymnasium.make(
            "RealMultiDroneRacing-v0",
            drones=config.deploy.drones,
            rank=rank,
            freq=config.env.freq,
            track=config.env.track,
            randomizations=config.env.randomizations,
            dynamics=config.sim.dynamics,
            sensor_range=config.env.sensor_range,
            control_mode=config.env.control_mode,
            connection=config.deploy.connection,
        )
        if recorder:
            env.unwrapped.drone.record_event = recorder.record
        options = {
            "check_drone_start_pos": config.deploy.check_drone_start_pos,
            "check_race_track": config.deploy.check_race_track,
            "real_track_objects": config.deploy.real_track_objects,
        }
        obs, info = env.reset(options=options)
        next_obs = obs
        if onboard_log:
            if recorder:
                log_path = recorder.output_dir / "onboard.jsonl"
            else:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                log_path = root / "logs/onboard" / f"onboard_{stamp}_rank{rank}.jsonl"
            env.unwrapped.drone.start_onboard_log(log_path)
            if recorder:
                recorder.record("onboard_log_started", path=log_path)
        if recorder:
            recorder.record(
                "reset",
                obs=obs,
                info=info,
                track={
                    "gates_pos": env.unwrapped.gates.pos,
                    "gates_quat": env.unwrapped.gates.quat,
                    "obstacles_pos": env.unwrapped.obstacles.pos,
                },
                drone_parameters=env.unwrapped.drone_parameters,
            )
        controller_cls = load_controller(controller_path)
        controller = controller_cls(obs, info | {"rank": rank}, config)
        if recorder and hasattr(controller, "enable_deployment_recording"):
            recorder.record("policy_metadata", **controller.enable_deployment_recording(obs))
        start_barrier.wait(timeout=10.0)
        start_time = time.perf_counter()
        step = 0
        while rclpy.ok():
            t_loop = time.perf_counter()
            full_obs, info = env.unwrapped.obs(), env.unwrapped.info()
            # RL controllers select their own rank and encode the opponent from
            # the full observation, matching what they received at initialization.
            # Keep rank-local input for legacy single-drone controllers.
            obs = full_obs
            if not getattr(controller, "multi", False):
                obs = {k: v[rank] for k, v in full_obs.items()}
            if recorder:
                connector = env.unwrapped.drone._ros_connector
                name = env.unwrapped.drone_name
                recorder.record(
                    "observation",
                    step=step,
                    obs=obs,
                    full_obs=full_obs,
                    info=info,
                    mocap={"pos": connector.tf_pos[name], "quat": connector.tf_quat[name]},
                )
            inference_start_ns = time.monotonic_ns()
            action = controller.compute_control(obs, info | {"rank": rank})
            inference_end_ns = time.monotonic_ns()
            if recorder:
                recorder.record(
                    "action",
                    step=step,
                    action=action,
                    inference_start_ns=inference_start_ns,
                    inference_end_ns=inference_end_ns,
                )
                if hasattr(controller, "deployment_diagnostics"):
                    recorder.record("policy", step=step, **controller.deployment_diagnostics())
            step_start_ns = time.monotonic_ns()
            next_obs, reward, terminated, truncated, info = env.step(action)
            step_end_ns = time.monotonic_ns()
            if recorder:
                recorder.record(
                    "transition",
                    step=step,
                    next_obs=next_obs,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    step_start_ns=step_start_ns,
                    step_end_ns=step_end_ns,
                )
            controller_finished = controller.step_callback(
                action, next_obs, reward, terminated, truncated, info
            )
            if recorder:
                recorder.record(
                    "loop",
                    step=step,
                    controller_finished=controller_finished,
                    elapsed_s=time.perf_counter() - t_loop,
                    deadline_s=1 / config.env.freq,
                )
            step += 1
            if terminated or truncated:
                break
            if (dt := (time.perf_counter() - t_loop)) < (1 / config.env.freq):
                time.sleep(1 / config.env.freq - dt)
            else:
                exc = dt - 1 / config.env.freq
                node.get_logger().warning(
                    f"Controller {rank} exceeded loop frequency by {exc:.3f}s",
                    throttle_duration_sec=2,
                )
        ep_time = time.perf_counter() - start_time
        finished_track = (next_obs["n_gates_passed"] == next_obs["gate_sequence"].shape[-1])[rank]
        if recorder:
            recorder.record(
                "race_end", flight_time_s=ep_time, finished_track=finished_track, steps=step
            )
        print(f"Track time: {ep_time:.3f}s" if finished_track else "Task not completed")
    except BaseException as exc:
        if recorder:
            recorder.record("exception", type=type(exc).__name__, message=str(exc))
        raise
    finally:
        # Preserve a propagating interrupt until env.close can emergency-stop the drone.
        try:
            if recorder:
                recorder.record("cleanup_start")
            if env is not None:
                env.close()
            if recorder:
                recorder.record("cleanup_end")
        except BaseException as exc:
            if recorder:
                recorder.record("cleanup_exception", type=type(exc).__name__, message=str(exc))
            raise
        finally:
            try:
                if node is not None:
                    node.destroy_node()
            finally:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                finally:
                    if recorder:
                        recorder.close()


def main(
    config: str = "multi_level3.toml",
    log: bool = False,
    record: bool = False,
    onboard_log: bool = False,
    output_dir: str | None = None,
):
    """Deployment script to run the controller on the real drone.

    Args:
        config: Path to the competition configuration. Assumes the file is in `config/`.
        log: Enable both host recording and onboard telemetry for every drone.
        record: Enable host recording, with a separate directory per drone.
        onboard_log: Enable onboard telemetry for every drone.
        output_dir: New recording root; also enables host recording. Must not exist.
    """
    config_path = Path(__file__).resolve().parents[1] / "config" / config
    config = load_config(config_path)
    record = record or log or output_dir is not None
    onboard_log = onboard_log or log
    n_drones = len(config.deploy.drones)
    assert len(config.controller) == n_drones, "Number of drones and controllers must match."
    assert len(config.env.kwargs) == n_drones, "Number of drones and env kwargs must match."
    assert len(config.env.track.drones) == n_drones, "Number of drones and track drones must match."
    n_drones = len(config.controller)
    if record:
        if output_dir is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            output_dir = str(Path("runs") / f"multi_deploy_{stamp}")
        Path(output_dir).mkdir(parents=True, exist_ok=False)
        logger.info("Recording multi deployment to %s", Path(output_dir).resolve())
    ctx = mp.get_context("spawn")
    start_barrier = ctx.Barrier(n_drones)
    drone_processes = [
        ctx.Process(
            target=control_loop,
            args=(i, config, start_barrier, record, onboard_log, output_dir, str(config_path)),
        )
        for i in range(n_drones)
    ]
    for p in drone_processes:
        p.start()

    while any(p.is_alive() for p in drone_processes):
        time.sleep(0.2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logger.setLevel(logging.INFO)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    fire.Fire(main)
