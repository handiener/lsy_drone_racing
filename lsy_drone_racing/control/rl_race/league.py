r"""Train two lineages of multi-drone policies against each other in rounds (a small league).

Each lineage runs this driver on its own GPU; both share ``--root`` on the network drive. Round
``k`` of a lineage continues its generation ``k-1`` with ``train_multi`` against a pool of frozen
policies: the rival's generation ``k-1`` (weight 3), its own generation ``k-1`` (weight 2), the
generations ``k-2`` of both (weight 1 each) and the scripted PID and MPC racers (weight 1 each,
so it keeps passing slow drones). A round starts as soon as the rival's previous generation is
exported, so the two lineages advance in lockstep.

After each round lineage ``A`` races its new generation against the rival's in the official
simulator (stats only, in the background); after the last round it records videos of the final
generation against the rival, itself, the start policy, the PID and the MPC.

    python -m lsy_drone_racing.control.rl_race.league --lineage=A --rival=B --seed=1 \
        --root=outputs/league --start_run=outputs/multi_pool3_s1 \
        --start_export=models/multi_pool3_s1
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import fire

RL_DIR = Path(__file__).resolve().parent
REPO = RL_DIR.parents[2]
PID, MPC = "pid:1.6-2.0", "mpc:2.0-2.5"
OFFICIAL_OPPONENTS = {
    "pid": '[[controller]]\nfile = "pid_race_controller.py"\nspeed = 2.0\n',
    "mpc": '[[controller]]\nfile = "mpc_race_controller.py"\nspeed = 2.5\n',
}


def _resolve(path: str, base: Path) -> Path:
    p = Path(path).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def _rl(model_dir: Path) -> str:
    return f'[[controller]]\nfile = "rl_race_controller.py"\nmodel_dir = "{model_dir}"\n'


def race_config(path: Path, controllers: list[str]) -> Path:
    """Official two-drone config: real_track_multi.toml with the given controller entries."""
    track = (REPO / "config" / "real_track_multi.toml").read_text()
    path.write_text("".join(controllers) + track[track.index("[deploy]"):])
    return path


def official_races(config: Path, labels: list[str], out: Path, races: int, videos: int,
                   wait_for: Path | None = None) -> subprocess.Popen:
    """Start ``multi_race_video.py`` (CPU) in the background; optionally wait for an export."""
    wait = f"while [ ! -f '{wait_for}/config.json' ]; do sleep 60; done; " if wait_for else ""
    cmd = (
        f"{wait}cd '{REPO}' && JAX_PLATFORMS=cpu MUJOCO_GL=egl PYTHONPATH='{REPO}' "
        f"timeout 3600 '{sys.executable}' -u personal_tools/multi_race_video.py "
        f"--config '{config}' --labels '{labels[0]}' '{labels[1]}' --races {races} "
        f"--no_video_after {videos} --output '{out}' > '{out}.log' 2>&1"
    )
    return subprocess.Popen(["bash", "-c", cmd])


def run(
    lineage: str,
    rival: str,
    seed: int,
    root: str,
    start_run: str,
    start_export: str,
    rounds: int = 8,
    steps: int = 1_500_000_000,
    num_envs: int = 16384,
    eval_every_steps: int = 200_000_000,
    wandb_project: str | None = "lsy-drone-racing",
    wandb_group: str = "league",
    check_races: int = 10,
    final_races: int = 20,
    final_videos: int = 3,
) -> None:
    """Run all rounds of one lineage."""
    base = Path.cwd()
    root_dir = _resolve(root, base)
    start_dir = _resolve(start_run, base)
    start_model = _resolve(start_export, RL_DIR)
    mine, theirs = root_dir / lineage, root_dir / rival
    mine.mkdir(parents=True, exist_ok=True)

    def run_dir(side: Path, k: int) -> Path:
        return start_dir if k == 0 else side / f"gen{k}"

    def export(side: Path, k: int) -> Path:
        return start_model if k == 0 else side / f"gen{k}" / "exported"

    def log(msg: str) -> None:
        print(f"[league {lineage}] {time.strftime('%H:%M:%S')} {msg}", flush=True)

    checks: list[subprocess.Popen] = []
    for k in range(1, rounds + 1):
        if (export(mine, k) / "config.json").exists():
            log(f"gen{k} already exported, skipping")
            continue
        while not (export(theirs, k - 1) / "config.json").exists():
            if (theirs / "FAILED").exists():
                raise SystemExit(f"lineage {rival} failed; stopping")
            time.sleep(60)
        pool = [(export(theirs, k - 1), 3.0), (export(mine, k - 1), 2.0)]
        if k >= 2:
            older = {export(mine, k - 2), export(theirs, k - 2)}
            pool += [(p, 1.0) for p in sorted(older)]
        opponents = [str(p) for p, _ in pool] + [PID, MPC]
        weights = [w for _, w in pool] + [1.0, 1.0]
        log(f"round {k}: pool {json.dumps(dict(zip(opponents, weights)))}")
        cmd = [
            sys.executable, "-u", "-m", "lsy_drone_racing.control.rl_race.train_multi",
            f"--start_run={run_dir(mine, k - 1)}",
            f"--opponents={json.dumps(opponents)}",
            f"--opponent_weights={json.dumps(weights)}",
            f"--output_root={mine}", f"--run_name=gen{k}", f"--seed={seed * 100 + k}",
            f"--num_envs={num_envs}", f"--steps={steps}",
            f"--eval_every_steps={eval_every_steps}", f"--wandb_group={wandb_group}",
        ]
        if wandb_project:
            cmd.append(f"--wandb_project={wandb_project}")
        if subprocess.run(cmd, cwd=REPO).returncode != 0:
            (mine / "FAILED").write_text(f"round {k}\n")
            raise SystemExit(f"round {k} failed")
        target = export(mine, k)
        subprocess.run(
            [sys.executable, "-m", "lsy_drone_racing.control.rl_race.export",
             f"--run_dir={run_dir(mine, k)}", "--stage=multi", f"--destination={target}"],
            cwd=REPO, check=True,
        )
        log(f"gen{k} exported to {target}")
        if lineage == "A":  # official check of this round, A_k vs B_k, once B_k exists
            checks_dir = root_dir / "official"
            checks_dir.mkdir(exist_ok=True)
            cfg = race_config(checks_dir / f"A{k}_vs_B{k}.toml", [_rl(target), _rl(export(theirs, k))])
            checks.append(official_races(cfg, [f"A gen{k}", f"B gen{k}"],
                                         checks_dir / f"A{k}_vs_B{k}", check_races, 0,
                                         wait_for=export(theirs, k)))

    if lineage != "A":
        return
    final, rival_final = export(mine, rounds), export(theirs, rounds)
    while not (rival_final / "config.json").exists():
        if (theirs / "FAILED").exists():
            raise SystemExit(f"lineage {rival} failed; no final videos")
        time.sleep(60)
    for p in checks:
        p.wait()
    videos = root_dir / "videos"
    videos.mkdir(exist_ok=True)
    matches = {
        "A_vs_B": ([_rl(final), _rl(rival_final)], [f"A gen{rounds}", f"B gen{rounds}"]),
        "A_vs_A": ([_rl(final), _rl(final)], [f"A gen{rounds}", f"A gen{rounds} (copy)"]),
        "A_vs_start": ([_rl(final), _rl(start_model)], [f"A gen{rounds}", "multi_pool3_s1"]),
        "A_vs_pid": ([_rl(final), OFFICIAL_OPPONENTS["pid"]], [f"A gen{rounds}", "PID 2.0 m/s"]),
        "A_vs_mpc": ([_rl(final), OFFICIAL_OPPONENTS["mpc"]], [f"A gen{rounds}", "MPC 2.5 m/s"]),
        "B_vs_pid": ([_rl(rival_final), OFFICIAL_OPPONENTS["pid"]], [f"B gen{rounds}", "PID 2.0 m/s"]),
    }
    for name, (controllers, labels) in matches.items():  # one at a time (parallel runs hung)
        cfg = race_config(videos / f"{name}.toml", controllers)
        official_races(cfg, labels, videos / name, final_races, final_videos).wait()
        log(f"videos {name} done")
    log("league finished")


if __name__ == "__main__":
    fire.Fire(run)
