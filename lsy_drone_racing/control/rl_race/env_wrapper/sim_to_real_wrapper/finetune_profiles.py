"""Independent, sequential PPO comparisons from one frozen source and residual."""

import gc
import hashlib
import json
import math
import shutil
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import SimToRealConfig

DEFAULT_PROFILE = "default"
PROFILE_ORDER = ("aggressive", DEFAULT_PROFILE, "conservative")


def profile_names(value: Any) -> tuple[str, ...]:
    """Select all three in canonical order, or one explicit nonduplicated subset."""
    names = (
        PROFILE_ORDER
        if value == "all"
        else (
            tuple(part.strip() for part in value.split(","))
            if isinstance(value, str)
            else tuple(value)
        )
    )
    if not names or len(set(names)) != len(names) or any(n not in PROFILE_ORDER for n in names):
        raise ValueError(f"profiles must be all or distinct names from {PROFILE_ORDER}")
    return names


def profile_options(base: dict, name: str) -> dict:
    """Change only the requested behavior costs; preserve source discount and body-rate cost."""
    if name not in PROFILE_ORDER:
        raise ValueError(f"Unknown finetune profile: {name}")
    result = dict(base)
    time = float(base["race_time"])
    motor = float(base.get("sim_to_real_motor_penalty", 0.05))
    if not math.isfinite(time) or time < 0 or not math.isfinite(motor) or motor < 0:
        raise ValueError("Reference time penalty and motor penalty must be finite and nonnegative")
    if name == "aggressive":
        result.update(sim_to_real_max_tilt_deg=90.0, sim_to_real_motor_penalty=0.0, race_time=time)
    elif name == DEFAULT_PROFILE:
        result.update(race_time=0.5 * time)
    else:
        result.update(
            sim_to_real_max_tilt_deg=70.0,
            sim_to_real_motor_free_fraction=0.80,
            sim_to_real_motor_penalty=2 * motor,
            race_time=0.0,
        )
    return result


def _sha256(path: Path) -> str:
    """Hash immutable inputs without loading a PPO pickle or enabling a GPU."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict) -> None:
    """Keep the batch plan readable after each completed run or a failure."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_profiles(
    base: dict, train_one: Callable[[dict], str], *, profiles: Any = "all", dry_run: bool = False
) -> str:
    """Run independent variants in order; one selection returns its run, all returns the group."""
    names = profile_names(profiles)
    name = str(base["run_name"])
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("run_name must be a simple folder name")
    group = Path(base["output_root"]).expanduser().resolve() / name
    if group.exists():
        raise FileExistsError(f"Finetune group already exists: {group}; choose a new run_name")
    source = Path(base["start_params"]).expanduser().resolve()
    inputs = {"source_checkpoint": source}
    filenames = {"source_checkpoint": "source_checkpoint.pkl", "residual": "residual_snapshot.npz"}
    if base.get("sim_to_real") == "residual":
        inputs["residual"] = SimToRealConfig(
            "residual", weights_path=base.get("sim_to_real_weights_path")
        ).resolved_weights()
    track_keys = ("track_config", "solo_config", "multi_config")
    track_orders = {}
    for key in track_keys:
        if base.get(key):
            path = Path(base[key]).expanduser().resolve()
            inputs[key] = path
            filenames[key] = f"{key}.toml"
            track_orders[key] = tomllib.loads(path.read_text())["env"]["track"]["gate_order"]
    # Check every input and recipe before writing output or starting the first run.
    records = {}
    for key, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key}: {path}")
        snapshot = group / filenames[key]
        records[key] = dict(original=str(path), snapshot=str(snapshot), sha256=_sha256(path))
    variants = []
    for selected in names:
        options = profile_options(base, selected)
        SimToRealConfig(
            options["sim_to_real"],
            min_height_m=options.get("sim_to_real_min_height_m", 0.1),
            max_tilt_deg=options.get("sim_to_real_max_tilt_deg", 80),
            takeoff_grace_s=options.get("sim_to_real_takeoff_grace_s", 1),
            motor_free_fraction=options.get("sim_to_real_motor_free_fraction", 0.8),
            motor_penalty=options.get("sim_to_real_motor_penalty", 0.05),
            warmup_steps=options.get("sim_to_real_warmup_steps", 20),
            gain_range=(
                options.get("sim_to_real_gain_min", 0.9),
                options.get("sim_to_real_gain_max", 1.1),
            ),
            start_xy_half_width_m=options.get("sim_to_real_start_xy_half_width_m", 0.13),
        )
        child_name = f"{name}_{selected}"
        options.update(
            output_root=str(group),
            run_name=child_name,
            start_params=records["source_checkpoint"]["snapshot"],
        )
        if "residual" in records:
            options["sim_to_real_weights_path"] = records["residual"]["snapshot"]
        for key in track_keys:
            if key in records:
                options[key] = records[key]["snapshot"]
        variants.append(
            dict(
                profile=selected,
                output_dir=str(group / child_name),
                status="pending",
                options=options,
            )
        )
    plan = dict(
        default_profile=DEFAULT_PROFILE,
        order=list(names),
        status="planned",
        reference_time_penalty=base["race_time"],
        discounting=base.get("discounting"),
        race_ang_vel=base.get("race_ang_vel"),
        inputs=records,
        track_gate_orders=track_orders,
        runs=variants,
    )
    if dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
        return str(group)
    group.mkdir(parents=True, exist_ok=False)
    manifest = group / "profiles.json"
    _write(manifest, plan)
    try:
        for key, path in inputs.items():
            shutil.copy2(path, records[key]["snapshot"])
            if _sha256(Path(records[key]["snapshot"])) != records[key]["sha256"]:
                raise RuntimeError(f"{key} changed while copying; no training was started")
    except BaseException as exc:
        plan.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        _write(manifest, plan)
        raise
    plan["status"] = "running"
    _write(manifest, plan)
    for entry in variants:
        entry["status"] = "running"
        _write(manifest, plan)
        print(f"Fine-tune profile {entry['profile']}: {entry['output_dir']}", flush=True)
        try:
            result = Path(train_one(dict(entry["options"]))).resolve()
            if result != Path(entry["output_dir"]):
                raise RuntimeError(f"Trainer returned an unexpected output directory: {result}")
            entry["status"] = "complete"
        except BaseException as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            plan["status"] = "failed"
            _write(manifest, plan)
            raise
        finally:
            # Each PPO run owns its optimizer, environments and compiled closures.
            # Drop compilation caches between variants to avoid retaining all three on GPU.
            if "jax" in sys.modules:
                sys.modules["jax"].clear_caches()
            gc.collect()
        _write(manifest, plan)
    plan["status"] = "complete"
    _write(manifest, plan)
    return str(group) if len(variants) > 1 else variants[0]["output_dir"]
