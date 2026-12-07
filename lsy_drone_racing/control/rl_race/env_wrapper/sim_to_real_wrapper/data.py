"""Whole-flight splits and ordered, masked TBPTT blocks for the residual plant."""

import hashlib
import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation


class ResidualDataset:
    """Load reviewed sequences with flight-disjoint splits."""

    def __init__(self, root: Any, *, require_review: Any = True) -> None:
        """Initialize the component without starting any fitting job."""
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("schema") != "cf2_freeflight_dataset_v1":
            raise ValueError("Unsupported residual dataset schema")
        if require_review and not self.manifest.get("manual_review_complete"):
            raise ValueError("Dataset visual review has not been completed")
        timing = self.manifest.get("command_timing", {})
        if (
            timing.get("command_reference") != "recorded_host_send"
            or timing.get("imposed_post_send_delay_ms") != 0.0
        ):
            raise ValueError(
                "Residual fitting requires host command schedules without a guessed delay"
            )
        self.records = {
            s["segment_id"]: {**r, **s}
            for r in self.manifest["records"]
            if not r["exclusion"]
            for s in r["segments"]
        }
        self.splits = self.manifest["splits"]
        groups = [set(self.splits[name]) for name in ("train", "validation", "test")]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Flight leakage between splits")
        if set.union(*groups) != set(self.records):
            raise ValueError("Dataset split inventory mismatch")
        flights = [{self.records[s]["session_id"] for s in group} for group in groups]
        if any(flights[i] & flights[j] for i in range(3) for j in range(i)):
            raise ValueError("Recovery segments of one flight leaked between splits")

    def load(self, session: Any) -> Any:
        """Read one reviewed sequence and verify its physical and temporal layout."""
        path = self.root / self.records[session]["sequence_file"]
        expected = self.records[session].get("sha256")
        if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Sequence changed after review: {session}")
        with np.load(path, allow_pickle=False) as archive:
            values = {k: archive[k] for k in archive.files}
        n = len(values["time"])
        if n < 2 or not np.allclose(np.diff(values["time"]), 0.02, atol=1e-8):
            raise ValueError("Sequences must have a regular 50 Hz time grid")
        for name, width in (("pos", 3), ("quat", 4), ("vel", 3), ("ang_vel", 3), ("command", 4)):
            if values[name].shape != (n, width) or not np.isfinite(values[name]).all():
                raise ValueError(f"Invalid sequence array {name}")
        if values["command_substeps"].shape != (n - 1, 10, 4):
            raise ValueError("Expected the recorded command schedule at each 2 ms substep")
        if not np.allclose(np.linalg.norm(values["quat"], axis=1), 1, atol=2e-5):
            raise ValueError("Invalid unit quaternions")
        return values

    def normalization(self) -> Any:
        """Compute feature statistics from training flights only."""
        batches = []
        for session in self.splits["train"]:
            a = self.load(session)
            rotation = Rotation.from_quat(a["quat"]).as_matrix()
            velocity = np.einsum("...ji,...j->...i", rotation, a["vel"])
            x = np.concatenate(
                (velocity, a["ang_vel"], rotation.reshape(-1, 9), a["command"], a["pos"][:, 2:3]),
                axis=-1,
            )
            batches.append(x[a["loss_mask"]])
        x = np.concatenate(batches)
        return x.mean(axis=0).astype(np.float32), np.maximum(x.std(axis=0), 0.05).astype(np.float32)

    def batches(
        self,
        split: Any,
        batch_size: Any,
        *,
        seed: Any = 22,
        shuffle: Any = False,
        chunk_steps: Any = 100,
    ) -> Any:
        """Shuffle complete flights only; each yielded batch retains chronological order."""
        sessions = list(self.splits[split])
        if shuffle:
            np.random.default_rng(seed).shuffle(sessions)
        for begin in range(0, len(sessions), batch_size):
            ids = sessions[begin : begin + batch_size]
            arrays = [self.load(session) for session in ids]
            length = max(len(a["time"]) - 1 for a in arrays)
            length = ((length + chunk_steps - 1) // chunk_steps) * chunk_steps
            data = {}
            for name in ("pos", "quat", "vel", "ang_vel", "command"):
                width = arrays[0][name].shape[1]
                data[name] = np.empty((length, len(ids), width), np.float32)
                if name != "command":
                    data["next_" + name] = np.empty_like(data[name])
                for j, a in enumerate(arrays):
                    n = len(a["time"]) - 1
                    data[name][:, j] = a[name][-1]
                    data[name][:n, j] = a[name][:-1]
                    if name != "command":
                        data["next_" + name][:, j] = a[name][-1]
                        data["next_" + name][:n, j] = a[name][1:]
            data["command_substeps"] = np.zeros((length, len(ids), 10, 4), np.float32)
            data["valid"] = np.zeros((length, len(ids)), bool)
            data["loss_mask"] = np.zeros((length, len(ids)), bool)
            data["index"] = np.broadcast_to(np.arange(length)[:, None], (length, len(ids))).copy()
            for j, a in enumerate(arrays):
                n = len(a["time"]) - 1
                data["command_substeps"][:n, j] = a["command_substeps"]
                data["valid"][:n, j] = True
                data["loss_mask"][:n, j] = a["loss_mask"][:-1] & a["loss_mask"][1:]
            yield ids, data


def chunks(batch: Any, length: Any) -> Any:
    """No hidden-state reset at a chunk boundary; callers detach the carried state."""
    for start in range(0, len(batch["valid"]), length):
        yield {name: jnp.asarray(value[start : start + length]) for name, value in batch.items()}
