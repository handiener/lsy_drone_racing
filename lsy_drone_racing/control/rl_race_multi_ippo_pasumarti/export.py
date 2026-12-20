"""Copy trained agents into the Pasumarti opponent pool of ``rl_race_multi``.

    python -m lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.export RUN

The pool reads the checkpoints as they are and gives them the share ``ippo`` of ``league_mix``;
train ``rl_race_multi`` with ``--league_weights`` pointing at ``league_pool_pasumarti/weights``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import fire

from . import checkpoint

POOL = Path(__file__).resolve().parents[1] / "rl_race_multi/league_pool_pasumarti/weights/lstm/ippo"


def export(
    run_dir: str,
    labels: str | int | tuple = "final",
    agents: int | tuple = (0, 1),
    destination: str | None = None,
    overwrite: bool = False,
) -> list[str]:
    """Validate and copy ``agent{i}_{label}.pkl`` as ``{run}_agent{i}_{label}.pkl``."""
    run = Path(run_dir).expanduser().resolve()
    target = Path(destination).expanduser().resolve() if destination else POOL
    if isinstance(labels, str):
        labels = labels.split(",")  # Fire passes "000300,final" as one string.
    labels = labels if isinstance(labels, (tuple, list)) else (labels,)
    agents = agents if isinstance(agents, (tuple, list)) else (agents,)
    # ... and "300" as a number.
    labels = [f"{label:06d}" if isinstance(label, int) else label for label in labels]
    pairs = []
    for label in labels:
        for agent in agents:
            source = run / "checkpoints" / f"agent{agent}_{label}.pkl"
            copy = target / f"{run.name}_{source.name}"
            checkpoint.load(source)
            if copy.exists() and not overwrite:
                raise FileExistsError(copy)
            pairs.append((source, copy))
    target.mkdir(parents=True, exist_ok=True)
    return [str(shutil.copy2(source, copy)) for source, copy in pairs]


if __name__ == "__main__":
    fire.Fire(export)
