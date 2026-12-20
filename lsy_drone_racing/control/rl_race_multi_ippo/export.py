"""Copy trained IPPO agents into the frozen opponent pool of ``rl_race_multi``.

    python -m lsy_drone_racing.control.rl_race_multi_ippo.export RUN [--labels 000400,final]

The pool reads the checkpoints as they are and gives them the share ``ippo`` of ``league_mix``.
Of a boomer run only agent 0, the boomer, is copied (share ``boomer``).
Several labels of one run give opponents of different strength (Geles et al., arXiv:2605.22748).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import fire

from . import checkpoint

POOL = Path(__file__).resolve().parents[1] / "rl_race_multi/league_pool/weights/lstm"


def export(
    run_dir: str,
    labels: str | int | tuple = "final",
    agents: int | tuple | None = None,
    destination: str | None = None,
    overwrite: bool = False,
) -> list[str]:
    """Validate and copy ``agent{i}_{label}.pkl`` as ``{run}_agent{i}_{label}.pkl``."""
    run = Path(run_dir).expanduser().resolve()
    boomer = json.loads((run / "settings.json").read_text()).get("boomer") is not None
    target = POOL / ("boomer" if boomer else "ippo")
    target = Path(destination).expanduser().resolve() if destination else target
    if agents is None:
        agents = (0,) if boomer else (0, 1)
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
