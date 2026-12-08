"""Linear MPC racer on the PID's path (see ``rl_race/mpc.py``) for the official sim and deploy.

Settings in ``[controller]`` (or the rank's ``[[controller]]`` entry): ``speed`` and any other
``MPCConfig`` field. In multi-drone races it flies ``info["rank"]``'s drone and ignores the others.
"""

from __future__ import annotations

from typing import Any

from lsy_drone_racing.control.pid_race_controller import PIDRaceController
from lsy_drone_racing.control.rl_race import mpc


class MPCRaceController(PIDRaceController):
    """The PID controller's interface with the MPC planner."""

    planner: Any = mpc
    config_class: Any = mpc.MPCConfig
