"""Collective thrust cap of the real drone in the simulator.

On 1 Dec 2026 the real drone (cf21B_500) delivered only 0.62-0.70 N at full command (0.8 N in
the sim), falling over a flight and a pack, while near hover the thrust matched the command.
This module caps the total rotor thrust per world and episode at ``T_cap`` without changing the
action range (the policy may still command 0.8 N).

It replaces crazyflow's ``force_torque_controller`` stage (``control_force_torque2rotor_vel``):
the four motor forces are computed from the commanded force and torque exactly as crazyflow does,
then limited in one of two ways:

``firmware``
    Like the firmware's ``powerDistributionCap``: if the largest motor force exceeds ``T_cap/4``,
    the excess is subtracted from all four, so the attitude torque is kept and collective thrust
    is lost. Then the forces are clipped to ``[thrust_min, T_cap/4]``.
``clip``
    Each motor is clipped to ``[thrust_min, T_cap/4]``, i.e. crazyflow's clip with a lower
    ceiling. At full command this wipes out the attitude torque.

With ``T_cap = 4 * thrust_max`` (0.8 N) the ``clip`` mode is identical to crazyflow; the
``firmware`` mode differs only where a motor would exceed ``thrust_max``.

The per-world cap lives in ``State.info["thrust_cap"]`` and is written into the force/torque
controller's params before every step (crazyflow treats params as unbatched, so its reset leaves
them alone). Crazyflow's motor dynamics, drag and the attitude stage are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from crazyflow.control.core import controllable
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.sim.pipeline import replace_fn
from crazyflow.utils import leaf_replace

if TYPE_CHECKING:
    from jax import Array

KEY = "cap_total"
MODES = ("firmware", "clip")
STAGE = "force_torque_controller"


@dataclass(frozen=True)
class ThrustCapConfig:
    """Per-episode total thrust cap (N, uniform); disabled = sim unchanged."""

    enabled: bool = False
    cap: tuple[float, float] = (0.62, 0.70)
    mode: str = "firmware"

    def __post_init__(self) -> None:
        """Reject unknown modes and empty or non-positive ranges."""
        if self.mode not in MODES:
            raise ValueError(f"Thrust cap mode must be one of {MODES}, got {self.mode!r}")
        if not 0 < self.cap[0] <= self.cap[1]:
            raise ValueError(f"Thrust cap range must be positive and ordered, got {self.cap}")


def install(core: Any, mode: str) -> None:
    """Swap the force/torque stage of a ``race_core`` env and add the cap key to its data.

    The caller rebuilds the step function (``core.build_step_fn()``) afterwards.
    """
    sim = core.sim
    if STAGE not in sim.step_pipeline:
        raise ValueError("Thrust cap needs a force/torque controller stage in the sim pipeline")
    replace_fn(sim.step_pipeline, make_stage(mode), STAGE)

    def add_key(sim_data: Any) -> Any:
        ft = sim_data.controls.force_torque
        shape = sim_data.states.pos.shape[:2]  # (n_worlds, n_drones)
        nominal = 4.0 * float(ft.params["thrust_max"])  # no cap until values are injected
        params = dict(ft.params, **{KEY: jnp.full(shape, nominal)})
        return sim_data.replace(
            controls=sim_data.controls.replace(force_torque=ft.replace(params=params))
        )

    core.data = core.data.replace(sim_data=add_key(core.data.sim_data))
    sim.default_data = add_key(sim.default_data)
    sim.data = add_key(sim.data)
    sim.build_step_fn()
    core._reset = core.build_reset_fn()


def sample(key: Array, n: int, cfg: ThrustCapConfig) -> dict[str, Array]:
    """Draw per-world caps (n,)."""
    return {KEY: jax.random.uniform(key, (n,), minval=cfg.cap[0], maxval=cfg.cap[1])}


def resample(old: dict[str, Array], new: dict[str, Array], mask: Array) -> dict[str, Array]:
    """Keep ``old`` caps except in the worlds flagged by ``mask``."""
    return {k: jnp.where(mask, new[k], old[k]) for k in old}


def fixed(value: float, n: int) -> dict[str, Array]:
    """The same cap in all ``n`` worlds (for evaluation)."""
    return {KEY: jnp.full((n,), value, jnp.float32)}


def inject(data: Any, values: dict[str, Array]) -> Any:
    """Write the per-world caps into the force/torque controller's params of ``data``."""
    sim_data = data.sim_data
    ft = sim_data.controls.force_torque
    n_drones = sim_data.states.pos.shape[1]
    cap = values[KEY]
    params = dict(ft.params, **{KEY: jnp.broadcast_to(cap[:, None], (cap.shape[0], n_drones))})
    ft = ft.replace(params=params)
    return data.replace(
        sim_data=sim_data.replace(controls=sim_data.controls.replace(force_torque=ft))
    )


def capped_motor_forces(
    force: Array,
    torque: Array,
    cap_total: Array,
    *,
    mode: str,
    thrust_min: float,
    L: float,  # noqa: N803 (crazyflow parameter names)
    thrust2torque: float,
    mixing_matrix: Array,
) -> Array:
    """Motor forces (..., 4) for force (..., 1), torque (..., 3) and total cap (...,).

    The mixing is copied from crazyflow's ``force_torque2rotor_vel``
    (crazyflow/control/mellinger/control.py); only the limit differs.
    """
    torque_forces = (torque * jnp.asarray([1 / L, 1 / L, 1 / thrust2torque])) @ mixing_matrix
    motor_forces = (torque_forces + force) / 4
    motor_max = cap_total[..., None] / 4
    if mode == "firmware":  # powerDistributionCap: shift all motors down by the excess
        excess = jnp.maximum(jnp.max(motor_forces, axis=-1, keepdims=True) - motor_max, 0.0)
        motor_forces = motor_forces - excess
    elif mode != "clip":
        raise ValueError(f"Unknown thrust cap mode {mode!r}")
    idle = jnp.all(force == 0, axis=-1, keepdims=True)
    return jnp.where(idle, 0.0, jnp.clip(motor_forces, thrust_min, motor_max))


def make_stage(mode: str) -> Any:
    """Pipeline stage replacing crazyflow's ``control_force_torque2rotor_vel``."""
    if mode not in MODES:
        raise ValueError(f"Thrust cap mode must be one of {MODES}, got {mode!r}")

    def control_force_torque2rotor_vel_capped(data: Any) -> Any:
        ft_ctrl = data.controls.force_torque
        mask = controllable(data.core.steps, data.core.freq, ft_ctrl.steps, ft_ctrl.freq)
        ft_ctrl = leaf_replace(ft_ctrl, mask, cmd=ft_ctrl.staged_cmd)
        p = ft_ctrl.params
        forces = capped_motor_forces(
            ft_ctrl.cmd[..., [0]],
            ft_ctrl.cmd[..., 1:],
            p[KEY],
            mode=mode,
            thrust_min=p["thrust_min"],
            L=p["L"],
            thrust2torque=p["thrust2torque"],
            mixing_matrix=p["mixing_matrix"],
        )
        rotor_vel = motor_force2rotor_vel(forces, p["rpm2thrust"])
        ft_ctrl = leaf_replace(ft_ctrl, mask, steps=data.core.steps)
        return data.replace(
            controls=data.controls.replace(rotor_vel=rotor_vel, force_torque=ft_ctrl)
        )

    return control_force_torque2rotor_vel_capped
