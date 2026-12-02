"""Nominal curriculum and episode boundaries for the current hardware model."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .config import SimToRealConfig
from .plant import RealisticPlant


class SimToReal:
    """Keep hardware parameters fixed per episode and sensor state local to each drone."""

    def __init__(self, core: Any, config: SimToRealConfig) -> None:
        """Install the per-drone actuator and sensor model."""
        self.config = config
        self.n, self.drones = core.data.sim_data.states.pos.shape[:2]
        if core.settings.freq != 50:
            raise ValueError("Sim-to-real currently requires a 50 Hz policy")
        rotor_base = core.data.sim_data.params.rotor_dyn_coef

        def expand(data: Any) -> Any:
            ft = data.controls.force_torque
            params = dict(ft.params, thrust_max=jnp.full((self.n, self.drones, 1), 0.2))
            return data.replace(
                params=data.params.replace(
                    rotor_dyn_coef=jnp.broadcast_to(
                        rotor_base, (self.n, self.drones, *rotor_base.shape)
                    )
                ),
                controls=data.controls.replace(force_torque=ft.replace(params=params)),
            )

        core.data = core.data.replace(sim_data=expand(core.data.sim_data))
        core.sim.default_data = expand(core.sim.default_data)
        self._plant = RealisticPlant(
            core,
            single=False,
            recurrent=True,
            inference_delay_ms=config.inference_delay_ms,
            boundary_margin_xy=config.boundary_margin_xy,
        )
        core._step = core.build_step_fn()

    def update(
        self, old: dict | None, raw: dict, mask: Array, key: Array, *, advance: bool = True
    ) -> dict:
        """Advance once per policy step; only reset worlds draw new episode parameters."""
        shape = (self.n, self.drones)
        clock = (
            jnp.zeros(shape, jnp.int32) if old is None else old["curriculum_steps"] + int(advance)
        )
        decay = self.config.nominal_decay_steps
        probability = (
            self.config.nominal_final_prob
            + (self.config.nominal_prob - self.config.nominal_final_prob)
            * jnp.maximum(1.0 - clock / decay, 0.0)
            if decay
            else jnp.full(shape, self.config.nominal_prob)
        )
        state = dict(
            enabled=jax.random.uniform(jax.random.fold_in(key, 0), shape) >= probability,
            curriculum_steps=clock,
            nominal_probability=probability,
        )
        return self._plant.update(state, old, raw, mask, key, advance=advance)

    def apply(self, data: Any, state: dict) -> Any:
        """Apply this episode's physical parameters."""
        return self._plant.apply(data, state)

    def command(self, command: Array, state: dict) -> tuple[Array, dict]:
        """Leave policy commands intact; the plant delays execution at 500 Hz."""
        return command, state

    def guard(self, data: Any, state: dict) -> Array:
        """Detect ground crashes and training boundary violations."""
        return self._plant.guard(data, state)

    @staticmethod
    def observe(raw: dict, state: dict) -> dict:
        """Return the delayed and filtered sensor observation."""
        return dict(
            raw,
            ang_vel=state["omega"],
            **{name: state["observed_" + name] for name in ("pos", "vel", "quat")},
        )
