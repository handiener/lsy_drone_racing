"""Episode sampling and observation history for this training stack."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .config import SimToRealConfig

HISTORY = 4  # current and 20/40/60 ms history at 50 Hz


class SimToReal:
    """Install physical limits and independent observation histories for every drone."""

    def __init__(self, core: Any, config: SimToRealConfig) -> None:
        """Prepare stable parameter shapes and rebuild only this environment’s pipeline."""
        from crazyflow.control.transform import motor_force2rotor_vel
        from crazyflow.sim.pipeline import insert_fn_after

        self.config = config
        self.n, self.drones = core.data.sim_data.states.pos.shape[:2]
        if core.settings.freq != 50:
            raise ValueError("Sim-to-real history currently requires a 50 Hz policy")
        self.rotor_base = core.data.sim_data.params.rotor_dyn_coef

        # Give the parameters stable per-world shapes before compiling resets/steps.
        def expand(data: Any) -> Any:
            ft = data.controls.force_torque
            params = dict(ft.params)
            params["thrust_max"] = jnp.full((self.n, self.drones, 1), 0.2, jnp.float32)
            return data.replace(
                params=data.params.replace(
                    rotor_dyn_coef=jnp.broadcast_to(
                        self.rotor_base, (self.n, self.drones, *self.rotor_base.shape)
                    )
                ),
                controls=data.controls.replace(force_torque=ft.replace(params=params)),
            )

        core.data = core.data.replace(sim_data=expand(core.data.sim_data))
        core.sim.default_data = expand(core.sim.default_data)

        def achievable_rpm(data: Any) -> Any:
            maximum = motor_force2rotor_vel(
                data.controls.force_torque.params["thrust_max"], data.params.rpm2thrust
            )
            return data.replace(
                controls=data.controls.replace(
                    rotor_vel=jnp.minimum(data.controls.rotor_vel, maximum)
                )
            )

        insert_fn_after(core.sim.step_pipeline, "force_torque_controller", achievable_rpm)
        self._plant = None
        if config.preset == "realistic_mix":
            from .plant import RealisticPlant

            self._plant = RealisticPlant(
                core,
                single=False,
                recurrent=True,
                inference_delay_ms=config.inference_delay_ms,
                hardware_prior=config.hardware_prior,
                boundary_margin_xy=config.boundary_margin_xy,
            )
        core._reset = core.build_reset_fn()
        core._step = core.build_step_fn()

    def update(
        self,
        old: dict[str, Array] | None,
        raw: dict[str, Array],
        mask: Array,
        key: Array,
        *,
        advance: bool = True,
    ) -> dict[str, Array]:
        """Advance history and resample only reset worlds.

        Use ``advance=False`` after auto-reset: active worlds retain the terminal
        history already advanced for this physics step; reset worlds start fresh.
        """
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        shape = (self.n, self.drones)
        mask = jnp.broadcast_to(mask[:, None], shape)
        clock = (
            jnp.zeros(shape, jnp.int32)
            if old is None
            else old.get("curriculum_steps", jnp.zeros(shape, jnp.int32)) + int(advance)
        )
        decay = self.config.nominal_decay_steps
        probability = (
            self.config.nominal_final_prob
            + (self.config.nominal_prob - self.config.nominal_final_prob)
            * jnp.maximum(1.0 - clock / decay, 0.0)
            if decay
            else jnp.full(shape, self.config.nominal_prob)
        )
        nominal = jax.random.uniform(k1, shape) < probability
        if self.config.preset == "reference":
            rate, cap, delay, tau = (
                jnp.full(shape, 0.8),
                jnp.full(shape, 0.70),
                jnp.full(shape, 2, jnp.int32),
                jnp.zeros(shape),
            )
        else:
            # Sample bounded uncertainty around the reference stress profile.
            # Fixed within an episode: coherent plant uncertainty, not white noise.
            rate = jax.random.uniform(k2, shape, minval=0.75, maxval=0.90)
            cap = jax.random.uniform(k3, shape, minval=0.68, maxval=0.74)
            delay = jax.random.randint(k4, shape, 1, HISTORY)
            tau = jnp.zeros(shape)
            # Choose pure age or smoothing; do not stack both worst cases.
            smooth = jax.random.bernoulli(jax.random.fold_in(k5, 1), 0.5, shape)
            delay = jnp.where(smooth, 0, delay)
            tau = jnp.where(smooth, jax.random.uniform(k5, shape, minval=0.02, maxval=0.06), 0.0)
        sampled = dict(
            rate=jnp.where(nominal, 1.0, rate),
            cap=jnp.where(nominal, 0.8, cap),
            delay=jnp.where(nominal, 0, delay),
            tau=jnp.where(nominal, 0.0, tau),
        )
        if old is None:
            values = sampled
            history = jnp.repeat(raw["ang_vel"][:, :, None], HISTORY, axis=2)
            omega = raw["ang_vel"]
        else:
            values = {k: jnp.where(mask, v, old[k]) for k, v in sampled.items()}
            history = (
                jnp.concatenate((raw["ang_vel"][:, :, None], old["history"][:, :, :-1]), axis=2)
                if advance
                else old["history"]
            )
            history = jnp.where(mask[:, :, None, None], raw["ang_vel"][:, :, None], history)
            delayed = jnp.take_along_axis(history, values["delay"][:, :, None, None], axis=2)[
                :, :, 0
            ]
            alpha = -jnp.expm1(-0.02 / jnp.maximum(values["tau"], 1e-8))
            omega = jnp.where(
                values["tau"][:, :, None] > 0,
                old.get("omega_filtered", old["omega"])
                + alpha[:, :, None] * (delayed - old.get("omega_filtered", old["omega"])),
                delayed,
            )
            if not advance:
                omega = old["omega"]
            omega = jnp.where(mask[:, :, None], raw["ang_vel"], omega)
        state = dict(
            **values,
            history=history,
            omega=omega,
            curriculum_steps=clock,
            nominal_probability=probability,
        )
        if getattr(self, "_plant", None) is not None:
            state = self._plant.update(state, old, raw, mask[:, 0], key, advance=advance)
        return state

    def apply(self, data: Any, state: dict[str, Array]) -> Any:
        """Set absolute physical parameters, never compound a previous multiplier."""
        sd = data.sim_data
        ft = sd.controls.force_torque
        params = dict(ft.params)
        params["thrust_max"] = state["cap"][:, :, None] / 4
        data = data.replace(
            sim_data=sd.replace(
                params=sd.params.replace(
                    rotor_dyn_coef=self.rotor_base * state["rate"][:, :, None, None]
                ),
                controls=sd.controls.replace(force_torque=ft.replace(params=params)),
            )
        )

        if getattr(self, "_plant", None) is not None:
            data = self._plant.apply(data, state)
        return data

    def command(self, command: Array, state: dict[str, Array]) -> tuple[Array, dict]:
        """Apply optional command age; legacy profiles pass commands through."""
        if getattr(self, "_plant", None) is None:
            return command, state
        return self._plant.command(command, state)

    def guard(self, data: Any, state: dict) -> Array:
        """Apply an optional feasible XY training margin while retaining the track geometry."""
        if getattr(self, "_plant", None) is not None and hasattr(self._plant, "guard"):
            return self._plant.guard(data, state)
        return jnp.zeros_like(data.disabled_drones)

    @staticmethod
    def observe(raw: dict[str, Array], state: dict[str, Array]) -> dict[str, Array]:
        """Expose perturbed rate to the policy while leaving true simulator state untouched."""
        fields = dict(ang_vel=state["omega"])
        for name in ("pos", "vel", "quat"):
            if "observed_" + name in state:
                fields[name] = state["observed_" + name]
        return dict(raw, **fields)
