"""Original Crazyflow plus command timing and one learned body-wrench correction."""

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
from crazyflow.sim.pipeline import insert_fn_after, insert_fn_before
from crazyflow.utils import CORE_NDIM_KEY
from flax.struct import dataclass, field
from jax.scipy.spatial.transform import Rotation

from . import model, rules

PLUGIN = "learned_residual"
HISTORY = 7


@dataclass
class ResidualState:
    """Store independent recurrent memory and command timing per drone."""

    h: object = field(metadata={CORE_NDIM_KEY: 2})
    c: object = field(metadata={CORE_NDIM_KEY: 2})
    residual: object = field(metadata={CORE_NDIM_KEY: 1})
    enabled: object = field(metadata={CORE_NDIM_KEY: 0})
    control_steps: object = field(metadata={CORE_NDIM_KEY: 0})
    gain: object = field(metadata={CORE_NDIM_KEY: 0})
    queue: object = field(metadata={CORE_NDIM_KEY: 2})
    due: object = field(metadata={CORE_NDIM_KEY: 1})
    applied: object = field(metadata={CORE_NDIM_KEY: 1})
    added_force: object = field(metadata={CORE_NDIM_KEY: 1})
    added_torque: object = field(metadata={CORE_NDIM_KEY: 1})


def install(
    sim: Any,
    parameters: Any,
    mean: Any,
    scale: Any,
    network_config: Any,
    inference_delay_ms: Any,
    limits: Any,
    *,
    warmup_steps: int = 20,
) -> Any:
    """Retain every upstream stage, adding/removing a wrench around original integration."""
    if sim.data.core.freq != 500:
        raise ValueError("Residual dynamics requires 500 Hz physics")
    n, d = sim.data.states.pos.shape[:2]
    shape = n, d
    delay_ticks = int(round(inference_delay_ms / 2))

    def expand(sd: Any) -> Any:
        """Attach fixed-shape per-drone residual storage."""
        h, c = model.zeros(shape, network_config)
        p = ResidualState(
            h=h,
            c=c,
            residual=jnp.zeros((*shape, 6)),
            enabled=jnp.ones(shape, bool),
            control_steps=jnp.zeros(shape, jnp.int32),
            gain=jnp.ones(shape),
            queue=jnp.zeros((*shape, 2, 4)),
            due=jnp.full((*shape, 2), -100, jnp.int32),
            applied=jnp.zeros((*shape, 4)),
            added_force=jnp.zeros((*shape, 3)),
            added_torque=jnp.zeros((*shape, 3)),
        )
        return sd.replace(plugins=dict(sd.plugins, **{PLUGIN: p}))

    sim.data, sim.default_data = expand(sim.data), expand(sim.default_data)

    def residual_command_timing(sd: Any) -> Any:
        """Update memory once per policy tick and execute queued commands causally."""
        p, ac = sd.plugins[PLUGIN], sd.controls.attitude
        tick = jnp.broadcast_to(sd.core.steps, shape)
        capture = tick % 10 == 0

        def infer(_: Any) -> Any:
            """Infer once for the whole batch, skipping intermediate physics ticks."""
            x = model.features(
                sd.states.pos, sd.states.quat, sd.states.vel, sd.states.ang_vel, ac.staged_cmd
            )
            memory, correction = model.predict(parameters, mean, scale, x, (p.h, p.c))
            correction = jnp.clip(correction * p.gain[..., None], -limits, limits)
            # Empty recurrent memory has little causal context. Infer normally,
            # but blend in the bounded correction over the first 20 control ticks:
            # step 1 (index 0) uses 0.05, step 20 uses 1.0, then hold at 1.0.
            # This avoids a hard zero-to-full switch; it is not an input delay.
            # Scale AFTER clipping so startup also softens a saturated NN output.
            ramp = jnp.minimum((p.control_steps + 1) / max(warmup_steps, 1), 1.0)
            correction = correction * ramp[..., None]
            active = p.enabled & (ac.staged_cmd[..., 3] > 0)
            correction = jnp.where(active[..., None], correction, 0.0)
            memory = model.select_memory(memory, (p.h, p.c), capture)
            return memory, jnp.where(capture[..., None], correction, p.residual)

        # A select/where around the result alone still computes the network at 500 Hz.
        # One scalar conditional skips the entire batched inference between 50 Hz ticks.
        (h, c), correction = jax.lax.cond(
            jnp.any(capture), infer, lambda _: ((p.h, p.c), p.residual), None
        )
        selector = jax.nn.one_hot((tick // 10) % 2, 2, dtype=bool) & capture[..., None]
        queue = jnp.where(selector[..., None], ac.staged_cmd[..., None, :], p.queue)
        due = jnp.where(
            selector, tick[..., None] + jnp.where(p.enabled, delay_ticks, 0)[..., None], p.due
        )
        eligible = due <= tick[..., None]
        index = jnp.argmax(jnp.where(eligible, due, -100000), -1)
        selected = jnp.take_along_axis(queue, index[..., None, None], -2)[..., 0, :]
        applied = jnp.where(jnp.any(eligible, -1)[..., None], selected, p.applied)
        p = p.replace(
            h=h,
            c=c,
            residual=correction,
            queue=queue,
            due=due,
            applied=applied,
            control_steps=p.control_steps + capture.astype(jnp.int32),
        )
        return sd.replace(
            plugins=dict(sd.plugins, **{PLUGIN: p}),
            controls=sd.controls.replace(attitude=ac.replace(staged_cmd=applied)),
        )

    def add_residual_wrench(sd: Any) -> Any:
        """Convert body acceleration corrections into temporary world-frame wrenches."""
        p = sd.plugins[PLUGIN]
        r = Rotation.from_quat(sd.states.quat)
        force = sd.params.mass * r.apply(p.residual[..., :3])
        torque = r.apply(jnp.einsum("...ij,...j->...i", sd.params.J, p.residual[..., 3:]))
        p = p.replace(added_force=force, added_torque=torque)
        return sd.replace(
            states=sd.states.replace(
                force=sd.states.force + force, torque=sd.states.torque + torque
            ),
            plugins=dict(sd.plugins, **{PLUGIN: p}),
        )

    def remove_residual_wrench(sd: Any) -> Any:
        """Restore upstream external forces after each integration substep."""
        p = sd.plugins[PLUGIN]
        return sd.replace(
            states=sd.states.replace(
                force=sd.states.force - p.added_force, torque=sd.states.torque - p.added_torque
            )
        )

    insert_fn_before(sim.step_pipeline, "attitude_controller", residual_command_timing)
    insert_fn_before(sim.step_pipeline, "integration", add_residual_wrench)
    insert_fn_after(sim.step_pipeline, "integration", remove_residual_wrench)


class ResidualWrapper:
    """Apply plant residuals and separately calibrated policy observations."""

    single = True

    def __init__(self, core: Any, config: Any) -> None:
        """Initialize the component without starting any fitting job."""
        self.config = config
        self.n, self.drones = core.data.sim_data.states.pos.shape[:2]
        self.shape = (self.n,) if self.single else (self.n, self.drones)
        if core.settings.freq != 50:
            raise ValueError("Residual updates require 50 Hz")
        parameters, mean, scale, network, self.checkpoint_metadata = model.load_checkpoint(
            config.resolved_weights(), allow_untrained=config.allow_untrained
        )
        # A learned physical residual must not silently configure policy observations
        # or command latency. IO experiments require explicit wrapper configuration.
        self.config = replace(
            config,
            **{
                name: 0.0
                for name in (
                    "observation_delay_ms",
                    "rate_delay_ms",
                    "rate_filter_tau_ms",
                    "inference_delay_ms",
                )
                if getattr(config, name) is None
            },
        )
        self.delay_ms = self.config.inference_delay_ms
        self.low, self.high = core.data.pos_limit_low, core.data.pos_limit_high
        limits = jnp.array(
            [config.linear_acceleration_limit] * 3 + [config.angular_acceleration_limit] * 3
        )
        core.sim.data = core.data.sim_data
        install(
            core.sim,
            parameters,
            mean,
            scale,
            network,
            self.delay_ms,
            limits,
            warmup_steps=self.config.warmup_steps,
        )
        rules.install(core.sim, self.config)
        core.data = core.data.replace(sim_data=core.sim.data)
        core._reset = core.build_reset_fn()
        core._step = core.build_step_fn()

    def update(self, old: Any, raw: Any, mask: Any, key: Any, *, advance: Any = True) -> Any:
        """Advance observation history or reset only the selected worlds."""
        shape, cfg = self.shape, self.config
        mask = mask if self.single else jnp.broadcast_to(mask[:, None], shape)
        clock = (
            jnp.zeros(shape, jnp.int32) if old is None else old["curriculum_steps"] + int(advance)
        )
        probability = (
            (
                cfg.nominal_final_prob
                + (cfg.nominal_prob - cfg.nominal_final_prob)
                * jnp.maximum(1 - clock / cfg.nominal_decay_steps, 0)
            )
            if cfg.nominal_decay_steps
            else jnp.full(shape, cfg.nominal_prob)
        )
        sampled = jax.random.uniform(jax.random.fold_in(key, 0), shape) >= probability
        enabled = sampled if old is None else jnp.where(mask, sampled, old["enabled"])
        maximum = jnp.array([*(cfg.boundary_margin_xy or (0.0, 0.0)), 0.0])
        margin = jax.random.uniform(jax.random.fold_in(key, 1), (*shape, 3)) * maximum
        if old is not None:
            margin = jnp.where(mask[..., None], margin, old["margin"])
        # One scalar for all six correction components, independent per world /
        # drone. Hold it for the entire episode: resampling every control step
        # would introduce artificial high-frequency dynamics noise.
        gain = jax.random.uniform(
            jax.random.fold_in(key, 2), shape, minval=cfg.gain_range[0], maxval=cfg.gain_range[1]
        )
        if old is not None:
            gain = jnp.where(mask, gain, old["residual_gain"])
        result = dict(
            enabled=enabled,
            curriculum_steps=clock,
            nominal_probability=probability,
            margin=margin,
            reset_mask=mask,
            residual_gain=gain,
            inference_ticks=jnp.full(shape, int(round(self.delay_ms / 2)), jnp.int32),
            tau=jnp.full(shape, cfg.rate_filter_tau_ms / 1000),
        )
        for name in ("pos", "vel", "quat", "ang_vel"):
            value = raw[name]
            history = (
                jnp.repeat(value[..., None, :], HISTORY, -2)
                if old is None
                else old["history_" + name]
            )
            if advance and old is not None:
                history = jnp.concatenate((value[..., None, :], history[..., :-1, :]), -2)
            history = jnp.where(mask[..., None, None], value[..., None, :], history)
            delay = cfg.rate_delay_ms if name == "ang_vel" else cfg.observation_delay_ms
            sample = delay / 20
            lo, fraction = int(sample), sample % 1
            current, prior = history[..., lo, :], history[..., min(lo + 1, HISTORY - 1), :]
            if name == "quat":
                prior = jnp.where(jnp.sum(current * prior, -1, keepdims=True) < 0, -prior, prior)
            observed = current * (1 - fraction) + prior * fraction
            if name == "quat":
                observed /= jnp.maximum(jnp.linalg.norm(observed, axis=-1, keepdims=True), 1e-8)
            if name == "ang_vel":
                previous = value if old is None else old["omega_filtered"]
                alpha = (
                    1.0 if cfg.rate_filter_tau_ms == 0 else -jnp.expm1(-20 / cfg.rate_filter_tau_ms)
                )
                observed = previous + alpha * (observed - previous) if advance else previous
                observed = jnp.where(mask[..., None], value, observed)
                result["omega_filtered"] = result["omega"] = observed
            else:
                result["observed_" + name] = observed
            result["history_" + name] = history
        return result

    def apply(self, data: Any, state: Any) -> Any:
        """Reset selected residual memories without changing upstream plant parameters."""
        p = data.sim_data.plugins[PLUGIN]
        mask = state["reset_mask"][:, None] if self.single else state["reset_mask"]
        enabled = state["enabled"][:, None] if self.single else state["enabled"]

        def reset(value: Any) -> Any:
            """Zero only reset-world storage while preserving every other drone."""
            select = mask.reshape((*mask.shape, *((1,) * (value.ndim - mask.ndim))))
            return jnp.where(select, 0, value)

        p = p.replace(
            h=reset(p.h),
            c=reset(p.c),
            residual=reset(p.residual),
            enabled=enabled,
            control_steps=jnp.where(mask, 0, p.control_steps),
            gain=state["residual_gain"][:, None] if self.single else state["residual_gain"],
            queue=reset(p.queue),
            due=jnp.where(mask[..., None], -100, p.due),
            applied=reset(p.applied),
            added_force=reset(p.added_force),
            added_torque=reset(p.added_torque),
        )
        sd = data.sim_data.replace(plugins=dict(data.sim_data.plugins, **{PLUGIN: p}))
        return data.replace(sim_data=rules.reset(sd, mask, self.config))

    def command(self, command: Any, state: Any) -> Any:
        """Preserve high-level commands for the physics-clock execution queue."""
        return command, state

    def guard(self, data: Any, state: Any) -> Any:
        """Combine boundary margins with actual-pose failures observed at 500 Hz."""
        margin = state["margin"][:, None] if self.single else state["margin"]
        pos = data.sim_data.states.pos
        return jnp.any((pos < self.low + margin) | (pos > self.high - margin), -1) | rules.failed(
            data.sim_data
        )

    def rule_failure(self, data: Any) -> Any:
        """Expose failures before auto-reset so an unsafe last-gate crossing cannot finish."""
        value = rules.failed(data.sim_data)
        return value[:, 0] if self.single else value

    def motor_penalty(self, data: Any) -> Any:
        """Reward cost averaged over four motors and the ten physical substeps."""
        p = data.sim_data.plugins[rules.PLUGIN]
        value = -self.config.motor_penalty * p.motor_cost_sum / jnp.maximum(p.motor_samples, 1)
        return value[:, 0] if self.single else value

    def rule_metrics(self, data: Any) -> Any:
        """Return per-step diagnostics; episode metrics sum them like reward terms."""
        p = data.sim_data.plugins[rules.PLUGIN]
        values = {
            "low_height_failure": p.height_failed.astype(jnp.float32),
            "tilt_failure": p.tilt_failed.astype(jnp.float32),
            "takeoff_failure": p.takeoff_failed.astype(jnp.float32),
            "motor_peak_fraction_sum": p.peak_motor_fraction,
        }
        return {name: value[:, 0] if self.single else value for name, value in values.items()}

    @staticmethod
    def observe(raw: Any, state: Any) -> Any:
        """Expose the separately delayed and filtered policy observation."""
        return dict(
            raw,
            ang_vel=state["omega"],
            **{name: state["observed_" + name] for name in ("pos", "vel", "quat")},
        )
