"""PPO flight limits and motor effort, independent of residual fitting.

The tilt limit is stored per world: ``cfg.max_tilt_deg`` by default, or the aggressiveness
knob's limit when the solo env passes ``cos_tilt`` to ``reset``.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
from crazyflow.sim.pipeline import insert_fn_after
from crazyflow.sim.sim import rotor_vel_limits
from crazyflow.utils import CORE_NDIM_KEY
from flax.struct import dataclass, field
from jax.scipy.spatial.transform import Rotation

PLUGIN = "residual_ppo_rules"


@dataclass
class RuleState:
    """Keep episode failures and one-control-step motor statistics per drone."""

    airborne: Any = field(metadata={CORE_NDIM_KEY: 0})
    episode_ticks: Any = field(metadata={CORE_NDIM_KEY: 0})
    height_failed: Any = field(metadata={CORE_NDIM_KEY: 0})
    tilt_failed: Any = field(metadata={CORE_NDIM_KEY: 0})
    takeoff_failed: Any = field(metadata={CORE_NDIM_KEY: 0})
    motor_cost_sum: Any = field(metadata={CORE_NDIM_KEY: 0})
    motor_samples: Any = field(metadata={CORE_NDIM_KEY: 0})
    peak_motor_fraction: Any = field(metadata={CORE_NDIM_KEY: 0})
    cos_tilt: Any = field(metadata={CORE_NDIM_KEY: 0})


def initial_state(sd: Any, cfg: Any, cos_tilt: Any = None) -> RuleState:
    """Arm height checks immediately for airborne starts; ground starts get finite grace."""
    z = sd.states.pos[..., 2]
    zeros = jnp.zeros_like(z)
    return RuleState(
        airborne=z >= cfg.min_height_m,
        episode_ticks=jnp.zeros_like(z, dtype=jnp.int32),
        height_failed=jnp.zeros_like(z, dtype=bool),
        tilt_failed=jnp.zeros_like(z, dtype=bool),
        takeoff_failed=jnp.zeros_like(z, dtype=bool),
        motor_cost_sum=zeros,
        motor_samples=jnp.zeros_like(z, dtype=jnp.int32),
        peak_motor_fraction=zeros,
        cos_tilt=jnp.broadcast_to(
            math.cos(math.radians(cfg.max_tilt_deg)) if cos_tilt is None else cos_tilt, z.shape
        ),
    )


def motor_cost(request_rpm: Any, maximum_rpm: float, free_fraction: float) -> Any:
    """Mean squared positive excess per motor; maximum request has unit excess."""
    excess = jax.nn.relu((request_rpm / maximum_rpm - free_fraction) / (1 - free_fraction))
    return jnp.mean(excess**2, axis=-1)


def failed(sd: Any) -> Any:
    """Return latched failures, including excursions recovered within a control step."""
    p = sd.plugins[PLUGIN]
    return p.height_failed | p.tilt_failed | p.takeoff_failed


def reset(sd: Any, mask: Any, cfg: Any, cos_tilt: Any = None) -> Any:
    """Reset only selected worlds after their final official/path start is established.

    A given per-world ``cos_tilt`` applies to every world, so a running episode may change its
    limit without re-arming its other rules; ``None`` keeps the old limits.
    """
    old = sd.plugins[PLUGIN]
    fresh = initial_state(sd, cfg, cos_tilt)
    p = jax.tree.map(lambda o, n: jnp.where(mask, n, o), old, fresh)
    p = p.replace(cos_tilt=old.cos_tilt if cos_tilt is None else fresh.cos_tilt)
    return sd.replace(plugins={**sd.plugins, PLUGIN: p})


def install(sim: Any, cfg: Any) -> None:
    """Observe original physics and final rotor requests without replacing any stage."""
    if sim.data.core.freq != 500:
        raise ValueError("Residual PPO rules require 500 Hz physics")
    _, maximum_rpm = rotor_vel_limits(sim.dynamics, sim.drone)
    takeoff_ticks = math.ceil(cfg.takeoff_grace_s * 500)
    for name in ("data", "default_data"):
        sd = getattr(sim, name)
        setattr(sim, name, sd.replace(plugins={**sd.plugins, PLUGIN: initial_state(sd, cfg)}))

    def check(sd: Any, p: RuleState) -> RuleState:
        """Check actual pose; yaw is unrestricted and motor/nominal selection is irrelevant."""
        z = sd.states.pos[..., 2]
        cosine = jnp.clip(Rotation.from_quat(sd.states.quat).as_matrix()[..., 2, 2], -1, 1)
        airborne = p.airborne | (z >= cfg.min_height_m)
        height_failed = p.height_failed | (p.airborne & (z < cfg.min_height_m))
        takeoff_failed = p.takeoff_failed | (~airborne & (p.episode_ticks >= takeoff_ticks))
        if cfg.min_height_m == 0:
            height_failed, takeoff_failed = p.height_failed, p.takeoff_failed
        return p.replace(
            airborne=airborne,
            height_failed=height_failed,
            takeoff_failed=takeoff_failed,
            tilt_failed=p.tilt_failed | (cosine < p.cos_tilt),
        )

    def record_motor_requests(sd: Any) -> Any:
        """Sample all four clipped requests once per 2 ms; reset sums every 20 ms."""
        p = check(sd, sd.plugins[PLUGIN])
        start = jnp.broadcast_to(sd.core.steps, p.motor_samples.shape) % 10 == 0
        cost = motor_cost(sd.controls.rotor_vel, maximum_rpm, cfg.motor_free_fraction)
        peak = jnp.max(sd.controls.rotor_vel / maximum_rpm, axis=-1)
        p = p.replace(
            motor_cost_sum=jnp.where(start, cost, p.motor_cost_sum + cost),
            motor_samples=jnp.where(start, 1, p.motor_samples + 1),
            peak_motor_fraction=jnp.where(start, peak, jnp.maximum(p.peak_motor_fraction, peak)),
        )
        return sd.replace(plugins={**sd.plugins, PLUGIN: p})

    def check_actual_pose(sd: Any) -> Any:
        """Latch threshold crossings before floor clipping or the next physical substep."""
        p = sd.plugins[PLUGIN]
        p = check(sd, p.replace(episode_ticks=p.episode_ticks + 1))
        return sd.replace(plugins={**sd.plugins, PLUGIN: p})

    insert_fn_after(sim.step_pipeline, "clip_rotor_vel_cmd", record_motor_requests)
    insert_fn_after(sim.step_pipeline, "integration", check_actual_pose)
