"""Real-drone thrust in the simulator: firmware motor chain, pack gain and battery.

Replaces the crazyflow Mellinger ``attitude_controller`` stage with one that, instead of
clipping each motor PWM to [7000, 65535] and mapping it linearly to force, runs the
Crazyflie 2.1 Brushless firmware chain identified in
``lsy_drone_racing/analysis/results/thrust_id`` (see ``lsy_drone_racing/analysis/firmware.py``):

1. Legacy mixing of the collective command and the attitude torques (unchanged Mellinger).
2. Battery compensation (inversion of the firmware's cubic motor model) at the loaded voltage.
3. Collective cap: if a motor exceeds 65535, the excess is subtracted from all four (attitude
   kept, collective lost); then the idle floor.
4. Motor voltage = PWM ratio x loaded voltage -> thrust of the firmware's model x ``gain``.

Per world and episode: ``gain`` (real / firmware-model specific thrust, battery-pack dependent,
0.88-0.98 measured), rest voltage and sag. Loaded voltage
``V = V_rest - sag * mean(u^1.5)``, solved with one fixed-point iteration.

The parameters live in ``State.info["thrust_curve"]`` and are written into the sim data before
every step (crazyflow treats them as unbatched, so its reset leaves them alone).

Note: the next stage (``force_torque_controller``) still clips each motor to the sim's 0.2 N.
The firmware model allows up to 0.233 N per motor at 3.4 V loaded; with gains <= 1 this clips
at most ~3 % at high voltage and full command.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import array_api_extra as xpx
import jax
import jax.numpy as jnp
from crazyflow.control.core import controllable
from crazyflow.control.mellinger.control import force_torque_pwms2pwms
from crazyflow.control.transform import force2pwm
from crazyflow.sim.pipeline import replace_fn
from crazyflow.utils import leaf_replace
from scipy.spatial.transform import Rotation as R  # as in crazyflow (array API on jax)

from lsy_drone_racing.analysis import firmware as fw

if TYPE_CHECKING:
    from jax import Array

KEYS = ("tc_gain", "tc_v_rest", "tc_sag")
V_NORM_CENTER, V_NORM_SCALE = 3.85, 0.25  # observation normalisation of the rest voltage


@dataclass(frozen=True)
class ThrustCurveConfig:
    """Per-episode ranges (uniform) of the real-thrust model; disabled = sim unchanged."""

    enabled: bool = False
    gain: tuple[float, float] = (0.85, 1.0)
    v_rest: tuple[float, float] = (3.6, 4.1)
    sag: tuple[float, float] = (0.6, 0.9)
    obs_noise_v: float = 0.02  # std of the rest-voltage reading the policy sees (one per episode)


def install(core: Any) -> None:
    """Swap the attitude stage of a ``race_core`` env and add the parameter keys to its data."""
    sim = core.sim
    if "attitude_controller" not in sim.step_pipeline:
        raise ValueError("Thrust curve needs attitude control with first-principles dynamics")
    replace_fn(sim.step_pipeline, firmware_attitude2force_torque, "attitude_controller")

    def add_keys(sim_data: Any) -> Any:
        attitude = sim_data.controls.attitude
        shape = sim_data.states.pos.shape[:2]  # (n_worlds, n_drones)
        nominal = {"tc_gain": 1.0, "tc_v_rest": 4.2, "tc_sag": 0.0}
        params = dict(attitude.params, **{k: jnp.full(shape, v) for k, v in nominal.items()})
        return sim_data.replace(
            controls=sim_data.controls.replace(attitude=attitude.replace(params=params))
        )

    core.data = core.data.replace(sim_data=add_keys(core.data.sim_data))
    sim.default_data = add_keys(sim.default_data)
    sim.data = add_keys(sim.data)
    core._reset = core.build_reset_fn()


def sample(
    key: Array, n: int, cfg: ThrustCurveConfig, n_drones: int | None = None
) -> dict[str, Array]:
    """Draw per-world parameters (n,) and the noisy rest-voltage reading.

    With ``n_drones`` every drone gets its own pack: the arrays then have shape (n, n_drones).
    """
    k = jax.random.split(key, 4)
    shape = (n,) if n_drones is None else (n, n_drones)

    def uniform(key: Array, bounds: tuple[float, float]) -> Array:
        return jax.random.uniform(key, shape, minval=bounds[0], maxval=bounds[1])

    v_rest = uniform(k[1], cfg.v_rest)
    return {
        "tc_gain": uniform(k[0], cfg.gain),
        "tc_v_rest": v_rest,
        "tc_sag": uniform(k[2], cfg.sag),
        "v_measured": v_rest + cfg.obs_noise_v * jax.random.normal(k[3], shape),
    }


def resample(old: dict[str, Array], new: dict[str, Array], mask: Array) -> dict[str, Array]:
    """Keep ``old`` parameters except in the worlds flagged by ``mask`` (n,)."""
    return {
        k: jnp.where(mask.reshape(mask.shape + (1,) * (old[k].ndim - 1)), new[k], old[k])
        for k in old
    }


def inject(data: Any, values: dict[str, Array]) -> Any:
    """Write per-world (n,) or per-drone (n, n_drones) parameters into the attitude params."""
    sim_data = data.sim_data
    attitude = sim_data.controls.attitude
    n_drones = sim_data.states.pos.shape[1]
    params = dict(attitude.params)
    for key in KEYS:
        value = values[key] if values[key].ndim == 2 else values[key][:, None]
        params[key] = jnp.broadcast_to(value, (value.shape[0], n_drones))
    attitude = attitude.replace(params=params)
    return data.replace(
        sim_data=sim_data.replace(controls=sim_data.controls.replace(attitude=attitude))
    )


def battery_feature(values: dict[str, Array]) -> Array:
    """(n, 1) normalised rest-voltage reading for the observation."""
    return ((values["v_measured"] - V_NORM_CENTER) / V_NORM_SCALE)[:, None]


def motor_forces(mixed_pwm: Array, gain: Array, v_rest: Array, sag: Array) -> tuple[Array, Array]:
    """Real motor forces (N) for mixed motor commands (..., 4); also returns loaded voltage.

    ``gain``, ``v_rest`` and ``sag`` have the shape of ``mixed_pwm`` without the motor axis.
    """
    volt = v_rest
    for _ in range(2):  # V_rest -> loaded voltage -> refined loaded voltage
        capped = fw.cap(fw.compensate(mixed_pwm, volt[..., None], xp=jnp), xp=jnp)
        load = jnp.mean((capped / fw.PWM_MAX) ** 1.5, axis=-1)
        volt = v_rest - sag * load
    capped = fw.cap(fw.compensate(mixed_pwm, volt[..., None], xp=jnp), xp=jnp)
    thrust = fw.motor_thrust(capped / fw.PWM_MAX * volt[..., None], xp=jnp)
    return gain[..., None] * jnp.maximum(thrust, 0.0), volt


def _firmware_attitude2force_torque(
    quat: Array,
    ang_vel: Array,
    rpy_des: Array,
    ang_vel_des: Array,
    force_des: Array,
    prev_ang_vel: Array,
    prev_ang_vel_des: Array,
    r_int_error: Array,
    ctrl_freq: int,
    *,
    kR: Array,  # noqa: N803 (crazyflow parameter names)
    kw: Array,
    ki_m: Array,
    kd_omega: Array,
    int_err_max: Array,
    torque_pwm_max: Array,
    thrust_max: float,
    pwm_min: float,
    pwm_max: float,
    L: float,  # noqa: N803
    thrust2torque: float,
    mixing_matrix: Array,
    tc_gain: Array,
    tc_v_rest: Array,
    tc_sag: Array,
) -> tuple[Array, Array, Array]:
    """Mellinger attitude control as in crazyflow, followed by the firmware motor chain.

    Everything up to the mixed motor PWMs is copied from crazyflow's ``_attitude2force_torque``
    (crazyflow/control/mellinger/control.py); only the per-motor clip and the linear PWM->force
    map are replaced by ``motor_forces``.
    """
    dt = 1 / ctrl_freq
    rot = R.from_quat(quat)
    rot_des = R.from_euler("xyz", rpy_des, degrees=False)
    r_delta = (rot_des.inv() * rot).as_matrix()
    e_rm = r_delta - r_delta.mT
    e_r = jnp.stack((e_rm[..., 2, 1], e_rm[..., 0, 2], e_rm[..., 1, 0]), axis=-1)
    e_w = ang_vel_des - ang_vel
    prev_ang_vel = jnp.zeros_like(ang_vel) if prev_ang_vel is None else prev_ang_vel
    ang_vel_d_err = ((ang_vel_des - prev_ang_vel_des) - (ang_vel - prev_ang_vel)) / dt
    ang_vel_d_err = xpx.at(ang_vel_d_err)[..., 2].set(0)
    r_int_error = jnp.zeros_like(ang_vel) if r_int_error is None else r_int_error
    r_int_error = jnp.clip(r_int_error - e_r * dt, -int_err_max, int_err_max)
    torque_pwm = -kR * e_r + kw * e_w + ki_m * r_int_error + kd_omega * ang_vel_d_err
    torque_pwm = jnp.clip(torque_pwm, -torque_pwm_max, torque_pwm_max)
    torque_pwm = jnp.where((force_des > 0)[..., None], torque_pwm, 0.0)
    force_des_pwm = force2pwm(force_des / 4, thrust_max, pwm_max)
    mixed = force_torque_pwms2pwms(force_des_pwm, torque_pwm, mixing_matrix)

    forces, _ = motor_forces(mixed, tc_gain, tc_v_rest, tc_sag)
    forces = jnp.where((force_des > 0)[..., None], forces, 0.0)  # motors off without thrust

    torque = (mixing_matrix @ forces[..., None])[..., 0] * jnp.stack([L, L, thrust2torque])
    return jnp.sum(forces, axis=-1)[..., None], torque, r_int_error


def firmware_attitude2force_torque(data: Any) -> Any:
    """Pipeline stage replacing crazyflow's ``control_attitude2force_torque``."""
    states = data.states
    attitude_ctrl = data.controls.attitude
    mask = controllable(data.core.steps, data.core.freq, attitude_ctrl.steps, attitude_ctrl.freq)
    prev_ang_vel_des = attitude_ctrl.ang_vel_des
    attitude_ctrl = leaf_replace(
        attitude_ctrl,
        mask,
        cmd=attitude_ctrl.staged_cmd,
        ang_vel_des=attitude_ctrl.staged_ang_vel_des,
    )
    force, torque, r_int_error = _firmware_attitude2force_torque(
        states.quat,
        states.ang_vel,
        attitude_ctrl.cmd[..., :3],
        attitude_ctrl.ang_vel_des,
        attitude_ctrl.cmd[..., 3],
        attitude_ctrl.prev_ang_vel,
        prev_ang_vel_des,
        attitude_ctrl.r_int_error,
        attitude_ctrl.freq,
        **attitude_ctrl.params,
    )
    attitude_ctrl = leaf_replace(
        attitude_ctrl,
        mask,
        r_int_error=r_int_error,
        prev_ang_vel=states.ang_vel,
        steps=data.core.steps,
    )
    ft_ctrl = leaf_replace(
        data.controls.force_torque, mask, staged_cmd=jnp.concat([force, torque], axis=-1)
    )
    return data.replace(
        states=states, controls=data.controls.replace(attitude=attitude_ctrl, force_torque=ft_ctrl)
    )
