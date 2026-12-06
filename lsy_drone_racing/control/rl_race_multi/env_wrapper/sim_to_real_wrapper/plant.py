"""One combined, firmware-aware plant model; residual uncertainty is sampled per episode."""

from typing import Any

import jax
import jax.numpy as jnp
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.utils import CORE_NDIM_KEY
from flax.struct import dataclass, field
from jax.scipy.spatial.transform import Rotation

from .actuator import firmware_motor_map
from .calibration import MOTOR_VOLTAGE_KNOTS


@dataclass
class HardwareState:
    """Simulation plugin with explicit world axes for reset/sharding."""

    motor_force: Any = field(metadata={CORE_NDIM_KEY: 1})
    motor_pwm: Any = field(metadata={CORE_NDIM_KEY: 1})
    motor_scale: Any = field(metadata={CORE_NDIM_KEY: 1})
    motor_curve: Any = field(metadata={CORE_NDIM_KEY: 1})
    force_drop: Any = field(metadata={CORE_NDIM_KEY: 1})
    voltage: Any = field(metadata={CORE_NDIM_KEY: 1})
    compensation_voltage: Any = field(metadata={CORE_NDIM_KEY: 1})
    v0: Any = field(metadata={CORE_NDIM_KEY: 1})
    resistance: Any = field(metadata={CORE_NDIM_KEY: 1})
    discharge: Any = field(metadata={CORE_NDIM_KEY: 1})
    charge: Any = field(metadata={CORE_NDIM_KEY: 1})
    com: Any = field(metadata={CORE_NDIM_KEY: 1})
    com_turn: Any = field(metadata={CORE_NDIM_KEY: 1})
    gust: Any = field(metadata={CORE_NDIM_KEY: 1})
    torque_gain: Any = field(metadata={CORE_NDIM_KEY: 1})
    torque_noise: Any = field(metadata={CORE_NDIM_KEY: 1})
    torque_noise_target: Any = field(metadata={CORE_NDIM_KEY: 1})
    wake_coefficient: Any = field(metadata={CORE_NDIM_KEY: 1})
    wake: Any = field(metadata={CORE_NDIM_KEY: 1})
    last_force: Any = field(metadata={CORE_NDIM_KEY: 1})
    last_torque: Any = field(metadata={CORE_NDIM_KEY: 1})
    command_queue: Any = field(metadata={CORE_NDIM_KEY: 2})
    command_due: Any = field(metadata={CORE_NDIM_KEY: 1})
    applied: Any = field(metadata={CORE_NDIM_KEY: 1})
    inference_ticks: Any = field(metadata={CORE_NDIM_KEY: 1})
    firmware: Any = field(metadata={CORE_NDIM_KEY: 1})
    controller_bias: Any = field(metadata={CORE_NDIM_KEY: 1})
    turn_bias: Any = field(metadata={CORE_NDIM_KEY: 1})
    gyro_bias: Any = field(metadata={CORE_NDIM_KEY: 1})
    bias_load: Any = field(metadata={CORE_NDIM_KEY: 1})
    floor_z: Any = field(metadata={CORE_NDIM_KEY: 1})
    restitution: Any = field(metadata={CORE_NDIM_KEY: 1})
    friction: Any = field(metadata={CORE_NDIM_KEY: 1})
    floor_hit: Any = field(metadata={CORE_NDIM_KEY: 1})
    floor_since_command: Any = field(metadata={CORE_NDIM_KEY: 1})
    idle_force: Any = field(metadata={CORE_NDIM_KEY: 1})


class RealisticPlant:
    """Install the observed firmware motor mapping before adding small coherent errors."""

    def __init__(
        self,
        core: Any,
        single: bool,
        recurrent: bool = False,
        inference_delay_ms: float | None = None,
        boundary_margin_xy: tuple[float, float] | None = (0.10, 0.08),
    ) -> None:
        """Replace this simulator's attitude/motor stages without modifying Crazyflow files."""
        from crazyflow.sim.pipeline import insert_fn_before

        self.single, self.recurrent = single, recurrent
        self.boundary_margin_xy = boundary_margin_xy
        self.n, self.d = core.data.sim_data.states.pos.shape[:2]
        self.shape = (self.n,) if single else (self.n, self.d)
        self.J = core.sim.default_data.params.J
        self.mass = core.sim.default_data.params.mass
        self.rotor_base = core.sim.default_data.params.rotor_dyn_coef
        self.drag_base = core.sim.default_data.params.drag_matrix
        # A fixed execution age is sufficient here; recurrent memory still advances
        # at 50 Hz. Delays are resolved on the 2 ms physics clock.
        milliseconds = (
            (18.0 if recurrent else 2.0) if inference_delay_ms is None else inference_delay_ms
        )
        if not 0 <= milliseconds <= 26:
            raise ValueError("inference_delay_ms must lie in [0, 26]")
        self.inference_ticks = int(round(milliseconds / 2))
        self.low, self.high = core.data.pos_limit_low, core.data.pos_limit_high
        resets_force = "dynamics" in core.settings.disturbances
        if core.data.sim_data.core.freq != 500:
            raise ValueError("realistic_mix requires 500 Hz physics for substep inference timing")
        self.dt = 1 / core.data.sim_data.core.freq

        def expand(sd: Any) -> Any:
            scalar = jnp.zeros((self.n, self.d, 1))
            vector = jnp.zeros((self.n, self.d, 3))
            plugin = HardwareState(
                motor_force=jnp.zeros((self.n, self.d, 4)),
                motor_pwm=jnp.zeros((self.n, self.d, 4)),
                motor_scale=jnp.ones((self.n, self.d, 4)),
                motor_curve=jnp.zeros((self.n, self.d, len(MOTOR_VOLTAGE_KNOTS))),
                force_drop=scalar + 1,
                voltage=scalar + 4.0,
                compensation_voltage=scalar + 4.0,
                v0=scalar + 4.0,
                resistance=scalar,
                discharge=scalar,
                charge=scalar,
                com=vector,
                com_turn=vector,
                gust=vector,
                torque_gain=vector + 1,
                torque_noise=vector,
                torque_noise_target=vector,
                wake_coefficient=scalar,
                wake=scalar,
                last_force=vector,
                last_torque=vector,
                command_queue=jnp.zeros((self.n, self.d, 2, 4)),
                command_due=jnp.full((self.n, self.d, 2), -100, jnp.int32),
                applied=jnp.zeros((self.n, self.d, 4)),
                inference_ticks=jnp.zeros((self.n, self.d, 1), jnp.int32),
                firmware=scalar,
                controller_bias=vector,
                turn_bias=vector,
                gyro_bias=vector,
                bias_load=scalar,
                floor_z=scalar + 0.05,
                restitution=scalar,
                friction=scalar,
                floor_hit=scalar.astype(bool),
                floor_since_command=scalar.astype(bool),
                idle_force=scalar,
            )
            return sd.replace(plugins=dict(sd.plugins, realistic=plugin))

        core.data = core.data.replace(sim_data=expand(core.data.sim_data))
        core.sim.default_data = expand(core.sim.default_data)
        original_attitude = core.sim.step_pipeline["attitude_controller"]

        def command_timing(sd: Any) -> Any:
            p = sd.plugins["realistic"]
            ac = sd.controls.attitude
            tick = jnp.broadcast_to(sd.core.steps, (self.n, self.d))
            capture = (tick % 10) == 0
            slot = (tick // 10) % 2
            selector = jax.nn.one_hot(slot, 2, dtype=bool) & capture[..., None]
            queue = jnp.where(selector[..., None], ac.staged_cmd[..., None, :], p.command_queue)
            due = jnp.where(selector, tick[..., None] + p.inference_ticks, p.command_due)
            eligible = due <= tick[..., None]
            score = jnp.where(eligible, due, -100000)
            index = jnp.argmax(score, axis=-1)
            chosen = jnp.take_along_axis(queue, index[..., None, None], axis=-2)[..., 0, :]
            applied = jnp.where(jnp.any(eligible, axis=-1)[..., None], chosen, p.applied)
            p = p.replace(command_queue=queue, command_due=due, applied=applied)
            return sd.replace(
                plugins=dict(sd.plugins, realistic=p),
                controls=sd.controls.replace(attitude=ac.replace(staged_cmd=applied)),
            )

        def firmware_attitude(sd: Any) -> Any:
            # Preserve the upstream controller's integral/derivative state and nominal branch.
            updated = original_attitude(sd)
            p = sd.plugins["realistic"]
            s = sd.states
            ac = sd.controls.attitude
            cmd = ac.staged_cmd
            measured_quat = (
                Rotation.from_quat(s.quat)
                * Rotation.from_rotvec(p.controller_bias + p.turn_bias * p.bias_load)
            ).as_quat()
            gyro = s.ang_vel + p.gyro_bias
            rot = Rotation.from_quat(measured_quat)
            desired_matrix = Rotation.from_euler("xyz", cmd[..., :3]).as_matrix()
            matrix = rot.as_matrix()
            delta = jnp.swapaxes(desired_matrix, -1, -2) @ matrix
            skew = delta - jnp.swapaxes(delta, -1, -2)
            eR = jnp.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)
            params = ac.params
            rates = ac.staged_ang_vel_des
            ew = rates - gyro
            derivative = ((rates - ac.ang_vel_des) - (gyro - ac.prev_ang_vel)) * ac.freq
            derivative = derivative.at[..., 2].set(0)
            integral = jnp.clip(
                ac.r_int_error - eR / ac.freq, -params["int_err_max"], params["int_err_max"]
            )
            torque = (
                -params["kR"] * eR
                + params["kw"] * ew
                + params["ki_m"] * integral
                + params["kd_omega"] * derivative
            )
            torque = jnp.clip(torque, -params["torque_pwm_max"], params["torque_pwm_max"])
            torque = jnp.where((cmd[..., 3] > 0)[..., None], torque, 0.0)
            mapped = firmware_motor_map(
                cmd[..., 3] / 0.8 * 65535.0,
                torque,
                p.voltage[..., 0],
                compensation_voltage=p.compensation_voltage[..., 0],
                motor_curve=p.motor_curve,
            )
            force = jnp.maximum(mapped["motor_force"], p.idle_force)
            force = force * p.motor_scale * p.force_drop
            p = p.replace(motor_force=force, motor_pwm=mapped["motor_pwm"])
            actual_ctrl = updated.controls.attitude
            actual_ctrl = actual_ctrl.replace(
                r_int_error=jnp.where(p.firmware > 0, integral, actual_ctrl.r_int_error),
                prev_ang_vel=jnp.where(p.firmware > 0, gyro, actual_ctrl.prev_ang_vel),
            )
            return updated.replace(
                plugins=dict(updated.plugins, realistic=p),
                controls=updated.controls.replace(attitude=actual_ctrl),
            )

        original_clip = core.sim.step_pipeline["clip_rotor_vel_cmd"]

        def actual_rpm(sd: Any) -> Any:
            sd = original_clip(sd)
            p = sd.plugins["realistic"]
            actual = motor_force2rotor_vel(jnp.maximum(p.motor_force, 0.0), sd.params.rpm2thrust)
            rpm = jnp.where(p.firmware > 0, actual, sd.controls.rotor_vel)
            return sd.replace(controls=sd.controls.replace(rotor_vel=rpm))

        def correlated_wrench(sd: Any) -> Any:
            p = sd.plugins["realistic"]
            s = sd.states
            curve = sd.params.rpm2thrust
            motor = jnp.maximum(
                curve[..., 0] + curve[..., 1] * s.rotor_vel + curve[..., 2] * s.rotor_vel**2, 0
            )
            total = jnp.sum(motor, axis=-1, keepdims=True)
            load = jnp.power(jnp.maximum(total / 0.8, 0), 1.5)
            charge = p.charge + self.dt * load
            vtarget = jnp.clip(p.v0 - p.resistance * load - p.discharge * charge, 2.55, 4.3)
            voltage = vtarget
            compensation_voltage = p.compensation_voltage + (1 - jnp.exp(-self.dt / 0.10)) * (
                voltage - p.compensation_voltage
            )
            descent = jnp.maximum(-s.vel[..., 2:3], 0)
            flow = descent / (1 + jnp.linalg.norm(s.vel[..., :2], axis=-1, keepdims=True))
            turn = jnp.clip(jnp.linalg.norm(s.ang_vel, axis=-1, keepdims=True) / 10, 0, 1)
            wake_target = jnp.clip(
                p.wake_coefficient * (0.6 * flow + 0.4 * turn) * jnp.clip(total / 0.6, 0, 1.5),
                0,
                0.20,
            )
            wake = p.wake + (1 - jnp.exp(-self.dt / 0.10)) * (wake_target - p.wake)
            rot = Rotation.from_quat(s.quat)
            lift = jnp.concatenate((jnp.zeros_like(total).repeat(2, -1), total), -1)
            loss = jnp.concatenate((jnp.zeros_like(total).repeat(2, -1), -wake * total), -1)
            f = rot.apply(loss) + p.gust
            effective_com = p.com + p.com_turn * p.bias_load
            # Match Crazyflow's actuation moment from achieved RPM. Rotor gyroscopic
            # and acceleration-reaction terms remain in the original dynamics.
            motor_torque = (sd.params.mixing_matrix @ (motor * sd.params.L)[..., None])[
                ..., 0
            ] * jnp.array([1.0, 1.0, 0.0])
            q = sd.params.rpm2torque
            rotor_drag = q[..., 0] + q[..., 1] * s.rotor_vel + q[..., 2] * s.rotor_vel**2
            yaw_torque = jnp.sum(sd.params.mixing_matrix[..., 2, :] * rotor_drag, axis=-1)
            motor_torque = motor_torque.at[..., 2].set(yaw_torque)
            torque_noise = p.torque_noise + (1 - jnp.exp(-self.dt / 0.02)) * (
                p.torque_noise_target - p.torque_noise
            )
            residual = (p.torque_gain - 1) * motor_torque
            residual += torque_noise * jnp.clip(total / 0.43, 0.0, 1.0)
            torque = rot.apply(jnp.cross(-effective_com, lift) + residual)
            base = s.force if resets_force else s.force - p.last_force
            bias_target = jnp.clip(
                (jnp.linalg.norm(s.ang_vel, axis=-1, keepdims=True) - 3.0) / 6.0, 0.0, 1.3
            )
            bias_load = p.bias_load + (1 - jnp.exp(-self.dt / 0.12)) * (bias_target - p.bias_load)
            plugin = p.replace(
                bias_load=bias_load,
                voltage=voltage,
                compensation_voltage=compensation_voltage,
                charge=charge,
                wake=wake,
                last_force=f,
                last_torque=torque,
                torque_noise=torque_noise,
            )
            return sd.replace(
                states=s.replace(force=base + f, torque=s.torque - p.last_torque + torque),
                plugins=dict(sd.plugins, realistic=plugin),
            )

        original_floor = core.sim.step_pipeline["clip_floor_pos"]

        def floor_contact(sd: Any) -> Any:
            # This is a bounded contact approximation, not an identified rigid-body solver.
            nominal = original_floor(sd)
            p = sd.plugins["realistic"]
            s = sd.states
            matrix = Rotation.from_quat(s.quat).as_matrix()
            height = (
                p.floor_z[..., 0]
                + 0.045 * (jnp.abs(matrix[..., 2, 0]) + jnp.abs(matrix[..., 2, 1]))
                + 0.01 * (1 - jnp.abs(matrix[..., 2, 2]))
            )
            hit = (s.pos[..., 2] < height) & (s.vel[..., 2] < 0)
            z = jnp.maximum(s.pos[..., 2], height)
            velocity = s.vel.at[..., 2].set(
                jnp.where(hit, -p.restitution[..., 0] * s.vel[..., 2], s.vel[..., 2])
            )
            velocity = velocity.at[..., :2].set(
                jnp.where(hit[..., None], (1 - p.friction) * velocity[..., :2], velocity[..., :2])
            )
            pos = s.pos.at[..., 2].set(z)
            enabled = p.firmware > 0
            floor_hit = jnp.where(
                enabled[..., 0], hit, (s.pos[..., 2] < -0.001) & (s.vel[..., 2] < 0)
            )
            clear = (jnp.broadcast_to(sd.core.steps, (self.n, self.d)) % 10) == 0
            floor_latched = jnp.where(clear, False, p.floor_since_command[..., 0]) | floor_hit
            plugin = p.replace(
                floor_hit=floor_hit[..., None], floor_since_command=floor_latched[..., None]
            )
            return nominal.replace(
                states=nominal.states.replace(
                    pos=jnp.where(enabled, pos, nominal.states.pos),
                    vel=jnp.where(enabled, velocity, nominal.states.vel),
                ),
                plugins=dict(nominal.plugins, realistic=plugin),
            )

        insert_fn_before(core.sim.step_pipeline, "attitude_controller", command_timing)
        core.sim.step_pipeline["attitude_controller"] = firmware_attitude
        core.sim.step_pipeline["clip_rotor_vel_cmd"] = actual_rpm
        insert_fn_before(core.sim.step_pipeline, "integration", correlated_wrench)
        core.sim.step_pipeline["clip_floor_pos"] = floor_contact
        core._reset = core.build_reset_fn()

    def update(
        self, state: dict, old: dict | None, raw: dict, mask: Any, key: Any, advance: bool = True
    ) -> dict:
        """Draw one coupled episode model and preserve slowly varying perturbations."""
        shape = self.shape
        mask = mask if self.single else jnp.broadcast_to(mask[:, None], shape)
        keys = jax.random.split(jax.random.fold_in(key, 8139), 36)

        def u(i: int, lo: float, hi: float, tail: tuple = ()) -> Any:
            return jax.random.uniform(keys[i], shape + tail, minval=lo, maxval=hi)

        from .prior import sample_episode

        sample = sample_episode(state["enabled"], key, self.inference_ticks)
        if getattr(self, "boundary_margin_xy", None) is not None:
            # The training envelope also applies to nominal episodes.
            maximum = jnp.array((*self.boundary_margin_xy, 0.0), jnp.float32)
            sample["margin"] = u(17, 0.0, 1.0, (3,)) * maximum
        if old is not None:
            sample = {
                k: jnp.where(mask.reshape(shape + (1,) * (v.ndim - len(shape))), v, old[k])
                for k, v in sample.items()
            }
        if old is None:
            age = jnp.zeros(shape)
            drop = jnp.zeros(shape)
            gust = jnp.zeros(shape + (3,))
            walk = gust
        else:
            age = old["age"] + (0.02 if advance else 0.0)
            trigger = jax.random.uniform(keys[18], shape) < sample["drop_prob"]
            drop = (
                jnp.where(trigger, u(19, 0.06, 0.16), jnp.maximum(0.0, old["drop"] - 0.02))
                if advance
                else old["drop"]
            )
            gust = (
                0.94 * old["gust"]
                + jnp.sqrt(1 - 0.94**2)
                * sample["gust_std"][..., None]
                * jax.random.normal(keys[20], shape + (3,))
                if advance
                else old["gust"]
            )
            walk = (
                0.97 * old["com_walk"]
                + jnp.sqrt(1 - 0.97**2)
                * sample["com_noise_std"][..., None]
                * jax.random.normal(keys[21], shape + (3,))
                if advance
                else old["com_walk"]
            )
            age, drop = jnp.where(mask, 0.0, age), jnp.where(mask, 0.0, drop)
            gust, walk = (
                jnp.where(mask[..., None], 0.0, gust),
                jnp.where(mask[..., None], 0.0, walk),
            )
        torque_noise = jnp.zeros(shape + (3,)) if old is None else old["torque_noise"]
        if advance and old is not None:
            rho = jnp.exp(-0.02 / 0.10)
            std = sample["torque_noise_std"][..., None] * jnp.array([1.0, 1.0, 0.5])
            torque_noise = rho * torque_noise + jnp.sqrt(1 - rho**2) * std * (
                jax.random.normal(keys[34], shape + (3,))
            )
            torque_noise = jnp.clip(torque_noise, -3 * std, 3 * std)
        torque_noise = jnp.where(mask[..., None], 0.0, torque_noise)
        inference = sample["inference_base_ticks"]
        noise = jnp.zeros(shape + (3,)) if old is None else old["controller_noise"]
        if advance and old is not None:
            rho = jnp.exp(-0.02 / 0.10)
            noise = rho * noise + jnp.sqrt(1 - rho**2) * sample["controller_noise_std"][
                ..., None
            ] * jax.random.normal(keys[33], shape + (3,))
        noise = jnp.where(mask[..., None], 0.0, noise)
        airborne = raw["pos"][..., 2] > 0.25
        if old is not None:
            airborne = jnp.where(mask, airborne, old["airborne"] | airborne)
        fraction = jnp.clip(sample["observation_age_s"] / 0.02, 0.0, 1.0)[..., None]
        fields = {}
        for name in ("pos", "vel", "quat"):
            current = raw[name]
            prior = current if old is None else old["raw_" + name]
            if name == "quat":
                prior = jnp.where(
                    jnp.sum(current * prior, axis=-1, keepdims=True) < 0, -prior, prior
                )
            observed = (1 - fraction) * current + fraction * prior
            if name == "quat":
                observed = observed / jnp.maximum(
                    jnp.linalg.norm(observed, axis=-1, keepdims=True), 1e-8
                )
            if not advance and old is not None:
                observed = old["observed_" + name]
                current = old["raw_" + name]
            fields["raw_" + name] = jnp.where(mask[..., None], raw[name], current)
            fields["observed_" + name] = jnp.where(mask[..., None], raw[name], observed)
        previous = raw["ang_vel"] if old is None else old["omega_filtered"]
        alpha = -jnp.expm1(-0.02 / jnp.maximum(sample["tau"], 1e-8))
        filtered = (
            jnp.where(
                sample["tau"][..., None] > 0,
                previous + alpha[..., None] * (raw["ang_vel"] - previous),
                raw["ang_vel"],
            )
            if advance
            else previous
        )
        rate_fraction = jnp.clip(sample["rate_age_s"] / 0.02, 0.0, 1.0)[..., None]
        observed_omega = (1 - rate_fraction) * filtered + rate_fraction * previous
        if not advance and old is not None:
            observed_omega = old["omega"]
        fields["omega_filtered"] = jnp.where(mask[..., None], raw["ang_vel"], filtered)
        fields["omega"] = jnp.where(mask[..., None], raw["ang_vel"], observed_omega)
        return dict(
            state,
            **sample,
            **fields,
            age=age,
            drop=drop,
            gust=gust,
            com_walk=walk,
            reset_mask=mask,
            airborne=airborne,
            inference_ticks=inference,
            controller_noise=noise,
            torque_noise=torque_noise,
        )

    def apply(self, data: Any, state: dict) -> Any:
        """Install absolute parameters and reset only new episodes' battery dynamics."""

        def plant(x: Any) -> Any:
            return x[:, None] if self.single else x

        sd = data.sim_data
        p = sd.plugins["realistic"]
        reset = plant(state["reset_mask"])[..., None]
        plugin = p.replace(
            motor_curve=plant(state["motor_curve"]),
            force_drop=plant(1 - jnp.where(state["drop"] > 0, state["drop_size"], 0.0))[..., None],
            motor_scale=plant(state["motor_scale"]),
            v0=plant(state["voltage"])[..., None],
            voltage=jnp.where(reset, plant(state["voltage"])[..., None], p.voltage),
            compensation_voltage=jnp.where(
                reset,
                plant(state["initial_compensation_voltage"])[..., None],
                p.compensation_voltage,
            ),
            charge=jnp.where(reset, 0.0, p.charge),
            resistance=plant(state["resistance"])[..., None],
            discharge=plant(state["discharge"])[..., None],
            com=plant(state["com"] + state["com_walk"]),
            com_turn=plant(state["com_turn"]),
            gust=plant(state["gust"]),
            torque_gain=plant(
                jnp.stack(
                    (
                        state["roll_torque_gain"],
                        state["pitch_torque_gain"],
                        state["yaw_torque_gain"],
                    ),
                    axis=-1,
                )
            ),
            torque_noise=jnp.where(reset, 0.0, p.torque_noise),
            torque_noise_target=plant(state["torque_noise"]),
            wake_coefficient=plant(state["wake_coefficient"])[..., None],
            wake=jnp.where(reset, 0.0, p.wake),
            inference_ticks=plant(state["inference_ticks"])[..., None],
            firmware=plant(state["firmware"])[..., None],
            controller_bias=plant(state["controller_bias"] + state["controller_noise"]),
            turn_bias=plant(state["turn_bias"]),
            gyro_bias=plant(state["gyro_bias"]),
            bias_load=jnp.where(reset, 0.0, p.bias_load),
            floor_z=plant(state["floor_z"])[..., None],
            restitution=plant(state["restitution"])[..., None],
            friction=plant(state["friction"])[..., None],
            idle_force=plant(state["idle_force"])[..., None],
        )
        axis_scale = jnp.concatenate(
            (state["roll_pitch_inertia"], state["yaw_inertia"][..., None]), axis=-1
        )
        scale = jnp.sqrt(plant(axis_scale))
        J = self.J * scale[..., :, None] * scale[..., None, :]
        J = jnp.where(plant(state["enabled"])[..., None, None], J, sd.params.J)
        mass = jnp.where(
            plant(state["enabled"])[..., None],
            self.mass * plant(state["mass_scale"])[..., None],
            sd.params.mass,
        )
        response = plant(state["rate"])
        accel = response * plant(state["accel_scale"])
        decel = response * plant(state["decel_scale"])
        coefficients = jnp.stack((accel, accel, decel, decel), -1)[..., None, :]
        return data.replace(
            sim_data=sd.replace(
                plugins=dict(sd.plugins, realistic=plugin),
                params=sd.params.replace(
                    J=J,
                    mass=mass,
                    J_inv=jnp.linalg.inv(J),
                    rotor_dyn_coef=self.rotor_base * coefficients,
                    drag_matrix=self.drag_base * plant(state["drag_scale"])[..., :, None],
                ),
            )
        )

    def guard(self, data: Any, state: dict) -> Any:
        """Use episode-fixed XY clearance without scaling track geometry or Z bounds."""
        margin = state["margin"]
        margin = margin[:, None] if self.single else margin
        pos = data.sim_data.states.pos
        outside = jnp.any((pos < self.low + margin) | (pos > self.high - margin), axis=-1)
        p = data.sim_data.plugins["realistic"]
        airborne = state["airborne"][:, None] if self.single else state["airborne"]
        # Nominal physics must obey the same training safety rule. Otherwise
        # clean episodes can still reward a clipped-floor bounce and teach the
        # policy to rely on recovery from a real-world crash.
        ground = (p.floor_since_command[..., 0] | (pos[..., 2] <= 0.07)) & airborne
        return outside | ground
