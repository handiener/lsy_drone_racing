"""Per-episode collective thrust cap (env_wrapper/thrust_cap.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.control.mellinger.control import force_torque2rotor_vel
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.dynamics import load_params
from crazyflow.sim import Sim
from crazyflow.sim.pipeline import replace_fn
from crazyflow.sim.sim import Control, Drone, Dynamics

from lsy_drone_racing.control.rl_race.env_wrapper import thrust_cap as tcap

DRONE = Drone.cf21B_500


def _params() -> dict:
    p = load_params(Dynamics.first_principles, DRONE)
    sim = Sim(n_worlds=1, n_drones=1, drone=DRONE, control=Control.attitude, device="cpu")
    ft = dict(sim.data.controls.force_torque.params)
    return {"mass": float(p["mass"]), "drag_zz": float(np.asarray(p["drag_matrix"])[2, 2]), **ft}


def _forces(force: np.ndarray, torque: np.ndarray, cap: float, mode: str) -> np.ndarray:
    p = _params()
    return np.asarray(
        tcap.capped_motor_forces(
            jnp.asarray(force, jnp.float32),
            jnp.asarray(torque, jnp.float32),
            jnp.full(force.shape[:-1], cap, jnp.float32),
            mode=mode,
            thrust_min=p["thrust_min"],
            L=p["L"],
            thrust2torque=p["thrust2torque"],
            mixing_matrix=p["mixing_matrix"],
        )
    )


def _torque_of(forces: np.ndarray) -> np.ndarray:
    """Body torque of motor forces (inverse of crazyflow's mixing)."""
    p = _params()
    mix = np.asarray(p["mixing_matrix"])  # (4, 3)
    return (forces @ mix.T) * np.array([p["L"], p["L"], p["thrust2torque"]])


@pytest.mark.unit
@pytest.mark.parametrize("mode", tcap.MODES)
def test_below_the_cap_the_stage_equals_crazyflow(mode: str):
    p = _params()
    rng = np.random.default_rng(0)
    force = rng.uniform(0.0, 0.6, (256, 1)).astype(np.float32)
    force[:8] = 0.0  # idle worlds
    torque = rng.uniform(-2e-3, 2e-3, (256, 3)).astype(np.float32)
    torque[:, 2] *= 0.1
    ref_kw = {k: p[k] for k in ("thrust_min", "thrust_max", "L", "rpm2thrust", "thrust2torque")}
    ref = np.asarray(
        force_torque2rotor_vel(
            jnp.asarray(force), jnp.asarray(torque), mixing_matrix=p["mixing_matrix"], **ref_kw
        )
    )
    # Cap at crazyflow's own limit: 4 * thrust_max (0.8 N).
    ours = np.asarray(
        motor_force2rotor_vel(
            jnp.asarray(_forces(force, torque, 4 * float(p["thrust_max"]), mode)), p["rpm2thrust"]
        )
    )
    unsaturated = (_forces(force, torque, 10.0, "clip") < float(p["thrust_max"])).all(-1)
    assert unsaturated.mean() > 0.9
    np.testing.assert_allclose(ours[unsaturated], ref[unsaturated], rtol=1e-5, atol=1e-3)
    if mode == "clip":  # clip at 0.8 N is crazyflow's clip, saturated or not
        np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-3)
    # and a cap below the largest motor changes nothing for worlds below it
    low = 4 * _forces(force, torque, 10.0, "clip").max(-1) < 0.62
    np.testing.assert_allclose(
        _forces(force[low], torque[low], 0.62, mode),
        _forces(force[low], torque[low], 10.0, "clip"),
        rtol=1e-6,
    )


@pytest.mark.unit
def test_full_command_with_roll_keeps_torque_only_in_firmware_mode():
    force = np.array([[0.8]], np.float32)
    torque = np.array([[1.5e-3, 0.0, 0.0]], np.float32)  # roll
    firmware = _forces(force, torque, 0.67, "firmware")[0]
    clip = _forces(force, torque, 0.67, "clip")[0]
    assert firmware.max() == pytest.approx(0.67 / 4, rel=1e-6)
    np.testing.assert_allclose(_torque_of(firmware), torque[0], rtol=1e-4, atol=1e-9)
    assert firmware.sum() < 0.67  # collective is lost, not attitude
    # the per-motor clip puts all motors at the ceiling: no roll torque left
    np.testing.assert_allclose(clip, 0.67 / 4, rtol=1e-6)
    assert abs(_torque_of(clip)[0]) < 1e-9


@pytest.mark.unit
def test_sampling_and_resampling():
    cfg = tcap.ThrustCapConfig(enabled=True)
    a = tcap.sample(jax.random.key(0), 4096, cfg)[tcap.KEY]
    assert 0.62 <= float(a.min()) and float(a.max()) <= 0.70
    assert abs(float(a.mean()) - 0.66) < 0.005
    b = tcap.sample(jax.random.key(1), 4096, cfg)
    mask = jnp.arange(4096) % 2 == 0
    mixed = tcap.resample({tcap.KEY: a}, b, mask)[tcap.KEY]
    np.testing.assert_array_equal(mixed[1::2], a[1::2])
    np.testing.assert_array_equal(mixed[::2], b[tcap.KEY][::2])
    with pytest.raises(ValueError):
        tcap.ThrustCapConfig(mode="wrong")


def _hop(mode: str | None, cap: float = 0.67) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hover -> 0.8 N straight up for 0.5 s (50 Hz command, 500 Hz physics), as the jump test.

    Mirrors flight-logs:tools/sim_jump_step.py. Returns time, rotor thrust and specific force
    along body z (incl. linear drag).
    """
    p = load_params(Dynamics.first_principles, DRONE)
    k = np.asarray(p["rpm2thrust"]).reshape(-1)
    mass, drag_zz = float(p["mass"]), float(np.asarray(p["drag_matrix"])[2, 2])
    sim = Sim(n_worlds=1, n_drones=1, drone=DRONE, dynamics=Dynamics.first_principles,
              control=Control.attitude, freq=500, attitude_freq=500, device="cpu")  # fmt: skip
    sim.reset()
    hover = mass * 9.81
    rpm_hover = float(max(np.roots([k[2], k[1], k[0] - hover / 4]).real))
    s = sim.data.states
    sim.data = sim.data.replace(
        states=s.replace(
            pos=s.pos.at[..., 2].set(1.0), rotor_vel=s.rotor_vel.at[...].set(rpm_hover)
        )
    )
    if mode is not None:
        replace_fn(sim.step_pipeline, tcap.make_stage(mode), tcap.STAGE)
        sim.build_step_fn()
        ft = sim.data.controls.force_torque
        params = dict(ft.params, **{tcap.KEY: jnp.full((1, 1), cap, jnp.float32)})
        sim.data = sim.data.replace(
            controls=sim.data.controls.replace(force_torque=ft.replace(params=params))
        )
    thrust, acc = [], []
    for value, seconds in ((hover, 1.5), (0.8, 0.5)):
        for _ in range(int(round(seconds * 50))):
            sim.attitude_control(np.array([[[0.0, 0.0, 0.0, value]]], np.float32))
            for _ in range(10):
                sim.step(1)
                rpm = np.asarray(sim.data.states.rotor_vel)[0, 0]
                T = float(np.sum(k[0] + k[1] * rpm + k[2] * rpm**2))
                vz = float(np.asarray(sim.data.states.vel)[0, 0, 2])  # level: body z = world z
                thrust.append(T)
                acc.append((T + drag_zz * vz) / mass)
    t = np.arange(len(thrust)) / 500 - 1.5
    return t, np.asarray(thrust), np.asarray(acc)


@pytest.mark.integration
@pytest.mark.parametrize("mode", tcap.MODES)
def test_capped_hop_reproduces_the_jump_reference(mode: str):
    """0.67 N cap: rotor thrust tops out at 0.670 N, specific force levels off near 14.6 m/s².

    Reference: flight-logs:analysis/jump_sim_step.json["capped"] (max T 0.66998 N, mean specific
    force 14.59 m/s² over 0.15-0.5 s).
    """
    t, thrust, acc = _hop(mode)
    burn = (t >= 0.15) & (t < 0.5)
    assert thrust.max() == pytest.approx(0.670, abs=5e-4)
    assert float(acc[burn].mean()) == pytest.approx(14.59, abs=0.1)
    assert float(acc[t < 0].mean()) == pytest.approx(9.81, abs=0.05)  # hover unchanged
    _, thrust_free, _ = _hop(None)
    assert thrust_free.max() > 0.78  # the uncapped sim reaches the 0.8 N command


@pytest.mark.integration
def test_env_keeps_caps_until_reset_and_writes_them_into_the_sim():
    from lsy_drone_racing.control.rl_race.env_wrapper.env import EnvConfig, RaceEnv

    cfg = EnvConfig(track_bounds=True, thrust_cap=tcap.ThrustCapConfig(enabled=True))
    env = RaceEnv(16, cfg, config_path="real_track.toml", device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 16))
    caps = np.asarray(state.info["thrust_cap"][tcap.KEY])
    assert ((caps >= 0.62) & (caps <= 0.70)).all() and np.ptp(caps) > 0.01
    step = jax.jit(env.step)
    for _ in range(40):
        state = step(state, jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (16, 1)))
        done = np.asarray(state.done) > 0
        now = np.asarray(state.info["thrust_cap"][tcap.KEY])
        np.testing.assert_array_equal(now[~done], caps[~done])
        caps = now
    in_sim = state.pipeline_state.sim_data.controls.force_torque.params[tcap.KEY][:, 0]
    np.testing.assert_allclose(np.asarray(in_sim), caps)
    state = env.with_thrust_cap(state, tcap.fixed(0.66, 16))
    in_sim = state.pipeline_state.sim_data.controls.force_torque.params[tcap.KEY][:, 0]
    np.testing.assert_allclose(np.asarray(in_sim), 0.66)
