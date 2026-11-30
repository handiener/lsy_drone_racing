"""The real-thrust model inside the simulator (firmware chain, pack gain, battery)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.control.mellinger.control import _attitude2force_torque

from lsy_drone_racing.analysis import firmware as fw
from lsy_drone_racing.control.rl_race.env_wrapper import thrust_curve as tc
from lsy_drone_racing.control.rl_race.env_wrapper.env import CONFIG_DIR, EnvConfig, RaceEnv
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig

CONFIG = "real_track.toml"


def _quiet_config(tmp_path: Path) -> Path:
    """real_track.toml without disturbances and randomizations (clean hover measurement)."""
    keep, lines = True, []
    for line in (CONFIG_DIR / CONFIG).read_text().splitlines():
        if line.startswith("["):
            keep = not line.startswith(("[env.disturbances", "[env.randomizations"))
        if keep:
            lines.append(line)
    path = tmp_path / "quiet_track.toml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _fixed(gain: float, v_rest: float, sag: float) -> tc.ThrustCurveConfig:
    return tc.ThrustCurveConfig(
        enabled=True, gain=(gain, gain), v_rest=(v_rest, v_rest), sag=(sag, sag), obs_noise_v=0.0
    )


@pytest.mark.integration
def test_matches_crazyflow_controller_when_no_motor_saturates():
    env = RaceEnv(
        2, EnvConfig(thrust_curve=_fixed(1.0, 4.1, 0.0)), config_path=CONFIG, device="cpu"
    )
    params = dict(env._core.data.sim_data.controls.attitude.params)
    tc_params = {
        k: jnp.ones((64,)) * v for k, v in (("tc_gain", 1.0), ("tc_v_rest", 4.1), ("tc_sag", 0.0))
    }
    base = {k: v for k, v in params.items() if not k.startswith("tc_")}
    rng = np.random.default_rng(0)
    rpy = rng.uniform(-0.2, 0.2, (64, 3))
    quat = jnp.asarray(
        __import__("scipy.spatial.transform", fromlist=["Rotation"])
        .Rotation.from_euler("xyz", rpy)
        .as_quat(),
        jnp.float32,
    )
    args = (
        quat,
        jnp.asarray(rng.uniform(-0.05, 0.05, (64, 3)), jnp.float32),
        jnp.asarray(rpy + rng.uniform(-0.002, 0.002, (64, 3)), jnp.float32),
        jnp.zeros((64, 3)),
        jnp.asarray(rng.uniform(0.3, 0.5, 64), jnp.float32),
        jnp.zeros((64, 3)),
        jnp.zeros((64, 3)),
        jnp.zeros((64, 3)),
        500,
    )
    cpu = jax.devices("cpu")[0]
    args = tuple(jax.device_put(a, cpu) if isinstance(a, jax.Array) else a for a in args)
    tc_params = {k: jax.device_put(v, cpu) for k, v in tc_params.items()}
    f_ref, t_ref, i_ref = _attitude2force_torque(*args, **base)
    # Near-hover inputs: every motor must stay inside [idle, full] for the comparison to hold.
    motors = np.linalg.solve(
        np.vstack(
            [
                np.ones(4),
                np.asarray(base["mixing_matrix"])
                * [[base["L"]], [base["L"]], [base["thrust2torque"]]],
            ]
        ),
        np.concatenate([np.asarray(f_ref), np.asarray(t_ref)], axis=1).T,
    ).T
    assert motors.min() > fw.THRUST_MIN and motors.max() < fw.THRUST_MAX
    f_new, t_new, i_new = tc._firmware_attitude2force_torque(*args, **base, **tc_params)
    np.testing.assert_allclose(f_new, f_ref, rtol=1e-4)
    np.testing.assert_allclose(t_new, t_ref, rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(i_new, i_ref, rtol=1e-6)


def _hover_command(env: RaceEnv) -> float:
    """Collective PWM (deploy mapping, 0.8 N = 65535) at which the rotors carry the weight.

    Reads the settled rotor thrust from the rotor speeds instead of the vertical acceleration,
    which aerodynamic drag would bias while the drone still descends after spin-up.
    """
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), env.n_envs))
    data = state.pipeline_state
    sim = data.sim_data
    start = jnp.broadcast_to(jnp.array([0.0, -0.5, 1.0]), sim.states.pos.shape)
    sim = sim.replace(states=sim.states.replace(pos=start, vel=jnp.zeros_like(sim.states.vel)))
    state = state.replace(pipeline_state=data.replace(sim_data=sim))
    params = sim.params
    weight = float(jnp.mean(params.mass)) * 9.81
    c0, c1, c2 = (float(v) for v in jnp.ravel(params.rpm2thrust)[:3])
    cfg = env.action_cfg
    step = jax.jit(env.step)

    def excess(thrust: float) -> float:
        """Settled rotor thrust minus weight (N) for a level collective command."""
        action = (
            jnp.zeros((env.n_envs, 4))
            .at[:, 3]
            .set(2 * (thrust - cfg.thrust_min) / (cfg.thrust_max - cfg.thrust_min) - 1)
        )
        s = state
        for _ in range(30):
            s = step(s, action)
        assert not bool(jnp.any(s.done)), "a drone ended its episode during the hover test"
        rpm = s.pipeline_state.sim_data.states.rotor_vel[:, 0]
        return float(jnp.mean(jnp.sum(c0 + c1 * rpm + c2 * rpm**2, axis=-1))) - weight

    low, high = 0.35, 0.55  # N; brackets both hovers, keeps every drone below the 2.5 m ceiling
    for _ in range(20):
        mid = (low + high) / 2
        low, high = (mid, high) if excess(mid) < 0 else (low, mid)
    return (low + high) / 2 / 0.8 * 65535


@pytest.mark.integration
def test_hover_command_matches_the_flight_logs(tmp_path: Path):
    """Unmodified sim hovers at ~34.9k; with pack gain 0.88 (24 Nov, pack 2) at ~39.3k measured."""
    quiet = _quiet_config(tmp_path)
    nominal = _hover_command(RaceEnv(16, EnvConfig(), config_path=quiet, device="cpu"))
    assert nominal == pytest.approx(34877, rel=0.03)
    real = RaceEnv(
        16, EnvConfig(thrust_curve=_fixed(0.877, 3.9, 0.7)), config_path=quiet, device="cpu"
    )
    assert _hover_command(real) == pytest.approx(39272, rel=0.03)


@pytest.mark.integration
def test_env_steps_with_battery_observation_and_keeps_parameters_until_reset():
    cfg = EnvConfig(thrust_curve=tc.ThrustCurveConfig(enabled=True), obs=ObsConfig(battery=True))
    env = RaceEnv(8, cfg, config_path=CONFIG, device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(1), 8))
    assert state.obs.shape == (8, ObsConfig(battery=True).size)
    np.testing.assert_allclose(
        state.obs[:, -1], tc.battery_feature(state.info["thrust_curve"])[:, 0]
    )
    before = state.info["thrust_curve"]
    nxt = jax.jit(env.step)(state, jnp.zeros((8, 4)))
    done = np.asarray(nxt.done, bool)
    for key in before:
        np.testing.assert_array_equal(
            np.asarray(nxt.info["thrust_curve"][key])[~done], np.asarray(before[key])[~done]
        )
    with pytest.raises(ValueError):
        RaceEnv(2, EnvConfig(obs=ObsConfig(battery=True)), config_path=CONFIG, device="cpu")


@pytest.mark.integration
def test_with_thrust_values_sets_parameters_and_battery_observation():
    cfg = EnvConfig(thrust_curve=tc.ThrustCurveConfig(enabled=True), obs=ObsConfig(battery=True))
    env = RaceEnv(4, cfg, config_path=CONFIG, device="cpu")
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 4))
    values = {
        "tc_gain": jnp.array([0.9, 1.0, 0.9, 1.0]),
        "tc_v_rest": jnp.array([3.65, 3.85, 4.05, 4.2]),
        "tc_sag": jnp.full(4, 0.7),
        "v_measured": jnp.array([3.65, 3.85, 4.05, 4.2]),
    }
    state = env.with_thrust_values(state, values)
    params = state.pipeline_state.sim_data.controls.attitude.params
    np.testing.assert_allclose(params["tc_gain"][:, 0], values["tc_gain"])
    np.testing.assert_allclose(state.obs[:, -1], tc.battery_feature(values)[:, 0])
    # The values stay in force for the next step (worlds that did not finish keep them).
    nxt = jax.jit(env.step)(state, jnp.zeros((4, 4)))
    keep = ~np.asarray(nxt.done, bool)
    np.testing.assert_allclose(
        np.asarray(nxt.info["thrust_curve"]["tc_v_rest"])[keep],
        np.asarray(values["tc_v_rest"])[keep],
    )
