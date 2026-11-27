"""Pure functions of the real-thrust model (firmware chain, gain, battery)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.analysis import firmware as fw
from lsy_drone_racing.control.rl_race.env_wrapper import thrust_curve as tc
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig


def _forces(
    mixed: list[float], gain: float = 1.0, v_rest: float = 4.0, sag: float = 0.0
) -> tuple[np.ndarray, float]:
    one = jnp.ones(1)
    forces, volt = tc.motor_forces(jnp.asarray([mixed]), gain * one, v_rest * one, sag * one)
    return np.asarray(forces[0]), float(volt[0])


@pytest.mark.unit
def test_unsaturated_motors_get_the_commanded_thrust_times_gain():
    """Below saturation the firmware delivers command/65535 * 0.2 N, whatever the battery."""
    mixed = [20000.0, 30000.0, 40000.0, 50000.0]
    for v_rest in (3.7, 4.1):
        forces, _ = _forces(mixed, gain=0.9, v_rest=v_rest, sag=0.3)
        np.testing.assert_allclose(forces, 0.9 * np.array(mixed) / 65535 * 0.2, rtol=1e-5)


@pytest.mark.unit
def test_cap_keeps_differences_and_lowers_the_collective():
    mixed = [60000.0, 70000.0, 50000.0, 65000.0]
    # At 3.1 V the motor model cannot give 70000/65535 * 0.2 N below full PWM: the cap engages.
    forces, _ = _forces(mixed, v_rest=3.1)
    # Same chain in numpy: compensate, cap (subtract the excess from all), motor model.
    comp = fw.compensate(np.array(mixed), np.full(4, 3.1))
    capped = fw.cap(comp[None])[0]
    assert capped.max() == pytest.approx(65535.0)
    np.testing.assert_allclose(np.diff(capped), np.diff(comp), atol=1e-6)  # differences kept
    np.testing.assert_allclose(forces, fw.motor_thrust(capped / 65535 * 3.1), rtol=1e-5)
    assert forces.sum() < (np.array(mixed) / 65535 * 0.2).sum()  # collective lost


@pytest.mark.unit
def test_battery_limits_a_full_motor_to_the_motor_model():
    forces, volt = _forces([65535.0] * 4, v_rest=3.0, sag=0.0)
    assert volt == pytest.approx(3.0)
    np.testing.assert_allclose(forces, 0.18595, rtol=1e-3)  # T(3.0 V) < 0.2 N


@pytest.mark.unit
def test_sag_lowers_the_loaded_voltage_with_load():
    _, idle_v = _forces([10000.0] * 4, v_rest=3.9, sag=0.7)
    _, full_v = _forces([65000.0] * 4, v_rest=3.9, sag=0.7)
    assert 3.2 < full_v < idle_v < 3.9


@pytest.mark.unit
def test_sampling_ranges_and_resampling_only_done_worlds():
    cfg = tc.ThrustCurveConfig(enabled=True)
    old = tc.sample(jax.random.PRNGKey(0), 1000, cfg)
    for key, bounds in (("tc_gain", cfg.gain), ("tc_v_rest", cfg.v_rest), ("tc_sag", cfg.sag)):
        assert bounds[0] <= float(old[key].min()) and float(old[key].max()) <= bounds[1]
    noise = np.asarray(old["v_measured"] - old["tc_v_rest"])
    assert abs(noise.std() - cfg.obs_noise_v) < 0.005
    new = tc.sample(jax.random.PRNGKey(1), 1000, cfg)
    done = jnp.arange(1000) % 3 == 0
    mixed = tc.resample(old, new, done)
    for key in old:
        np.testing.assert_array_equal(mixed[key][done], new[key][done])
        np.testing.assert_array_equal(mixed[key][~done], old[key][~done])


@pytest.mark.unit
def test_battery_feature_and_observation_size():
    values = {"v_measured": jnp.array([3.85, 4.1])}
    np.testing.assert_allclose(tc.battery_feature(values), [[0.0], [1.0]])
    assert ObsConfig(battery=True).size == ObsConfig().size + 1
