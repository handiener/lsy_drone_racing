"""Tests for the re-implemented Crazyflie 2.1 Brushless motor chain."""

import numpy as np
import pytest

from lsy_drone_racing.analysis import firmware as fw


@pytest.mark.unit
def test_motor_voltage_inverts_the_cubic_model():
    volt = np.linspace(0.5, 4.2, 100)
    np.testing.assert_allclose(fw.motor_voltage(fw.motor_thrust(volt)), volt, atol=1e-9)


@pytest.mark.unit
def test_compensation_delivers_the_commanded_thrust_at_any_battery_voltage():
    """Below saturation, the model thrust of the compensated PWM is command/65535 * 0.2 N."""
    command = np.array([10000.0, 30000.0, 50000.0])
    for supply in (3.3, 3.7, 4.1):
        pwm = fw.compensate(command, np.full(3, supply))
        assert np.all(pwm < fw.PWM_MAX)
        thrust = fw.motor_thrust(pwm / fw.PWM_MAX * supply)
        np.testing.assert_allclose(thrust, command / fw.PWM_MAX * fw.THRUST_MAX, rtol=1e-9)


@pytest.mark.unit
def test_compensation_saturates_when_the_battery_is_too_low_for_full_thrust():
    assert fw.compensate(np.array(65535.0), np.array(3.0)) > fw.PWM_MAX
    assert fw.compensate(np.array(65535.0), np.array(3.4)) < fw.PWM_MAX
    assert fw.compensate(np.array(1000.0), np.array(3.7)) == 0.0  # below THRUST_MIN


@pytest.mark.unit
def test_cap_keeps_motor_differences_and_applies_the_idle_floor():
    motors = np.array([[60000.0, 70000.0, 50000.0, 65000.0], [5000.0, 8000.0, 9000.0, 6000.0]])
    capped = fw.cap(motors)
    np.testing.assert_allclose(capped[0], [55535.0, 65535.0, 45535.0, 60535.0], atol=1e-9)
    np.testing.assert_allclose(capped[1], [7000.0, 8000.0, 9000.0, 7000.0])


@pytest.mark.unit
def test_legacy_mix_matches_the_firmware_signs():
    mixed = fw.legacy_mix(np.array(40000.0), np.array(1000.0), np.array(-600.0), np.array(200.0))
    # m1 = T - r + p + y, m2 = T - r - p - y, m3 = T + r - p + y, m4 = T + r + p - y
    np.testing.assert_allclose(
        mixed,
        [
            40000 - 500 - 300 + 200,
            40000 - 500 + 300 - 200,
            40000 + 500 + 300 + 200,
            40000 + 500 - 300 - 200,
        ],
    )


@pytest.mark.unit
def test_supply_filter_starts_at_4v2_and_only_runs_with_motors_on():
    t = np.arange(0, 1.0, 0.01)
    on = t >= 0.5
    out = fw.filter_supply(np.full(len(t), 3.5), t, on)
    assert np.all(out[t < 0.5] == pytest.approx(fw.SUPPLY_INIT))
    assert out[-1] == pytest.approx(3.5 + 0.7 * np.exp(-0.49 / fw.SUPPLY_FILTER_TAU), rel=1e-3)
