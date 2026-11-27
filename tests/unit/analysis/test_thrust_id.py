"""Tests for the flight-log alignment and the thrust-curve helpers."""

import numpy as np
import pytest

from lsy_drone_racing.analysis.flight_log import _onboard_to_host_offset
from lsy_drone_racing.analysis.thrust_id import first_order_lag


@pytest.mark.unit
def test_clock_offset_ignores_radio_latency():
    """The offset is recovered from the fastest packets, despite random extra delay."""
    rng = np.random.default_rng(0)
    t_onboard_ms = np.arange(0, 10_000, 10)
    true_offset_ns = 5e12
    latency_ns = 2e6 + rng.exponential(5e6, len(t_onboard_ms))
    t_host_ns = t_onboard_ms * 1e6 + true_offset_ns + latency_ns
    offset = _onboard_to_host_offset(t_onboard_ms, t_host_ns)
    assert abs(offset - true_offset_ns) < 3e6  # within 3 ms


@pytest.mark.unit
def test_first_order_lag_step_response():
    """A step reaches 1 - 1/e after one time constant; tau = 0 passes the input through."""
    t = np.arange(0, 1, 0.001)
    x = np.ones((len(t), 2))
    x[0] = 0
    y = first_order_lag(x, t, tau=0.05)
    assert y[50, 0] == pytest.approx(1 - np.exp(-1), abs=0.02)
    assert first_order_lag(x, t, tau=0.0) is x


@pytest.mark.unit
def test_assign_packs_splits_on_rest_voltage_rises_only():
    """Discharge (falling) and resting recovery (+0.05 V) stay in a pack; a swap starts one."""
    from types import SimpleNamespace

    from lsy_drone_racing.analysis.thrust_id import assign_packs

    rest = [3.73, 3.71, 3.95, 3.93, 3.98, 3.70, 4.09, 3.87, 4.05]
    flights = [
        SimpleNamespace(run_id=f"deploy_{i:02d}", volt=np.array([v, v - 0.5]), pack="")
        for i, v in enumerate(rest)
    ]
    names = assign_packs(flights)
    assert names == ["pack1", "pack2", "pack3", "pack4"]
    assert [f.pack for f in flights] == ["pack1"] * 2 + ["pack2"] * 4 + ["pack3"] * 2 + ["pack4"]
