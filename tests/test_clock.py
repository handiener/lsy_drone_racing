"""fit_clock recovers offset and rate of a synthetic drifting clock (run: pixi run test)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flightlog import fit_clock  # noqa: E402


def synthetic(duration_s: float, rate_ppm: float, seed: int = 0):
    """300 packets/s; host receive = true time + latency (>= 1 ms, exponential tail, a congested stretch)."""
    rng = np.random.default_rng(seed)
    t_on = np.sort(rng.uniform(0, duration_s * 1000, int(300 * duration_s))) + 5e6  # firmware ms since boot
    true_host_ns = 1e15 + (t_on - t_on[0]) * 1e6 * (1 + rate_ppm * 1e-6)
    latency_ns = 1e6 + rng.exponential(2e6, len(t_on))
    latency_ns[(t_on - t_on[0] > 10_000) & (t_on - t_on[0] < 12_000)] += 8e6  # 2 s of congested radio
    return t_on, true_host_ns, true_host_ns + latency_ns


def mapped(t_on, a, b, ref):
    return t_on * 1e6 + a + b * (t_on - ref)


def test_linear_drift_is_removed():
    t_on, true_ns, rx_ns = synthetic(40, 800)
    a, b, ref, stats = fit_clock(t_on, rx_ns)
    assert stats["model"] == "linear"
    assert abs(b - 800) < 20, b
    err_ms = (mapped(t_on, a, b, ref) - true_ns) / 1e6
    # mapped time = true time + the fastest latency (~1 ms), the same over the whole flight
    assert err_ms.max() - err_ms.min() < 0.5, (err_ms.min(), err_ms.max())
    assert 0.5 < np.median(err_ms) < 1.5
    assert abs(stats["rate_drift_ms"] - 32) < 1


def test_short_log_and_restart_fall_back_to_constant():
    t_on, _, rx_ns = synthetic(3, 800)
    assert fit_clock(t_on, rx_ns)[3]["model"] == "constant (short log)"
    t_on, _, rx_ns = synthetic(20, 800)
    t_on[len(t_on) // 2 :] -= 1e5  # firmware counter jumps back
    a, b, ref, stats = fit_clock(t_on, rx_ns)
    assert stats["model"] == "constant (counter restart)" and b == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
