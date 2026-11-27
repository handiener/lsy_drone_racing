"""Identify the real thrust curve from onboard logs.

Model (specific thrust along body z, in g):

    a_z = c * sum_i lag_tau[(u_i * V / V_REF) ** gamma] + d * v_bz + e * v_h

where ``u_i = motor.m_i / 65535`` is the PWM the firmware sends to motor ``i``, ``V`` the
battery voltage under load, ``v_bz`` the velocity along body z (axial inflow loss), ``v_h``
the speed perpendicular to body z (translational lift) and ``lag_tau`` a first-order lag of
motor plus accelerometer filter. ``4 c`` is the static maximum at ``V = V_REF``.

``motor.m_i`` is logged after the firmware's battery compensation
(``motor = cmd * 3.87 V / V``, saturating at 65535), so below saturation thrust per command
is about independent of the battery, and the battery sets the ceiling. The voltage under load
is modelled per flight as ``V = V_open - sag * lag(mean_i u_i ** 1.5)``.

The sim uses ``a_z = 4 * 0.2 N * u / (m g)`` for its nominal mass, i.e. linear in ``u``,
independent of voltage, and 1.88 g at full PWM.

Usage:
    SCIPY_ARRAY_API=1 python -m lsy_drone_racing.analysis.thrust_id \
        --runs_dir=../lsy_flight_logs/runs --out_dir=lsy_drone_racing/analysis/results/thrust_id
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.analysis.flight_log import MOTORS, Flight, load_flight

if TYPE_CHECKING:
    from numpy.typing import NDArray

V_REF = 3.7  # V, nominal single-cell voltage the curve is referred to
G = 9.81
SIM_MASS = 0.0434  # kg, cf21B_500 in crazyflow first_principles params
SIM_THRUST_MAX = 0.8  # N total
SIM_AZ_MAX = SIM_THRUST_MAX / (SIM_MASS * G)


@dataclass
class Samples:
    """Onboard samples of one flight that are usable for the fit."""

    run_id: str
    t: NDArray  # s
    u: NDArray  # (M, 4) motor PWM / 65535
    volt: NDArray  # V
    v_bz: NDArray  # m/s, velocity along body z
    v_h: NDArray  # m/s, speed perpendicular to body z
    az: NDArray  # g, measured specific thrust (acc.z)
    keep: NDArray  # bool mask of samples used in the fit (lag needs the full series)


def first_order_lag(x: NDArray, t: NDArray, tau: float) -> NDArray:
    """Discrete first-order lag along axis 0 (exact for piecewise-constant input)."""
    if tau <= 0:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    alpha = 1.0 - np.exp(-np.diff(t, prepend=t[0]) / tau)
    for k in range(1, len(x)):
        y[k] = y[k - 1] + alpha[k] * (x[k] - y[k - 1])
    return y


def extract(flight: Flight, min_height: float = 0.15) -> Samples | None:
    """Pick in-air, contact-free onboard samples of a flight."""
    if flight.onboard is None:
        return None
    ob, t = flight.onboard, flight.t_onboard
    z = np.interp(t, flight.t_host, flight.pos[:, 2], left=0.0, right=0.0)
    vel = np.stack([np.interp(t, flight.t_host, flight.vel[:, i]) for i in range(3)], 1)
    # Body z-axis from the onboard attitude estimate (degrees, pitch sign as in the firmware).
    rpy = np.deg2rad(
        np.stack([ob["stabilizer.roll"], -ob["stabilizer.pitch"], ob["stabilizer.yaw"]], 1)
    )
    z_body = R.from_euler("xyz", rpy).as_matrix()[:, :, 2]
    u = np.stack([ob[m] for m in MOTORS], 1) / 65535.0
    lateral = np.hypot(ob["acc.x"], ob["acc.y"])
    in_air = (z > min_height) & (t > 0) & (t < flight.t_host[-1])
    keep = in_air & (lateral < 1.0) & (u.min(1) > 0.15)  # no contact spikes or idling motors
    if keep.sum() < 50:
        return None
    return Samples(
        run_id=flight.run_id,
        t=t,
        u=u,
        volt=ob["pm.vbatMV"] / 1000.0,
        v_bz=(v_bz := np.einsum("ij,ij->i", vel, z_body)),
        v_h=np.sqrt(np.maximum((vel**2).sum(1) - v_bz**2, 0.0)),
        az=ob["acc.z"],
        keep=keep,
    )


def predict(params: NDArray, s: Samples, tau: float) -> NDArray:
    """Model specific thrust for all samples of one flight."""
    c, gamma, d, e = params
    drive = np.clip(s.u * (s.volt / V_REF)[:, None], 1e-6, None) ** gamma
    return c * first_order_lag(drive, s.t, tau).sum(1) + d * s.v_bz + e * s.v_h


def fit(samples: list[Samples], tau: float) -> tuple[NDArray, float]:
    """Least-squares fit of (c, gamma, d, e) for a fixed lag; returns params and RMS error."""

    def residuals(p: NDArray) -> NDArray:
        return np.concatenate([(predict(p, s, tau) - s.az)[s.keep] for s in samples])

    res = least_squares(
        residuals, x0=[0.4, 1.5, -0.05, 0.0], bounds=([0, 0.5, -1, -1], [5, 4, 1, 1])
    )
    return res.x, float(np.sqrt(np.mean(res.fun**2)))


def battery_sag(s: Samples) -> tuple[float, float]:
    """Per-flight open-circuit voltage and sag at full load, V = V_open - sag * load."""
    load = first_order_lag((s.u**1.5).mean(1), s.t, 0.05)[s.keep]
    a = np.stack([np.ones_like(load), load], 1)
    (v_open, slope), *_ = np.linalg.lstsq(a, s.volt[s.keep], rcond=None)
    return float(v_open), float(-slope)


def saturated_az(s: Samples) -> tuple[float, float, int]:
    """Median measured a_z and voltage while all four motors are at full PWM for >= 30 ms."""
    full = s.keep & (s.u.min(1) >= 0.99)
    # Require the condition to have held for 3 samples, so the motors had time to spin up.
    held = full & np.roll(full, 1) & np.roll(full, 2)
    if held.sum() == 0:
        return np.nan, np.nan, 0
    return float(np.median(s.az[held])), float(np.median(s.volt[held])), int(held.sum())


def main(
    runs_dir: str = "../lsy_flight_logs/runs",
    out_dir: str = "lsy_drone_racing/analysis/results/thrust_id",
    taus_ms: tuple[int, ...] = (0, 10, 20, 30, 40, 60, 80),
) -> None:
    """Fit the thrust curve on all runs with onboard logs and write a report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for run in sorted(Path(runs_dir).glob("*/deploy_*")):
        try:
            s = extract(load_flight(run))
        except (ValueError, KeyError):
            continue
        if s is not None:
            samples.append(s)
    print(f"{len(samples)} flights with usable onboard data")

    # Lag by grid search, then a hold-out check: fit on even runs, evaluate on odd runs.
    scans = {tau: fit(samples, tau / 1000) for tau in taus_ms}
    tau_ms = min(scans, key=lambda k: scans[k][1])
    params, rms = scans[tau_ms]
    tau = tau_ms / 1000
    train, test = samples[::2], samples[1::2]
    p_train, _ = fit(train, tau)
    test_rms = float(np.sqrt(np.mean(np.concatenate(
        [((predict(p_train, s, tau) - s.az)[s.keep]) ** 2 for s in test]
    ))))  # fmt: skip
    c, gamma, d, e = params

    def az_max(volt: float) -> float:
        return 4 * c * (volt / V_REF) ** gamma

    sags = np.array([battery_sag(s) for s in samples])
    sag = float(np.median(sags[:, 1]))

    per_run = []
    for s in samples:
        sat, sat_v, n_sat = saturated_az(s)
        # Per-flight gain: how much this flight deviates from the common curve.
        gain = float(np.median(s.az[s.keep] / np.maximum(predict(params, s, tau)[s.keep], 1e-3)))
        v_open, run_sag = battery_sag(s)
        per_run.append({
            "volt_open": round(v_open, 3),
            "sag_full_load": round(run_sag, 3),
            "run_id": s.run_id,
            "n_samples": int(s.keep.sum()),
            "volt_start": round(float(s.volt[s.keep][:20].mean()), 3),
            "volt_min": round(float(s.volt[s.keep].min()), 3),
            "az_measured_max_p99": round(float(np.percentile(s.az[s.keep], 99)), 3),
            "az_saturated": None if np.isnan(sat) else round(sat, 3),
            "volt_saturated": None if np.isnan(sat_v) else round(sat_v, 3),
            "n_saturated": n_sat,
            "az_max_model_at_volt_min": round(az_max(float(s.volt[s.keep].min())), 3),
            "gain_vs_common_fit": round(gain, 3),
        })  # fmt: skip

    result = {
        "model": "a_z[g] = c * sum_i lag_tau[(u_i * V / V_ref)^gamma] + d * v_bz + e * v_h",
        "V_ref": V_REF,
        "c": c,
        "gamma": gamma,
        "d_per_mps": d,
        "e_per_mps": e,
        "battery_sag_full_load_V": {
            "median": sag,
            "p10": float(np.percentile(sags[:, 1], 10)),
            "p90": float(np.percentile(sags[:, 1], 90)),
        },
        "volt_open_range": [float(sags[:, 0].min()), float(sags[:, 0].max())],
        "az_max_full_throttle_g_by_volt_open": {
            f"{v:.1f}V": az_max(v - sag) for v in (4.1, 4.0, 3.9, 3.8, 3.7, 3.6, 3.5)
        },
        "tau_s": tau,
        "rms_g": rms,
        "holdout_rms_g": test_rms,
        "lag_scan_rms_g": {str(k): v[1] for k, v in scans.items()},
        "az_max_g": {f"{v:.1f}V": az_max(v) for v in (4.0, 3.7, 3.5, 3.3, 3.1, 2.9)},
        "sim_az_max_g": SIM_AZ_MAX,
        "hover_pwm_at": {
            f"{v:.1f}V": 65535 * (1 / (4 * c)) ** (1 / gamma) * V_REF / v for v in (3.9, 3.6, 3.3)
        },
        "sim_hover_pwm": 65535 * SIM_MASS * G / SIM_THRUST_MAX,
        "runs": per_run,
    }
    (out / "thrust_curve.json").write_text(json.dumps(result, indent=2))
    _plots(samples, params, tau, result, out)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


def _plots(samples: list[Samples], params: NDArray, tau: float, result: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, gamma = params[:2]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # 1) Thrust curve: measured a_z vs mean motor PWM, coloured by voltage, vs sim line.
    ax = axes[0]
    u_all = np.concatenate([s.u.mean(1)[s.keep] for s in samples])
    az_all = np.concatenate([s.az[s.keep] for s in samples])
    v_all = np.concatenate([s.volt[s.keep] for s in samples])
    sc = ax.scatter(u_all * 65535, az_all, c=v_all, s=2, cmap="viridis", alpha=0.4)
    fig.colorbar(sc, ax=ax, label="battery [V]")
    u = np.linspace(0.1, 1, 100)
    for volt, style in ((3.9, "-"), (3.5, "--"), (3.1, ":")):
        ax.plot(u * 65535, 4 * c * (u * volt / V_REF) ** gamma, "k" + style, label=f"fit {volt} V")
    ax.plot(u * 65535, SIM_AZ_MAX * u, "r-", label="sim (linear)")
    ax.set(xlabel="mean motor PWM", ylabel="specific thrust a_z [g]", title="Thrust curve")
    ax.legend(fontsize=8)
    # 2) Max specific thrust at full throttle vs resting battery voltage (sag included).
    ax = axes[1]
    sag = result["battery_sag_full_load_V"]
    volts = np.linspace(3.4, 4.2, 50)
    for key, style in (("median", "k-"), ("p10", "k:"), ("p90", "k:")):
        label = "fit, full PWM, sag median (p10/p90 dotted)" if key == "median" else None
        ax.plot(volts, 4 * c * ((volts - sag[key]) / V_REF) ** gamma, style, label=label)
    ax.axhline(SIM_AZ_MAX, color="r", label="sim")
    runs = result["runs"]
    ax.plot(
        [r["volt_open"] for r in runs],
        [r["az_measured_max_p99"] for r in runs],
        "o",
        ms=4,
        label="measured p99 per flight (lower bound)",
    )
    ax.set(xlabel="battery at rest [V]", ylabel="max a_z [g]", title="Max thrust vs battery")
    ax.legend(fontsize=8)
    # 3) Typical flight (median fit error): measured vs fitted, and voltage.
    errors = [np.sqrt(np.mean((predict(params, s, tau) - s.az)[s.keep] ** 2)) for s in samples]
    s = samples[int(np.argsort(errors)[len(errors) // 2])]
    ax = axes[2]
    ax.plot(s.t, s.az, lw=0.8, label="measured acc.z")
    ax.plot(s.t, np.where(s.t > 0, predict(params, s, tau), np.nan), lw=0.8, label="model")
    ax.set(xlabel="t [s]", ylabel="a_z [g]", title=s.run_id[7:30])
    ax2 = ax.twinx()
    ax2.plot(s.t, s.volt, "g", lw=0.8)
    ax2.set_ylabel("battery [V]", color="g")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "thrust_curve.png", dpi=130)


if __name__ == "__main__":
    fire.Fire(main)
