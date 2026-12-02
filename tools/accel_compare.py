"""Commanded vs. achieved acceleration along body z for one run.

Usage (from the repository root):
    pixi run accel runs/2026-12-01/fixed_gain/deploy_20261201T103607.979340Z_success
    -> reports/analysis/accel_<run>.html (also at http://localhost:8000/analysis/... with `pixi run serve`)

Commanded = collective thrust command / m (m = 43.4 g, the sim mass), i.e. what the sim would give
without drag. Achieved = specific force along body z (thrust plus drag over mass): the
accelerometer acc.z * g (100 Hz) and mocap, the second derivative of position plus gravity along
body z (50 Hz). The scatter uses quasi-steady samples only (command changed by less than 0.5 m/s^2
over the previous 100 ms), so the motor lag does not smear it.

Model curve: what the sim would deliver for the recorded commands with the total thrust capped at
--cap (default 0.67 N): per-motor command min(T_cmd, cap) / 4 held for each control step,
crazyflow's first_principles rotor spin-up/-down for cf21B_500 at 500 Hz, plus its linear body
drag with the drone's measured velocity. All four motors get the same command (attitude torques
ignored). The same model without the cap (0.8 N, as in training) is in the legend, hidden.
The model is also shown as the onboard accelerometer would read it (imu_filter): the firmware
low-pass filters acc.* before logging (BMI088 OSR4, ~145 Hz, then a 2nd-order 30 Hz lpf2p at
1 kHz), which delays it by ~8 ms. Compare timing against the filtered curve.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flight_report as fr  # noqa: E402
from flightlog import ROOT, load_run  # noqa: E402

G, M, DT = 9.81, 0.0434, 0.02
# crazyflow dynamics/first_principles/params.toml, cf21B_500 (the training sim)
RPM2THRUST = (0.0, -3.133427287299859e-7, 4.407354891648379e-10)
ROTOR_DYN = (13.996001897562685, 0.00011093207920685363, 5.933168530682111, 0.00031951312393561264)
THRUST_MIN = 0.02136263065537499  # N per motor
DRAG_ZZ = -0.02477138502714662  # N/(m/s), body z
SIM_HZ = 500
SAT = 65500  # motor PWM counted as saturated
C_CMD, C_IMU, C_MOC = fr.SERIES[0], fr.SERIES[2], fr.SERIES[1]


def rotor_thrust(t_cmd: np.ndarray, cmd: np.ndarray, t_out: np.ndarray, cap: float) -> np.ndarray:
    """Total rotor thrust [N] of crazyflow's rotor model for the collective commands cmd [N] (held per step).

    Matches crazyflow's simulated rotor thrust exactly for the jump-test hops (analysis/jump_sim_step.json).
    """
    a1, a2, d1, d2 = ROTOR_DYN
    k0, k1, k2 = RPM2THRUST
    t = np.arange(t_cmd[0], t_out[-1] + 1 / SIM_HZ, 1 / SIM_HZ)
    i = np.clip(np.searchsorted(t_cmd, t, side="right") - 1, 0, len(t_cmd) - 1)
    f = np.clip(np.minimum(np.nan_to_num(cmd[i]), cap) / 4, THRUST_MIN, cap / 4)
    w_cmd = (-k1 + np.sqrt(k1**2 - 4 * k2 * (k0 - f))) / (2 * k2)
    w = np.empty_like(t)
    w[0] = w_cmd[0]
    for n in range(1, len(t)):
        c, x = w_cmd[n - 1], w[n - 1]
        w[n] = x + (a1 * (c - x) + a2 * (c * c - x * x) if c > x else d1 * (c - x) + d2 * (c * c - x * x)) / SIM_HZ
    return np.interp(t_out, t, 4 * (k0 + k1 * w + k2 * w * w))


def lpf2p(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
    """Crazyflie firmware lpf2p: 2nd-order Butterworth low pass (bilinear), started at steady state."""
    ohm = np.tan(np.pi * fc / fs)
    c = 1 + 2 * np.cos(np.pi / 4) * ohm + ohm**2
    b0 = ohm**2 / c
    a1, a2 = 2 * (ohm**2 - 1) / c, (1 - 2 * np.cos(np.pi / 4) * ohm + ohm**2) / c
    y = np.empty_like(x)
    d1 = d2 = x[0] / (4 * b0)
    for i, v in enumerate(x):
        d0 = v - d1 * a1 - d2 * a2
        y[i] = b0 * (d0 + 2 * d1 + d2)
        d2, d1 = d1, d0
    return y


def imu_filter(t: np.ndarray, y: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    """y [at times t, s] as the logged accelerometer would read it.

    crazyflie-firmware sensors_bmi088_bmp3xx.c (flight mode): BMI088 at 1600 Hz with OSR4 (~145 Hz,
    approximated as 1st order), then lpf2p with 30 Hz cutoff at the 1 kHz sensor rate. The
    accelerometer is ~8 ms late on a step, ~10 ms at its 10 % mark.
    """
    tf = np.arange(t[0], t[-1] + 0.5 / fs, 1 / fs)
    yf = np.interp(tf, t, y)
    alpha = 1 - np.exp(-2 * np.pi * 145 / fs)
    for i in range(1, len(yf)):
        yf[i] = yf[i - 1] + alpha * (yf[i] - yf[i - 1])
    return np.interp(t, tf, lpf2p(yf, fs, 30))


def model_acc(run, sig: dict, cap: float, t: np.ndarray | None = None) -> np.ndarray:
    """Specific force along body z [m/s^2] (default: at the accelerometer times): rotor model + drag, / m."""
    s = run.steps
    t = sig["t_imu"] if t is None else t
    q = np.stack([np.interp(t, s.t, s[f"quat_{a}"]) for a in "xyzw"], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = np.stack([np.interp(t, s.t, s[f"vel_{a}"]) for a in "xyz"], 1)
    v_bz = np.einsum("nj,nj->n", np.stack([fr.quat_matrix(x)[:, 2] for x in q]), v)
    return (rotor_thrust(sig["t_cmd"], sig["cmd"] * M, t, cap) + DRAG_ZZ * v_bz) / M


def box(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.nan_to_num(x), np.ones(n) / n, mode="same")


MOCAP_HALF_WINDOW = 0.1  # s; smoothed mocap: local quadratic fit over +-100 ms


def mocap_acc(t: np.ndarray, pos: np.ndarray, half: float | None) -> np.ndarray:
    """World acceleration from positions at (uneven) times t.

    half=None: three-point second difference for uneven spacing (raw, noisy at speed).
    half=h: second derivative of a least-squares quadratic over |t - t_i| <= h (smoothed).
    """
    acc = np.full_like(pos, np.nan)
    if half is None:
        h0, h1 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
        acc[1:-1] = 2 * ((pos[2:] - pos[1:-1]) / h1[:, None] - (pos[1:-1] - pos[:-2]) / h0[:, None]) / (h0 + h1)[:, None]
        return acc
    lo, hi = np.searchsorted(t, t - half), np.searchsorted(t, t + half, side="right")
    for i in range(len(t)):
        if hi[i] - lo[i] < 5:
            continue
        dt = t[lo[i]:hi[i]] - t[i]
        coef = np.linalg.lstsq(np.stack([np.ones_like(dt), dt, dt**2], 1), pos[lo[i]:hi[i]], rcond=None)[0]
        acc[i] = 2 * coef[2]
    return acc


def signals(run) -> dict:
    s, o = run.steps, run.onboard
    # mocap observation times: obs_ns jitters by ~0.1 ms, the step time t by ~0.7 ms, which a second
    # derivative at 4 m/s turns into tens of m/s^2
    t = (s.t + (s.obs_ns - s.t_ns) / 1e9).to_numpy() if "obs_ns" in s else s.t.to_numpy()
    pos = s[["pos_x", "pos_y", "pos_z"]].to_numpy()
    q = s[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy()
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    body_z = np.stack([fr.quat_matrix(x)[:, 2] for x in q])

    def along_body_z(acc):
        return np.einsum("nj,nj->n", body_z, acc + [0, 0, G])

    a = o.dropna(subset=["acc.z"])
    motors = [o.dropna(subset=[c])[["t", c]] for c in (f"motor.m{i}" for i in range(1, 5))]
    tm = a.t.to_numpy()
    pwm = np.stack([np.interp(tm, m.t, m.iloc[:, 1]) for m in motors], 1) if all(len(m) for m in motors) else None
    return dict(
        t_cmd=s.t.to_numpy(), cmd=s.action_3.to_numpy() / M, z=s.pos_z.to_numpy(),
        t_air=float(s.t[s.pos_z > 0.15].iloc[0]) + 0.3 if (s.pos_z > 0.15).any() else float(s.t.iloc[0]),
        t_moc=t, moc=along_body_z(mocap_acc(t, pos, None)), moc_s=along_body_z(mocap_acc(t, pos, MOCAP_HALF_WINDOW)),
        t_imu=tm, imu=G * a["acc.z"].to_numpy(),
        sat=(pwm >= SAT).any(1) if pwm is not None else np.zeros(len(tm), bool),
    )  # fmt: skip


def sections(run) -> list[tuple[str, float, float]]:
    """Gate-to-gate sections from the gate events."""
    g = run.events[run.events.kind == "gate"]
    t = [float(run.steps.t.iloc[0])] + list(g.t) + [float(run.steps.t.iloc[-1])]
    names = ["start"] + list(g.label)
    return [(f"{a} → {b.split(':')[0]}" if i else f"start → {b.split(':')[0]}", t0, t1)
            for i, (a, b, t0, t1) in enumerate(zip(names, names[1:] + ["end"], t[:-1], t[1:]))]  # fmt: skip


def fig_time(run, sig: dict, cap: float) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.82, 0.18], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=sig["t_cmd"], y=sig["cmd"], name="commanded (thrust ÷ m)", mode="lines",
                             line=dict(color=C_CMD, width=2, shape="hv")), 1, 1)  # fmt: skip
    for labels, vis, width, data in (
        (("", ""), True, 1.5, (sig["imu"], sig["moc"])),
        ((", 100 ms average", f", quadratic fit ±{1000 * MOCAP_HALF_WINDOW:.0f} ms"), False, 2,
         (box(sig["imu"], 10), sig["moc_s"])),
    ):
        fig.add_trace(go.Scatter(x=sig["t_imu"], y=data[0], name=f"achieved, accelerometer{labels[0]}", mode="lines",
                                 visible=vis, line=dict(color=C_IMU, width=width)), 1, 1)  # fmt: skip
        fig.add_trace(go.Scatter(x=sig["t_moc"], y=data[1], name=f"achieved, mocap{labels[1]}", mode="lines",
                                 visible="legendonly" if vis else False,  # raw mocap is noisy: off by default
                                 line=dict(color=C_MOC, width=width, dash="dot")), 1, 1)  # fmt: skip
    # traces 0 command, 1-2 raw, 3-4 smoothed, 5 saturation
    sat_y = np.where(sig["sat"], 1.0, np.nan)
    fig.add_trace(go.Scatter(x=sig["t_imu"], y=sat_y, name="a motor at the PWM limit", mode="lines",
                             line=dict(color=fr.TEXT_2, width=6), hovertemplate="saturated<extra></extra>"), 2, 1)  # fmt: skip
    # traces 6-7: sim model with the cap, and as in training (hidden)
    fig.add_trace(go.Scatter(x=sig["t_imu"], y=sig["model"], name=f"sim model: cap {cap:.2f} N + spin-up + drag",
                             mode="lines", line=dict(color=fr.TEXT, width=2, dash="dash")), 1, 1)  # fmt: skip
    fig.add_trace(go.Scatter(x=sig["t_imu"], y=sig["model_08"], name="sim model as in training (0.80 N)", mode="lines",
                             visible="legendonly", line=dict(color="#9a9a9a", width=2, dash="longdash")), 1, 1)  # fmt: skip
    # trace 8: the capped model through the firmware accelerometer filter (compare timing with this one)
    fig.add_trace(go.Scatter(x=sig["t_imu"], y=sig["model_imu"], name=f"sim model, cap {cap:.2f} N, as the accelerometer reads it (30 Hz filter)",
                             mode="lines", line=dict(color=fr.TEXT, width=1.5)), 1, 1)  # fmt: skip
    for y, label, where in ((G, f"g = {G} m/s²", "bottom left"),
                            (0.8 / M, f"full command 0.80 N ÷ m = {0.8 / M:.1f} m/s²", "top left")):
        fig.add_hline(y=y, line=dict(color=fr.TEXT_2, width=1, dash="dot"), annotation_text=label,
                      annotation_position=where, annotation_font_color=fr.TEXT_2, row=1, col=1)  # fmt: skip
    g = run.events[run.events.kind == "gate"]
    shapes = [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1, line=dict(color=fr.GRID, width=1))
              for t in g.t]  # fmt: skip
    fig.update_layout(shapes=list(fig.layout.shapes) + shapes)
    for t, label in zip(g.t, g.label):
        fig.add_annotation(x=t, y=1, yref="paper", text=html.escape(label.split(": ")[1]), showarrow=False,
                           textangle=-90, xanchor="right", yanchor="top", font=dict(size=10, color=fr.TEXT_2))  # fmt: skip
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=1.0, xanchor="right", y=1.02, yanchor="bottom", showactive=True, active=0,
        buttons=[
            dict(label="raw", method="update", args=[{"visible": [True, True, "legendonly", False, False, True, True, "legendonly", True], "opacity": [1] * 9}]),
            dict(label="smoothed", method="update", args=[{"visible": [True, False, False, True, True, True, True, "legendonly", True], "opacity": [1] * 9}]),
            dict(label="both", method="update", args=[{"visible": [True] * 7 + ["legendonly", True], "opacity": [1, 0.3, 0.3, 1, 1, 1, 1, 1, 1]}]),
        ],
    )])  # fmt: skip
    fig = fr.style(fig, 680)
    fig.update_layout(hovermode="x unified", margin=dict(t=110))
    fig.update_yaxes(title_text="acceleration along body z [m/s²]", range=[-5, 25], row=1, col=1)  # impacts clipped; zoom out to see them
    fig.update_xaxes(range=[float(sig["t_cmd"][0]), float(sig["t_cmd"][-1])])
    fig.update_yaxes(range=[0.5, 1.5], showticklabels=False, showgrid=False, title_text="saturated", row=2, col=1)
    fig.update_xaxes(title_text="t [s] since first control step", row=2, col=1)
    fig.update_traces(hovertemplate="%{y:.1f} m/s²", selector=dict(type="scatter", yaxis="y"))
    return fig


def fig_scatter(sig: dict) -> tuple[go.Figure, dict]:
    t, a = sig["t_imu"], sig["imu"]
    cmd = np.interp(t, sig["t_cmd"], sig["cmd"])
    # quasi-steady: the command varied by less than 0.5 m/s^2 over the previous 100 ms
    lo = np.array([sig["cmd"][(sig["t_cmd"] > x - 0.1) & (sig["t_cmd"] <= x)].min(initial=np.inf) for x in t])
    hi = np.array([sig["cmd"][(sig["t_cmd"] > x - 0.1) & (sig["t_cmd"] <= x)].max(initial=-np.inf) for x in t])
    z = np.interp(t, sig["t_cmd"], sig["z"])
    airborne = (z > 0.15) & (t >= sig["t_air"]) & (t <= sig["t_cmd"][-1])
    k = (hi - lo < 0.5) & np.isfinite(cmd) & np.isfinite(a) & airborne
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=cmd[k], y=a[k], mode="markers", name="quasi-steady samples (accelerometer)",
                               marker=dict(size=5, color=C_IMU, opacity=0.35),
                               hovertemplate="cmd %{x:.1f} → achieved %{y:.1f} m/s²<extra></extra>"))  # fmt: skip
    edges = np.arange(0, 19.5, 1.5)
    mid, med, n = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        b = k & (cmd >= e0) & (cmd < e1)
        if b.sum() >= 10:
            mid.append(np.median(cmd[b]))
            med.append(np.median(a[b]))
            n.append(int(b.sum()))
    fig.add_trace(go.Scatter(x=mid, y=med, mode="lines+markers", name="median per 1.5 m/s² bin",
                             line=dict(color=fr.TEXT, width=2), marker=dict(size=8, color=fr.TEXT),
                             customdata=n, hovertemplate="cmd %{x:.1f} → median %{y:.1f} m/s² (n=%{customdata})<extra></extra>"))  # fmt: skip
    fig.add_trace(go.Scatter(x=[0, 19], y=[0, 19], mode="lines", name="achieved = commanded",
                             line=dict(color=fr.TEXT_2, width=1, dash="dash"), hoverinfo="skip"))  # fmt: skip
    fig = fr.style(fig, 560)
    fig.update_layout(xaxis_title="commanded thrust ÷ m [m/s²]", yaxis_title="achieved, accelerometer [m/s²]")
    fig.update_layout(width=None)
    fig.update_xaxes(range=[0, 20], constrain="domain")
    fig.update_yaxes(range=[0, 20], scaleanchor="x", scaleratio=1, constrain="domain")
    return fig, dict(mid=mid, med=med, n=n, share=float(k.mean()))


def section_table(run, sig: dict) -> str:
    rows = []
    s = run.steps
    for name, t0, t1 in sections(run):
        if t1 - t0 < 0.05:
            continue
        c = (sig["t_cmd"] >= t0) & (sig["t_cmd"] < t1)
        i = (sig["t_imu"] >= t0) & (sig["t_imu"] < t1)
        full = i & (np.interp(sig["t_imu"], sig["t_cmd"], sig["cmd"]) >= 0.78 / M)
        w = s[(s.t >= t0) & (s.t < t1)]
        rows.append({
            "sec": html.escape(name), "t": f"{t0:.2f}–{t1:.2f}", "dur": f"{t1 - t0:.2f}",
            "cmd": f"{sig['cmd'][c].mean():.1f}", "imu": f"{sig['imu'][i].mean():.1f}",
            "full": f"{100 * full.sum() / max(i.sum(), 1):.0f}",
            "fullach": f"{sig['imu'][full].mean():.1f}" if full.sum() >= 5 else "–",
            "fullmod": f"{sig['model'][full].mean():.1f}" if full.sum() >= 5 else "–",
            "mod": f"{sig['model'][i].mean():.1f}",
            "sat": f"{100 * sig['sat'][i].mean():.0f}", "zmin": f"{w.pos_z.min():.2f}",
        })  # fmt: skip
    cols = [("sec", "section"), ("t", "t [s]"), ("dur", "duration [s]"), ("cmd", "mean commanded [m/s²]"),
            ("imu", "mean achieved [m/s²]"), ("mod", "mean model [m/s²]"), ("full", "full command [% of time]"),
            ("fullach", "achieved at full command [m/s²]"), ("fullmod", "model at full command [m/s²]"), ("sat", "motor at limit [% of time]"), ("zmin", "lowest z [m]")]  # fmt: skip
    return fr.table_html(rows, cols, {"t", "dur", "cmd", "imu", "mod", "full", "fullach", "fullmod", "sat", "zmin"})


def fit_stats(sig: dict) -> dict:
    """RMS and mean error of both models against the accelerometer (100 ms average), airborne, impacts excluded."""
    t = sig["t_imu"]
    z = np.interp(t, sig["t_cmd"], sig["z"])
    imu = box(sig["imu"], 10)
    ok = (z > 0.15) & (t >= sig["t_air"]) & (t <= sig["t_cmd"][-1]) & (np.abs(sig["imu"]) < 40)
    full = ok & (np.interp(t, sig["t_cmd"], sig["cmd"]) >= 0.78 / M)
    out = {"share_full": float(full.sum() / max(ok.sum(), 1))}
    for key in ("model", "model_08"):
        m = box(sig[key], 10)
        for name, k in (("all", ok), ("full", full)):
            out[f"{key}_{name}_rms"] = float(np.sqrt(np.mean((m[k] - imu[k]) ** 2)))
            out[f"{key}_{name}_bias"] = float(np.mean(m[k] - imu[k]))
    return out


def fit_html(f: dict, cap: float) -> str:
    rows = [{"m": f"cap {cap:.2f} N + spin-up + drag", **{k: f"{f['model_' + n]:.2f}".replace("+-", "-") for k, n in (
        ("a", "all_rms"), ("ab", "all_bias"), ("f", "full_rms"), ("fb", "full_bias"))}},
        {"m": "as in training (0.80 N)", **{k: f"{f['model_08_' + n]:.2f}" for k, n in (
        ("a", "all_rms"), ("ab", "all_bias"), ("f", "full_rms"), ("fb", "full_bias"))}}]  # fmt: skip
    cols = [("m", "sim model"), ("a", "RMS, airborne [m/s²]"), ("ab", "mean error, airborne [m/s²]"),
            ("f", "RMS at full command [m/s²]"), ("fb", "mean error at full command [m/s²]")]  # fmt: skip
    return ("<h2>How well the sim model fits</h2><p class='muted'>Model minus accelerometer, both averaged over 100 ms, "
            f"while airborne (impacts excluded); full command is {100 * f['share_full']:.0f} % of that time. "
            "A positive mean error means the model is stronger than the drone.</p>"
            + fr.table_html(rows, cols, {"a", "ab", "f", "fb"}))  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run folder, e.g. runs/2026-12-01/fixed_gain/deploy_..._success")
    parser.add_argument("--cap", type=float, default=0.67, help="total thrust cap of the model [N] (default 0.67)")
    args = parser.parse_args()
    run = load_run(Path(args.run).resolve())
    sig = signals(run)
    sig["model"], sig["model_08"] = model_acc(run, sig, args.cap), model_acc(run, sig, 0.8)
    t_fine = np.arange(sig["t_imu"][0], sig["t_imu"][-1], 1e-3)  # filter on a 1 kHz grid, as the firmware does
    sig["model_imu"] = np.interp(sig["t_imu"], t_fine, imu_filter(t_fine, model_acc(run, sig, args.cap, t_fine)))
    fit = fit_stats(sig)
    f1, (f2, st) = fig_time(run, sig, args.cap), fig_scatter(sig)
    full = st["med"][-1] if st["mid"] and st["mid"][-1] > 17 else float("nan")
    run_href = "../" + str(Path(args.run).resolve().relative_to(ROOT / "runs")) + ".html"  # run names contain dots
    body = (
        f"<nav><a href='../index.html'>← all days</a> · <a href='{html.escape(run_href)}'>run page</a></nav>"
        + f"<h1>Commanded vs. achieved acceleration · {html.escape(run.name)}</h1>"
        "<p class='muted'>Commanded = collective thrust command ÷ m (sim mass 43.4 g): the acceleration the sim would "
        "give, without drag. Achieved = acceleration along body z as an accelerometer reads it (thrust plus drag, "
        "divided by mass): onboard accelerometer (100 Hz) and mocap (second derivative of position plus gravity, 50 Hz). "
        "Thin gray lines and rotated labels: gate passes. Bottom strip: a motor at the PWM limit. "
        "Black dashed: the sim model; black solid: the same model as the accelerometer reads it (the firmware "
        "low-pass filters acc at 30 Hz before logging, ~8 ms delay), so compare timing with the solid one. "
        "The y-axis stops at 25 m/s², which clips the floor impact (zoom out to see it). Raw mocap is noisy in "
        "fast flight and starts hidden: click it in the legend, or use “smoothed” (accelerometer: 100 ms average; "
        f"mocap: second derivative of a quadratic fitted to the positions within ±{1000 * MOCAP_HALF_WINDOW:.0f} ms). "
        "Drag a range to zoom, double-click to reset.</p>"
        + fit_html(fit, args.cap)
        + fr.fig_div(f1)
        + "<h2>Command vs. achieved, quasi-steady samples</h2>"
        f"<p class='muted'>Airborne accelerometer samples where the command changed by less than 0.5 m/s² over the previous "
        f"100 ms ({st['share']:.0%} of all samples), so the motor lag does not smear the comparison. Median at full "
        f"command: {full:.1f} m/s² against {0.8 / M:.1f} commanded. The policy rarely holds a mid or low command, "
        "so below full command there are few samples: the lower part of the curve needs a dedicated test.</p>"
        + fr.fig_div(f2)
        + "<h2>Per gate-to-gate section</h2>" + "<div class='scroll'>" + section_table(run, sig) + "</div>"
    )  # fmt: skip
    out = ROOT / "reports/analysis"
    out.mkdir(parents=True, exist_ok=True)
    fr.ensure_js(ROOT / "reports")
    path = out / f"accel_{run.name}.html"
    path.write_text(fr.page(f"Acceleration · {run.name}", body, "../plotly.min.js"))
    print("wrote", path)
    for m_, a_, n_ in zip(st["mid"], st["med"], st["n"]):
        print(f"cmd {m_:5.1f} -> achieved median {a_:5.1f} m/s²  ({a_ / m_:.0%}, n={n_})")


if __name__ == "__main__":
    main()
