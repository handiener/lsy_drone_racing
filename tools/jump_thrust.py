"""Jump test (1 Dec): commanded vs. achieved acceleration along body z, real and simulated.

Usage (from the repository root):
    pixi run jump                         # -> reports/analysis/jump_hop.html (served by `pixi run serve`)
    pixi run jump --share jump_share.html # one self-contained page (plotly from cdn.plot.ly) to share

Achieved = specific force along body z [m/s^2], i.e. (thrust + drag) / m, what an accelerometer
reads. Accelerometer: acc.z * g (100 Hz). Mocap: second derivative of position plus gravity, along
body z (50 Hz). Neither needs the mass. The command is shown as commanded thrust / m with the sim
mass of 43.4 g (the drone weighs 44.0-44.2 g with a pack). The simulated hop (black dashed) comes
from analysis/jump_sim_step.json, written by tools/sim_jump_step.py with the training dynamics,
including crazyflow's linear drag. The sim hops are also shown as the onboard accelerometer reads
them (firmware 30 Hz low-pass, see accel_compare.imu_filter, ~8 ms late on a step); timing is
compared on those.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.offline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flight_report as fr  # noqa: E402
from accel_compare import imu_filter  # noqa: E402
from flightlog import ROOT, find_runs, load_run  # noqa: E402

RUNS = ROOT / "runs/2026-12-01/jump_test"
SIM = ROOT / "analysis/jump_sim_step.json"
ONE_RUN, ONE_JUMP = "deploy_20261201T130706.919413Z", 0
T0, T1 = 4.8, 7.4  # window of the single-hop figure [s]
PRE, POST = 0.3, 0.9  # overlay window around burn start [s]
SPINUP = 0.15  # s excluded at burn start for the plateau mean
G, M, DT = 9.81, 0.0434, 0.02
FULL, BRAKE = 0.8 / M, 0.2 / M  # commanded full thrust and brake thrust / m [m/s^2]
S = fr.SERIES


def box(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.nan_to_num(x), np.ones(n) / n, mode="same")


def signals(run) -> dict:
    """Commanded thrust / m and achieved specific force along body z [m/s^2] of one run."""
    s, o = run.steps, run.onboard
    t = np.arange(s.t.iloc[0], s.t.iloc[-1], DT)
    pos = np.stack([np.interp(t, s.t, s[f"pos_{a}"]) for a in "xyz"], 1)
    q = np.stack([np.interp(t, s.t, s[f"quat_{a}"]) for a in "xyzw"], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    acc = np.full_like(pos, np.nan)
    acc[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) / DT**2
    body_z = np.stack([fr.quat_matrix(x)[:, 2] for x in q])
    mocap = np.einsum("nj,nj->n", body_z, acc + [0, 0, G])
    a = o.dropna(subset=["acc.z"])
    imu = G * a["acc.z"].to_numpy()
    vb = o.dropna(subset=["vbat_v"])
    return dict(
        t_cmd=s.t.to_numpy(), cmd=s.action_3.to_numpy() / M,
        t_moc=t, moc=mocap, moc_s=box(mocap, 5),  # 100 ms
        t_imu=a.t.to_numpy(), imu=imu, imu_s=box(imu, 10),  # 100 ms
        t_vb=vb.t.to_numpy(), vb=vb.vbat_v.to_numpy(),
    )  # fmt: skip


def phases(run) -> list[tuple[float, str | None, int]]:
    s = run.steps
    ch = s[s.policy_phase != s.policy_phase.shift()]
    out = [(float(t), p, int(j)) for t, p, j in zip(ch.t, ch.policy_phase, ch.policy_jump)]
    return out + [(float(s.t.iloc[-1]), None, -1)]


def crossing(t: np.ndarray, y: np.ndarray, level: float, start: float, rising: bool) -> float:
    """Seconds from start until y first reaches level (NaN if never)."""
    idx = np.flatnonzero((t >= start) & ((y >= level) if rising else (y <= level)))
    return float(t[idx[0]] - start) if len(idx) else float("nan")


def collect_hops() -> list[dict]:
    hops = []
    for path in find_runs(RUNS):
        run = load_run(path)
        if not len(run.steps):
            continue
        sig = signals(run)
        s, ph = run.steps, phases(run)
        for (ta, name, jump), (tb, _, _) in zip(ph[:-1], ph[1:]):
            if name != "burn":
                continue
            ti, imu = sig["t_imu"], sig["imu"]

            def mean(tt, y, a, b):
                return float(np.mean(y[(tt >= a) & (tt < b)]))

            hover_rows = s[(s.policy_phase == "hover") & (s.policy_jump == jump)]
            hv0 = hover_rows.t.iloc[0] + 0.5 * (hover_rows.t.iloc[-1] - hover_rows.t.iloc[0])  # 2nd half
            hover_cmd = mean(sig["t_cmd"], sig["cmd"], hv0, ta)
            hover_imu = mean(ti, imu, hv0, ta)
            pre = mean(ti, imu, ta - 0.2, ta)
            plateau = mean(ti, imu, ta + SPINUP, tb)  # tb is the first brake step
            top = mean(ti, imu, tb - 0.06, tb)
            start = mean(ti, imu, ta + SPINUP, ta + SPINUP + 0.05)
            vz = np.gradient(s.pos_z.to_numpy(), s.t.to_numpy())
            hops.append(dict(
                run=run, name=f"{run.meta['started_utc'][11:16]} hop {jump + 1}", t_burn=ta, burn_s=tb - ta,
                sig=sig, win=lambda tt, ta=ta: (tt >= ta - PRE) & (tt <= ta + POST),
                cmd=mean(sig["t_cmd"], sig["cmd"], ta + SPINUP, tb), imu=plateau,
                moc=mean(sig["t_moc"], sig["moc"], ta + SPINUP, tb),
                imu_peak=float(np.max(sig["imu_s"][(ti >= ta) & (ti <= tb)])),
                hover_cmd=hover_cmd, hover_gain=hover_imu / hover_cmd,
                rise63=crossing(ti, imu, pre + 0.63 * (plateau - pre), ta, True),
                rise90=crossing(ti, imu, pre + 0.9 * (plateau - pre), ta, True),
                fall63=crossing(ti, imu, top - 0.63 * (top - BRAKE), tb, False),
                start=start, end=top, vz_end=float(np.interp(tb, s.t, vz)),
                vb_pre=mean(sig["t_vb"], sig["vb"], ta - 0.5, ta),
                vb_min=float(np.min(sig["vb"][(sig["t_vb"] >= ta) & (sig["t_vb"] <= tb)])),
            ))  # fmt: skip
    return hops


def load_sim() -> dict | None:
    if not SIM.exists():
        return None
    sim = json.loads(SIM.read_text())
    sim_metrics(sim)
    for key in ("capped", "fixed_gain"):
        if key in sim:
            sim_metrics(sim[key])
    return sim


def sim_metrics(sim: dict) -> None:
    """Command in m/s^2 and the same burn metrics as for the real hops, in place."""
    t, a, tb = np.asarray(sim["t"]), np.asarray(sim["acc"]), sim["t_brake"]
    sim["cmd"] = np.asarray(sim["cmd"]) / sim["mass"]

    def mean(lo, hi):
        return float(a[(t >= lo) & (t < hi)].mean())

    pre, plateau, top = mean(-0.2, 0), mean(SPINUP, tb), mean(tb - 0.06, tb)
    sim["rise63"] = crossing(t, a, pre + 0.63 * (plateau - pre), 0.0, True)
    sim["rise90"] = crossing(t, a, pre + 0.9 * (plateau - pre), 0.0, True)
    sim["fall63"] = crossing(t, a, top - 0.63 * (top - BRAKE), tb, False)
    sim["plateau"], sim["start"], sim["end"] = plateau, mean(SPINUP, SPINUP + 0.05), top
    # timing as the accelerometer would read it (firmware low pass), comparable to the real hops
    af = sim["acc_imu"] = imu_filter(t, a)
    pre_f, plat_f, top_f = (float(af[(t >= lo) & (t < hi)].mean()) for lo, hi in ((-0.2, 0), (SPINUP, tb), (tb - 0.06, tb)))
    sim["rise63_imu"] = crossing(t, af, pre_f + 0.63 * (plat_f - pre_f), 0.0, True)
    sim["rise90_imu"] = crossing(t, af, pre_f + 0.9 * (plat_f - pre_f), 0.0, True)
    sim["fall63_imu"] = crossing(t, af, top_f - 0.63 * (top_f - BRAKE), tb, False)
    sim["vz_end"] = float(np.interp(tb, t, sim["vz_body"]))


def hlines(fig: go.Figure, cap_label: str) -> None:
    for y, label in ((G, f"hover: g = {G} m/s²"), (FULL, cap_label)):
        fig.add_hline(y=y, line=dict(color=fr.TEXT_2, width=1, dash="dot"), annotation_text=label,
                      annotation_position="bottom right", annotation_font_color=fr.TEXT_2)  # fmt: skip


def fig_one_hop(one: dict) -> go.Figure:
    run, sig = one["run"], one["sig"]
    fig = go.Figure()
    shade = {"burn": "rgba(244,114,48,0.10)", "brake": "rgba(37,125,224,0.08)"}
    ph = phases(run)
    for (ta, name, _), (tb, _, _) in zip(ph[:-1], ph[1:]):
        if tb < T0 or ta > T1:
            continue
        fig.add_vrect(x0=max(ta, T0), x1=min(tb, T1), fillcolor=shade.get(name, "rgba(0,0,0,0)"), line_width=0,
                      annotation_text=name, annotation_position="top left", annotation_font_color=fr.TEXT_2)  # fmt: skip

    def w(tt):
        return (tt >= T0) & (tt <= T1)

    fig.add_trace(go.Scatter(x=sig["t_cmd"][w(sig["t_cmd"])], y=sig["cmd"][w(sig["t_cmd"])], name="commanded thrust ÷ m",
                             mode="lines", line=dict(color=S[0], width=2, shape="hv")))  # fmt: skip
    for suffix, label_suffix, visible, width in (("", "", True, 2), ("_s", ", 100 ms smoothing", False, 2.5)):
        for key, label, color, t_key in (("moc", "mocap", S[1], "t_moc"), ("imu", "accelerometer", S[2], "t_imu")):
            tt = sig[t_key]
            fig.add_trace(go.Scatter(x=tt[w(tt)], y=sig[key + suffix][w(tt)], name=f"achieved ({label}{label_suffix})",
                                     mode="lines", visible=visible, line=dict(color=color, width=width)))  # fmt: skip
    # traces: 0 command, 1-2 raw, 3-4 smoothed
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=1.0, xanchor="right", y=1.02, yanchor="bottom", showactive=True, active=0,
        buttons=[
            dict(label="raw", method="update", args=[{"visible": [True, True, True, False, False], "opacity": [1] * 5}]),
            dict(label="smoothed (100 ms)", method="update", args=[{"visible": [True, False, False, True, True], "opacity": [1] * 5}]),
            dict(label="both", method="update", args=[{"visible": [True] * 5, "opacity": [1, 0.35, 0.35, 1, 1]}]),
        ],
    )])  # fmt: skip
    hlines(fig, f"full command 0.80 N ÷ m = {FULL:.1f} m/s²")
    fig = fr.style(fig, 600)
    fig.update_layout(hovermode="x unified", xaxis_title="t [s] since first control step", yaxis_title="acceleration along body z [m/s²]",
                      margin=dict(t=110))  # fmt: skip
    fig.update_traces(hovertemplate="%{y:.2f} m/s²")
    return fig


def fig_overlay(hops: list[dict], sim: dict | None) -> go.Figure:
    ov = go.Figure()
    lo, hi = min(h["burn_s"] for h in hops), max(h["burn_s"] for h in hops)
    ov.add_vrect(x0=0, x1=hi, fillcolor="rgba(244,114,48,0.06)", line_width=0, annotation_text=f"burns ({lo:.2f}–{hi:.2f} s)",
                 annotation_position="top left", annotation_font_color=fr.TEXT_2)  # fmt: skip
    signals_ = [("imu", "t_imu", "accelerometer"), ("imu_s", "t_imu", "accelerometer, 100 ms"),
                ("moc", "t_moc", "mocap"), ("moc_s", "t_moc", "mocap, 100 ms")]  # fmt: skip
    for i, h in enumerate(hops):
        sig, tc = h["sig"], h["sig"]["t_cmd"]
        ov.add_trace(go.Scatter(x=tc[h["win"](tc)] - h["t_burn"], y=sig["cmd"][h["win"](tc)], mode="lines",
                                name=f"{h['name']} command", legendgroup=h["name"], showlegend=False,
                                line=dict(color=S[i % len(S)], width=1.2, dash="dot", shape="hv"),
                                hovertemplate=f"{h['name']} command %{{y:.2f}} m/s²<extra></extra>"))  # fmt: skip
    for k, (key, t_key, label) in enumerate(signals_):
        for i, h in enumerate(hops):
            sig, tt = h["sig"], h["sig"][t_key]
            ov.add_trace(go.Scatter(
                x=tt[h["win"](tt)] - h["t_burn"], y=sig[key][h["win"](tt)], mode="lines", visible=k == 0,
                name=f"{h['name']} ({h['vb_pre']:.2f} V)", legendgroup=h["name"],
                line=dict(color=S[i % len(S)], width=2), hovertemplate=f"{h['name']} {label} %{{y:.2f}} m/s²<extra></extra>",
            ))  # fmt: skip
    extra = []
    if sim:
        st, sT, sc = (np.asarray(sim[k]) for k in ("t", "acc", "cmd"))
        sw = (st >= -PRE) & (st <= POST)
        ov.add_trace(go.Scatter(x=st[sw], y=sT[sw], mode="lines", name="sim incl. drag (training dynamics)", legendgroup="sim",
                                line=dict(color=fr.TEXT, width=2.5, dash="dash"),
                                hovertemplate="sim %{y:.2f} m/s²<extra></extra>"))  # fmt: skip
        ov.add_trace(go.Scatter(x=st[sw], y=sc[sw], mode="lines", name="sim command", legendgroup="sim", showlegend=False,
                                line=dict(color=fr.TEXT, width=1, dash="dot", shape="hv"),
                                hovertemplate="sim command %{y:.2f} m/s²<extra></extra>"))  # fmt: skip
        ov.add_trace(go.Scatter(x=st[sw], y=np.asarray(sim["acc_imu"])[sw], mode="lines", legendgroup="simimu",
                                name="sim incl. drag, as the accelerometer reads it (30 Hz filter)",
                                line=dict(color=fr.TEXT, width=1.5), hovertemplate="sim, filtered %{y:.2f} m/s²<extra></extra>"))  # fmt: skip
        extra = [True, True, True]
        if "capped" in sim:
            c = sim["capped"]
            ct, ca = np.asarray(c["t"]), np.asarray(c["acc"])
            cw = (ct >= -PRE) & (ct <= POST)
            ov.add_trace(go.Scatter(x=ct[cw], y=ca[cw], mode="lines", name=f"sim, thrust capped at {c['cap']:.2f} N",
                                    legendgroup="simcap", line=dict(color=fr.TEXT_2, width=2.5, dash="dashdot"),
                                    hovertemplate=f"sim capped {c['cap']:.2f} N %{{y:.2f}} m/s²<extra></extra>"))  # fmt: skip
            ov.add_trace(go.Scatter(x=ct[cw], y=np.asarray(c["acc_imu"])[cw], mode="lines", legendgroup="simcapimu",
                                    name=f"sim, capped at {c['cap']:.2f} N, as the accelerometer reads it",
                                    line=dict(color=fr.TEXT_2, width=1.5),
                                    hovertemplate=f"sim capped, filtered %{{y:.2f}} m/s²<extra></extra>"))  # fmt: skip
            extra += [True, True]
        if "fixed_gain" in sim:
            c = sim["fixed_gain"]
            ct, ca = np.asarray(c["t"]), np.asarray(c["acc"])
            cw = (ct >= -PRE) & (ct <= POST)
            ov.add_trace(go.Scatter(x=ct[cw], y=ca[cw], mode="lines", name="sim, fixed_gain training model (max 0.744 N)",
                                    legendgroup="simfixed", line=dict(color="#9a9a9a", width=2.5, dash="longdash"),
                                    hovertemplate="sim fixed_gain %{y:.2f} m/s²<extra></extra>"))  # fmt: skip
            extra.append(True)
    n = len(hops)

    def vis(k):
        return [True] * n + [kk == k for kk in range(len(signals_)) for _ in range(n)] + extra

    ov.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=1.0, xanchor="right", y=1.02, yanchor="bottom", showactive=True, active=0,
        buttons=[dict(label=label, method="update", args=[{"visible": vis(k)}]) for k, (_, _, label) in enumerate(signals_)],
    )])  # fmt: skip
    hlines(ov, f"full command {FULL:.1f} m/s²")
    ov = fr.style(ov, 620)
    ov.update_layout(hovermode="x unified", xaxis_title="t [s] since burn start", yaxis_title="acceleration along body z [m/s²]",
                     margin=dict(t=110, r=230), legend=dict(title=dict(text="hop (vbat before burn)"), orientation="v",
                     yref="paper", y=1, yanchor="top", x=1.01, xanchor="left"))  # fmt: skip
    return ov


def hop_table(hops: list[dict], sim: dict | None) -> str:
    ms = lambda x: "–" if np.isnan(x) else f"{1000 * x:.0f}"  # noqa: E731
    msf = lambda d, k: f"{ms(d[k + '_imu'])} ({ms(d[k])})"  # noqa: E731  sim: as the accelerometer reads it (unfiltered)
    rows = [{
        "hop": html.escape(h["name"]), "run": html.escape(h["run"].name[7:22]),
        "hover": f"{h['hover_cmd']:.2f} ({h['hover_gain']:.2f})", "burn": f"{h['burn_s']:.2f}",
        "imu": f"{h['imu']:.1f} ({h['imu'] / h['cmd']:.0%})", "moc": f"{h['moc']:.1f} ({h['moc'] / h['cmd']:.0%})",
        "drop": f"{h['start']:.1f} → {h['end']:.1f}", "vz": f"{h['vz_end']:.1f}",
        "r63": ms(h["rise63"]), "r90": ms(h["rise90"]), "f63": ms(h["fall63"]),
        "vb": f"{h['vb_pre']:.2f} → {h['vb_min']:.2f}",
    } for h in hops]  # fmt: skip
    if sim:
        rows.append({"hop": "sim incl. drag", "run": "crazyflow", "hover": f"{G:.2f} (1.00)", "burn": f"{sim['t_brake']:.2f}",
                     "imu": f"{sim['plateau']:.1f} ({sim['plateau'] / FULL:.0%})", "moc": "",
                     "drop": f"{sim['start']:.1f} → {sim['end']:.1f}", "vz": f"{sim['vz_end']:.1f}", "r63": msf(sim, "rise63"),
                     "r90": msf(sim, "rise90"), "f63": msf(sim, "fall63"), "vb": ""})  # fmt: skip
        if "capped" in sim:
            c = sim["capped"]
            rows.append({"hop": f"sim, capped {c['cap']:.2f} N", "run": "crazyflow", "hover": f"{G:.2f} (1.00)",
                         "burn": f"{c['t_brake']:.2f}", "imu": f"{c['plateau']:.1f} ({c['plateau'] / FULL:.0%})", "moc": "",
                         "drop": f"{c['start']:.1f} → {c['end']:.1f}", "vz": f"{c['vz_end']:.1f}", "r63": msf(c, "rise63"),
                         "r90": msf(c, "rise90"), "f63": msf(c, "fall63"), "vb": ""})  # fmt: skip
        if "fixed_gain" in sim:
            c = sim["fixed_gain"]
            rows.append({"hop": "sim, fixed_gain model", "run": "crazyflow", "hover": f"{G / c['tc_gain']:.2f} (0.93)",
                         "burn": f"{c['t_brake']:.2f}", "imu": f"{c['plateau']:.1f} ({c['plateau'] / FULL:.0%})", "moc": "",
                         "drop": f"{c['start']:.1f} → {c['end']:.1f}", "vz": f"{c['vz_end']:.1f}", "r63": msf(c, "rise63"),
                         "r90": msf(c, "rise90"), "f63": msf(c, "fall63"), "vb": ""})  # fmt: skip
    cols = [("hop", "hop"), ("run", "run"), ("hover", "hover cmd ÷ m [m/s²] (achieved/cmd)"), ("burn", "burn [s]"),
            ("imu", "burn plateau, accel. [m/s²]"), ("moc", "burn plateau, mocap [m/s²]"),
            ("drop", "start → end of burn, accel. [m/s²]"), ("vz", "climb speed at burn end [m/s]"),
            ("r63", "rise 63 % [ms]"), ("r90", "rise 90 % [ms]"), ("f63", "fall 63 % [ms]"),
            ("vb", "vbat before → min in burn [V]")]  # fmt: skip
    num = {"hover", "burn", "imu", "moc", "drop", "vz", "r63", "r90", "f63", "vb"}
    return "<div class='scroll'>" + fr.table_html(rows, cols, num) + "</div>"


def findings(hops: list[dict], sim: dict) -> dict:
    morning = [h for h in hops if h["name"] < "12"]
    afternoon = [h for h in hops if h["name"] >= "12"]
    rng = lambda xs, f="{:.1f}": f"{f.format(min(xs))}–{f.format(max(xs))}"  # noqa: E731
    drag = -sim["drag_zz"] / sim["mass"]  # m/s^2 per m/s of climb speed
    return dict(
        plateau=rng([h["imu"] for h in hops]), share=rng([h["imu"] / h["cmd"] for h in hops], "{:.0%}"),
        sim=f"{sim['plateau']:.1f}", sim_share=f"{sim['plateau'] / FULL:.0%}", full=f"{FULL:.1f}",
        hover_m=rng([h["hover_gain"] for h in morning], "{:.2f}"), hover_a=rng([h["hover_gain"] for h in afternoon], "{:.2f}"),
        hover_cmd_m=rng([h["hover_cmd"] for h in morning]), hover_cmd_a=rng([h["hover_cmd"] for h in afternoon]),
        rise63=f"{1000 * np.nanmedian([h['rise63'] for h in hops]):.0f}",
        rise90=f"{1000 * np.nanmedian([h['rise90'] for h in hops]):.0f}",
        sim63=f"{1000 * sim['rise63_imu']:.0f}", sim90=f"{1000 * sim['rise90_imu']:.0f}",
        fall63=f"{1000 * np.nanmedian([h['fall63'] for h in hops]):.0f}", simf63=f"{1000 * sim['fall63_imu']:.0f}",
        cap63i=f"{1000 * sim['capped']['rise63_imu']:.0f}" if "capped" in sim else "–",
        drop_a=rng([h["start"] - h["end"] for h in afternoon]), vz_a=rng([h["vz_end"] for h in afternoon]),
        drop_sim=f"{sim['start'] - sim['end']:.1f}", vz_sim=f"{sim['vz_end']:.1f}",
        drag=f"{drag:.2f}", drag_n=f"{-sim['drag_zz']:.4f}", n=len(hops),
        **capped_findings(hops, sim),
    )  # fmt: skip


def burn_rms(h: dict, sim: dict) -> float:
    """RMS between a real burn (raw accelerometer) and a sim trace, from 0.1 s after burn start to burn end."""
    sig, ta = h["sig"], h["t_burn"]
    t = sig["t_imu"] - ta
    k = (t >= 0.1) & (t <= min(h["burn_s"], sim["t_brake"]))
    model = np.interp(t[k], np.asarray(sim["t"]), np.asarray(sim["acc"]))
    return float(np.sqrt(np.mean((sig["imu"][k] - model) ** 2)))


def capped_findings(hops: list[dict], sim: dict) -> dict:
    if "capped" not in sim:
        return {}
    c = sim["capped"]
    return dict(
        cap=f"{c['cap']:.2f}", cap_plateau=f"{c['plateau']:.1f}", cap_vz=f"{c['vz_end']:.1f}",
        cap_drop=f"{c['start'] - c['end']:.1f}", cap63=f"{1000 * c['rise63']:.0f}",
        rms_cap=f"{np.median([burn_rms(h, c) for h in hops]):.1f}", rms_sim=f"{np.median([burn_rms(h, sim) for h in hops]):.1f}",
        **({} if "fixed_gain" not in sim else dict(
            fg_plateau=f"{sim['fixed_gain']['plateau']:.1f}", fg_vz=f"{sim['fixed_gain']['vz_end']:.1f}",
            rms_fg=f"{np.median([burn_rms(h, sim['fixed_gain']) for h in hops]):.1f}")),
    )  # fmt: skip


SHARE_CSS = """
/* VOICE  engineering datasheet: exact, quiet, numbers first
   IDEA   a test report sheet for one bench test: verdict strip, key figures, then the traces
   PICTURE the overlay of all burns against the simulated hop
   COLOUR white sheet, cobalt title strip, black ink; plot colours carry the data
   TYPE   Space Grotesk headings, Inter text; LAYOUT one column, figures full width */
:root{color-scheme:light;--ink:#111;--muted:#555;--cobalt:#1240e0;--pale:#eef2ff;--line:#e3e3e3}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:#fff;color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.strip{background:var(--cobalt);color:#fff;padding:clamp(22px,3vw,40px) max(5vw,16px)}
.strip h1{font:600 clamp(26px,3.6vw,44px)/1.08 "Space Grotesk",Inter,sans-serif;margin:0 0 10px;text-wrap:balance;max-width:28ch}
.strip p{margin:0;max-width:70ch;opacity:.92}
.band{padding:clamp(20px,3vw,40px) max(5vw,16px);max-width:1400px;margin:0 auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px;margin:0}
.kpi{background:var(--pale);padding:14px 16px}
.kpi b{display:block;font:600 clamp(24px,2.6vw,32px)/1.1 "Space Grotesk",Inter,sans-serif}
.kpi span{color:var(--muted);font-size:14px}
h2{font:600 22px/1.2 "Space Grotesk",Inter,sans-serif;margin:34px 0 8px}
.muted{color:var(--muted)} ul{padding-left:1.2em;max-width:80ch} li{margin:4px 0}
.scroll{overflow-x:auto} table{border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:5px 12px 5px 0;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600} td.num{text-align:right;font-variant-numeric:tabular-nums}
.plotly-graph-div{max-width:100%}
"""


def share_page(f: dict, body_figs: str, table: str) -> str:
    js = plotly.offline.get_plotlyjs_version()
    kpis = "".join(f"<div class='kpi'><b>{v}</b><span>{k}</span></div>" for v, k in (
        (f"{f['plateau']} m/s²", f"real, {f['n']} burns at full command ({f['share']} of {f['full']} m/s²); sim incl. drag {f['sim']} m/s² ({f['sim_share']})"),
        (f"{f['cap_plateau']} m/s²", f"sim with the thrust capped at {f['cap']} N; median RMS to the real burns {f['rms_cap']} m/s² (fixed_gain model {f['rms_fg']}, uncapped sim {f['rms_sim']})"),
        (f"{f['rise63']} ms", f"median rise to 63 % of the burn level; sim {f['sim63']} ms"),
        (f"{f['drop_a']} m/s²", f"fall during an afternoon burn; sim {f['drop_sim']} m/s², mostly drag"),
    ))  # fmt: skip
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Jump test: acceleration</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-{js}.min.js" charset="utf-8"></script>
<style>{SHARE_CSS}</style></head><body>
<header class="strip"><h1>At full thrust the real drone accelerates at {f['plateau']} m/s², the sim at {f['sim']} m/s²</h1>
<p>Jump test on 1 Dec 2026, drone 2 (cf21B_500): hover, full-thrust burn, brake. Acceleration along body z (specific force, what an accelerometer reads: thrust plus air drag, divided by mass) from the onboard accelerometer and from mocap, compared with the command and with the same hop in crazyflow using the training dynamics, drag included. Motor response and drag match the sim; the top-end thrust does not.</p></header>
<main class="band">
<div class="kpis">{kpis}</div>
<h2>What it shows</h2>
<ul>
<li><b>Full thrust is the gap.</b> The command of 0.80 N would give {f['full']} m/s² without drag. The sim, drag included, reaches {f['sim']} m/s² over the burn; the real drone {f['plateau']} m/s² ({f['share']}). Accelerometer and mocap agree, so it is the drone, not the sensor.</li>
<li><b>Capping the sim's thrust at {f['cap']} N reproduces the burns.</b> The cap is the best fit to the 8 hops (fitted range 0.645–0.690 N). In crazyflow, each motor's force is clipped at {f['cap']} N / 4 in the force-torque stage; everything else is as in training, including drag. The capped hop levels off at {f['cap_plateau']} m/s², climbs to {f['cap_vz']} m/s by the end of the burn (real afternoon hops {f['vz_a']} m/s) and drops by {f['cap_drop']} m/s² during the burn (real {f['drop_a']} m/s²: the battery sags on top of the drag). Its median RMS to the real burns is {f['rms_cap']} m/s², against {f['rms_sim']} m/s² for the uncapped sim. A single cap does not capture the battery: the best cap falls from about 0.70 N in the first hop of a pack to 0.64 N in the third.</li>
<li><b>The fixed_gain training model is still too strong at full thrust.</b> It scales the whole thrust curve by 0.93 (firmware motor chain, 4.2 V, no sag), so a full command of 0.80 N gives at most 0.744 N. In the same hop it reaches {f['fg_plateau']} m/s² and {f['fg_vz']} m/s by the end of the burn; median RMS to the real burns {f['rms_fg']} m/s². In hover it is 7 % too weak, where the real afternoon drone is within 1–3 % of the command. The data call for the opposite shape: exact up to mid thrust, capped at the top.</li>
<li><b>The motors respond as fast as in the sim, or faster.</b> The firmware low-pass filters the accelerometer at 30 Hz before logging it, which delays it by ~8 ms, so the sim is compared as the accelerometer would read it (solid black and gray lines). Relative to its own burn level, the real acceleration reaches 63 % after a median {f['rise63']} ms and 90 % after {f['rise90']} ms; the filtered sim needs {f['sim63']} / {f['sim90']} ms (capped {f['cap63i']} ms to 63 %). After the brake command it falls 63 % of the way in {f['fall63']} ms, the filtered sim in {f['simf63']} ms. The real response starts within the 10 ms log resolution of the filtered sim: the extra ~10 ms that the unfiltered comparison suggested is the sensor filter. What the sim does lack is the age of the mocap pose (~5–10 ms) and the radio (0–5 ms), less than one 20 ms control step.</li>
<li><b>The fall during a burn is mostly air drag.</b> The sim has linear drag along body z ({f['drag_n']} N per m/s, i.e. {f['drag']} m/s² per m/s of climb). Over a burn, the sim's acceleration drops by {f['drop_sim']} m/s² while it climbs to {f['vz_sim']} m/s; the real drone's drops by {f['drop_a']} m/s² while climbing to {f['vz_a']} m/s. At the real climb speed, the sim's drag accounts for about 0.8 m/s² of that; the rest, up to ~0.7 m/s² in the 2nd and 3rd hops, is not explained (battery, rotor inflow at climb speed, or the drag being larger than fitted).</li>
<li><b>The battery lowers the level from hop to hop.</b> The burn level drops by 0.4–0.7 m/s² per hop in both afternoon runs, with the voltage before the burn. Within a burn the voltage stays flat after the first step.</li>
<li><b>The morning hardware was weaker at mid throttle.</b> Same controller, firmware and PWM mapping, but holding hover took a command of {f['hover_cmd_m']} m/s² (thrust ÷ m) in the morning against {f['hover_cmd_a']} m/s² in the afternoon. At full throttle the motors are near their limit in both, so the burns end up similar. Which pack flew in the afternoon, and whether props were changed, is not logged.</li>
</ul>
<p class="muted">What this means for training: at full command the sim gives 2–3 m/s² more acceleration than the real drone, i.e. 0.08–0.14 N of thrust. Modelling the top-end thrust (lower as the battery runs down) matters more than motor lag or drag, which the sim already models well. The measured accelerations do not depend on the mass; only the command line (thrust ÷ m) uses the sim mass of 43.4 g, and the drone weighs 44.0–44.2 g with a pack (under 2 % difference).</p>
{body_figs}
<h2>Per hop</h2>{table}
<p class="muted">Burn level (plateau) = mean from {SPINUP:.2f} s after burn start to burn end; start → end = the first 50 ms and the last 60 ms of that window. Rise and fall times on the raw accelerometer (100 Hz); for the sim as the accelerometer would read it (30 Hz firmware filter), unfiltered in brackets. Rise relative to each burn's own level, fall towards the brake command (0.2 N ÷ m = {BRAKE:.1f} m/s²). Hover columns: the second half of the hover before each burn. The morning burns were 0.3 s long and were still rising when they ended.</p>
</main>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", help="also write a self-contained page to this path")
    args = parser.parse_args()
    hops = collect_hops()
    sim = load_sim()
    one = next(h for h in hops if h["run"].name == ONE_RUN and h["name"].endswith(f"hop {ONE_JUMP + 1}"))
    f1, f2 = fig_one_hop(one), fig_overlay(hops, sim)
    table = hop_table(hops, sim)
    for h in hops:
        print(f"{h['name']:12s} hover {h['hover_cmd']:.2f} ({h['hover_gain']:.2f})  plateau {h['imu']:.2f} m/s^2  "
              f"rise63 {1000 * h['rise63']:.0f} ms  vbat {h['vb_pre']:.2f}->{h['vb_min']:.2f}")  # fmt: skip

    intro_one = (f"<h2>One hop: {ONE_RUN}, hop {ONE_JUMP + 1}</h2><p class='muted'>Buttons above the plot switch "
                 "between raw and 100 ms smoothed achieved acceleration.</p>")  # fmt: skip
    intro_ov = (f"<h2>All {len(hops)} burns overlaid</h2><p class='muted'>Aligned at burn start. Solid: achieved "
                "acceleration along body z (signal chosen with the buttons); dotted: each hop's commanded thrust ÷ m. Black "
                "dashed: the same hop in crazyflow with the training dynamics (first_principles, cf21B_500: rotor spin-up and "
                "spin-down per motor, linear drag, no command delay), 0.5 s burn, as an accelerometer would read it. Gray dash-dot: the same sim with each motor's force clipped so the total "
                "thrust tops out at 0.67 N. Light gray long dashes: the fixed_gain training model (thrust curve × 0.93, "
                "max 0.744 N; its hover command is raised to hold the weight). Click a hop in the legend to hide it. The morning hops (08:51, 08:59) "
                "used two different battery packs.</p>")  # fmt: skip
    out = ROOT / "reports/analysis"
    out.mkdir(parents=True, exist_ok=True)
    fr.ensure_js(ROOT / "reports")
    local = (f"<nav><a href='../index.html'>← all days</a> · <a href='../2026-12-01/jump_test/{ONE_RUN}.html'>run page</a></nav>"
             "<h1>Jump test: commanded vs. achieved acceleration</h1><p class='muted'>Achieved = specific force along body z "
             "(thrust plus drag, divided by mass). Accelerometer: acc.z · g (100 Hz). Mocap: second derivative of position "
             "plus gravity, along body z (50 Hz). Command: thrust ÷ m with the sim mass of "
             f"{M * 1000:.1f} g (measured 44.0–44.2 g). Numbers use raw data.</p>"
             + intro_one + fr.fig_div(f1) + intro_ov + fr.fig_div(f2) + "<h2>Per hop</h2>" + table)  # fmt: skip
    (out / "jump_hop.html").write_text(fr.page("Jump test: acceleration", local, "../plotly.min.js"))
    print("wrote", out / "jump_hop.html")
    if args.share:
        figs = intro_ov + fr.fig_div(f2) + intro_one + fr.fig_div(f1)
        Path(args.share).write_text(share_page(findings(hops, sim), figs, table))  # needs the sim data
        print("wrote", args.share)


if __name__ == "__main__":
    main()
