"""Jump test (1 Dec): commanded thrust vs. thrust achieved, from mocap and from the accelerometer.

Usage (from the repository root):
    pixi run jump                         # -> reports/analysis/jump_hop.html (served by `pixi run serve`)
    pixi run jump --share jump_share.html # one self-contained page (plotly from cdn.plot.ly) to share

Achieved thrust = m * specific force along body z, with m = 43.4 g (the sim mass; the drone weighs
44.0-44.2 g with a pack). Mocap: second derivative of position plus gravity, rotated into the body
frame (50 Hz). Accelerometer: acc.z (100 Hz). The simulated hop (black dashed) comes from
analysis/jump_sim_step.json, written by tools/sim_jump_step.py with the training dynamics.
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
from flightlog import ROOT, find_runs, load_run  # noqa: E402

RUNS = ROOT / "runs/2026-12-01/jump_test"
SIM = ROOT / "analysis/jump_sim_step.json"
ONE_RUN, ONE_JUMP = "deploy_20261201T130706.919413Z", 0
T0, T1 = 4.8, 7.4  # window of the single-hop figure [s]
PRE, POST = 0.3, 0.9  # overlay window around burn start [s]
SPINUP = 0.15  # s excluded at burn start for the plateau mean
G, M, DT = 9.81, 0.0434, 0.02
S = fr.SERIES


def box(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.nan_to_num(x), np.ones(n) / n, mode="same")


def signals(run) -> dict:
    """Command and achieved thrust [N] of one run: mocap (50 Hz grid) and accelerometer (100 Hz)."""
    s, o = run.steps, run.onboard
    t = np.arange(s.t.iloc[0], s.t.iloc[-1], DT)
    pos = np.stack([np.interp(t, s.t, s[f"pos_{a}"]) for a in "xyz"], 1)
    q = np.stack([np.interp(t, s.t, s[f"quat_{a}"]) for a in "xyzw"], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    acc = np.full_like(pos, np.nan)
    acc[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) / DT**2
    body_z = np.stack([fr.quat_matrix(x)[:, 2] for x in q])
    mocap = M * np.einsum("nj,nj->n", body_z, acc + [0, 0, G])
    a = o.dropna(subset=["acc.z"])
    imu = M * G * a["acc.z"].to_numpy()
    vb = o.dropna(subset=["vbat_v"])
    return dict(
        t_cmd=s.t.to_numpy(), cmd=s.action_3.to_numpy(),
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
            hops.append(dict(
                run=run, name=f"{run.meta['started_utc'][11:16]} hop {jump + 1}", t_burn=ta, burn_s=tb - ta,
                sig=sig, win=lambda tt, ta=ta: (tt >= ta - PRE) & (tt <= ta + POST),
                cmd=mean(sig["t_cmd"], sig["cmd"], ta + SPINUP, tb), imu=plateau,
                moc=mean(sig["t_moc"], sig["moc"], ta + SPINUP, tb),
                imu_peak=float(np.max(sig["imu_s"][(ti >= ta) & (ti <= tb)])),
                hover_cmd=hover_cmd, hover_gain=hover_imu / hover_cmd,
                rise63=crossing(ti, imu, pre + 0.63 * (plateau - pre), ta, True),
                rise90=crossing(ti, imu, pre + 0.9 * (plateau - pre), ta, True),
                fall63=crossing(ti, imu, top - 0.63 * (top - 0.2), tb, False),
                vb_pre=mean(sig["t_vb"], sig["vb"], ta - 0.5, ta),
                vb_min=float(np.min(sig["vb"][(sig["t_vb"] >= ta) & (sig["t_vb"] <= tb)])),
            ))  # fmt: skip
    return hops


def load_sim() -> dict | None:
    if not SIM.exists():
        return None
    sim = json.loads(SIM.read_text())
    t, T = np.asarray(sim["t"]), np.asarray(sim["T"])
    pre, top = T[(t > -0.2) & (t < 0)].mean(), T[(t > sim["t_brake"] - 0.05) & (t < sim["t_brake"])].mean()
    sim["rise63"] = crossing(t, T, pre + 0.63 * (top - pre), 0.0, True)
    sim["rise90"] = crossing(t, T, pre + 0.9 * (top - pre), 0.0, True)
    sim["fall63"] = crossing(t, T, top - 0.63 * (top - 0.2), sim["t_brake"], False)
    sim["plateau"] = float(top)
    return sim


def hlines(fig: go.Figure, cap_label: str) -> None:
    for y, label in ((M * G, f"weight m·g = {M * G:.3f} N"), (0.8, cap_label)):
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

    fig.add_trace(go.Scatter(x=sig["t_cmd"][w(sig["t_cmd"])], y=sig["cmd"][w(sig["t_cmd"])], name="commanded thrust",
                             mode="lines", line=dict(color=S[0], width=2, shape="hv")))  # fmt: skip
    for suffix, label_suffix, visible, width in (("", "", True, 2), ("_s", ", 100 ms smoothing", False, 2.5)):
        for key, label, color, t_key in (("moc", "mocap", S[1], "t_moc"), ("imu", "accelerometer", S[2], "t_imu")):
            tt = sig[t_key]
            fig.add_trace(go.Scatter(x=tt[w(tt)], y=sig[key + suffix][w(tt)], name=f"achieved thrust ({label}{label_suffix})",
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
    hlines(fig, "thrust cap 0.80 N (full PWM in the sim)")
    fig = fr.style(fig, 600)
    fig.update_layout(hovermode="x unified", xaxis_title="t [s] since first control step", yaxis_title="thrust [N]",
                      margin=dict(t=110))  # fmt: skip
    fig.update_traces(hovertemplate="%{y:.3f} N")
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
                                hovertemplate=f"{h['name']} command %{{y:.3f}} N<extra></extra>"))  # fmt: skip
    for k, (key, t_key, label) in enumerate(signals_):
        for i, h in enumerate(hops):
            sig, tt = h["sig"], h["sig"][t_key]
            ov.add_trace(go.Scatter(
                x=tt[h["win"](tt)] - h["t_burn"], y=sig[key][h["win"](tt)], mode="lines", visible=k == 0,
                name=f"{h['name']} ({h['vb_pre']:.2f} V)", legendgroup=h["name"],
                line=dict(color=S[i % len(S)], width=2), hovertemplate=f"{h['name']} {label} %{{y:.3f}} N<extra></extra>",
            ))  # fmt: skip
    extra = []
    if sim:
        st, sT, sc = (np.asarray(sim[k]) for k in ("t", "T", "cmd"))
        sw = (st >= -PRE) & (st <= POST)
        ov.add_trace(go.Scatter(x=st[sw], y=sT[sw], mode="lines", name="sim: training dynamics", legendgroup="sim",
                                line=dict(color=fr.TEXT, width=2.5, dash="dash"),
                                hovertemplate="sim thrust %{y:.3f} N<extra></extra>"))  # fmt: skip
        ov.add_trace(go.Scatter(x=st[sw], y=sc[sw], mode="lines", name="sim command", legendgroup="sim", showlegend=False,
                                line=dict(color=fr.TEXT, width=1, dash="dot", shape="hv"),
                                hovertemplate="sim command %{y:.3f} N<extra></extra>"))  # fmt: skip
        extra = [True, True]
    n = len(hops)

    def vis(k):
        return [True] * n + [kk == k for kk in range(len(signals_)) for _ in range(n)] + extra

    ov.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=1.0, xanchor="right", y=1.02, yanchor="bottom", showactive=True, active=0,
        buttons=[dict(label=label, method="update", args=[{"visible": vis(k)}]) for k, (_, _, label) in enumerate(signals_)],
    )])  # fmt: skip
    hlines(ov, "thrust cap 0.80 N")
    ov = fr.style(ov, 620)
    ov.update_layout(hovermode="x unified", xaxis_title="t [s] since burn start", yaxis_title="thrust [N]",
                     margin=dict(t=110, r=190), legend=dict(title=dict(text="hop (vbat before burn)"), orientation="v",
                     yref="paper", y=1, yanchor="top", x=1.01, xanchor="left"))  # fmt: skip
    return ov


def hop_table(hops: list[dict], sim: dict | None) -> str:
    ms = lambda x: "–" if np.isnan(x) else f"{1000 * x:.0f}"  # noqa: E731
    rows = [{
        "hop": html.escape(h["name"]), "run": html.escape(h["run"].name[7:22]),
        "hover": f"{h['hover_cmd']:.3f} ({h['hover_gain']:.2f})", "burn": f"{h['burn_s']:.2f}",
        "imu": f"{h['imu']:.3f} ({h['imu'] / h['cmd']:.0%})", "moc": f"{h['moc']:.3f} ({h['moc'] / h['cmd']:.0%})",
        "r63": ms(h["rise63"]), "r90": ms(h["rise90"]), "f63": ms(h["fall63"]),
        "vb": f"{h['vb_pre']:.2f} → {h['vb_min']:.2f}",
    } for h in hops]  # fmt: skip
    if sim:
        rows.append({"hop": "sim (training)", "run": "crazyflow", "hover": "0.426 (1.00)", "burn": "0.50",
                     "imu": f"{sim['plateau']:.3f} ({sim['plateau'] / 0.8:.0%})", "moc": "", "r63": ms(sim["rise63"]),
                     "r90": ms(sim["rise90"]), "f63": ms(sim["fall63"]), "vb": ""})  # fmt: skip
    cols = [("hop", "hop"), ("run", "run"), ("hover", "hover cmd [N] (achieved/cmd)"), ("burn", "burn [s]"),
            ("imu", "burn plateau, accel. [N]"), ("moc", "burn plateau, mocap [N]"), ("r63", "rise 63 % [ms]"),
            ("r90", "rise 90 % [ms]"), ("f63", "fall 63 % [ms]"), ("vb", "vbat before → min in burn [V]")]  # fmt: skip
    return "<div class='scroll'>" + fr.table_html(rows, cols, {"hover", "burn", "imu", "moc", "r63", "r90", "f63", "vb"}) + "</div>"


def findings(hops: list[dict], sim: dict | None) -> dict:
    morning = [h for h in hops if h["name"] < "12"]
    afternoon = [h for h in hops if h["name"] >= "12"]
    rng = lambda xs, f="{:.2f}": f"{f.format(min(xs))}–{f.format(max(xs))}"  # noqa: E731
    return dict(
        plateau=rng([h["imu"] for h in hops]), share=rng([h["imu"] / h["cmd"] for h in hops], "{:.0%}"),
        hover_m=rng([h["hover_gain"] for h in morning]), hover_a=rng([h["hover_gain"] for h in afternoon]),
        hover_cmd_m=rng([h["hover_cmd"] for h in morning]), hover_cmd_a=rng([h["hover_cmd"] for h in afternoon]),
        rise63=f"{1000 * np.nanmedian([h['rise63'] for h in hops]):.0f}",
        rise90=f"{1000 * np.nanmedian([h['rise90'] for h in hops]):.0f}",
        sim63=f"{1000 * sim['rise63']:.0f}" if sim else "–", sim90=f"{1000 * sim['rise90']:.0f}" if sim else "–",
        n=len(hops),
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
        (f"{f['plateau']} N", f"thrust at full command (0.80 N), {f['n']} hops: {f['share']}"),
        (f"{f['rise63']} ms", f"median rise to 63 % of the plateau; sim {f['sim63']} ms"),
        (f"{f['hover_a']} / {f['hover_m']}", "achieved ÷ commanded in hover, afternoon / morning"),
    ))  # fmt: skip
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Jump test thrust</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-{js}.min.js" charset="utf-8"></script>
<style>{SHARE_CSS}</style></head><body>
<header class="strip"><h1>The drone reaches only ~80 % of the commanded full thrust, but the motors respond as fast as in the sim</h1>
<p>Jump test on 1 Dec 2026, drone 2 (cf21B_500): hover, full-thrust burn, brake. Achieved thrust from the onboard accelerometer and from mocap, compared with the command and with the same hop in crazyflow using the training dynamics.</p></header>
<main class="band">
<div class="kpis">{kpis}</div>
<h2>What it shows</h2>
<ul>
<li><b>Full thrust is the gap.</b> Commanded 0.80 N, achieved {f['plateau']} N ({f['share']}) in all {f['n']} burns. Accelerometer and mocap agree, so it is the thrust, not the sensor.</li>
<li><b>The motor lag matches the sim.</b> Relative to its own plateau the real thrust reaches 63 % after a median {f['rise63']} ms and 90 % after {f['rise90']} ms; crazyflow with the training dynamics needs {f['sim63']} / {f['sim90']} ms. The build-up only looks slow because the real thrust levels off early, at about 0.64 N. There may be ~10 ms of extra delay, which is at the 100 Hz resolution of the log.</li>
<li><b>Thrust falls with the battery.</b> The plateau drops from hop to hop (about 0.66 → 0.63 → 0.61 N in both afternoon runs) and slightly within each burn, as the battery sags by 0.3–0.5 V.</li>
<li><b>The morning hardware was weaker at mid throttle.</b> Same controller, firmware and PWM mapping, but holding the weight took {f['hover_cmd_m']} N commanded in the morning against {f['hover_cmd_a']} N in the afternoon. At full throttle the motors are near their limit in both, so the burns end up similar. Which pack flew in the afternoon, and whether props were changed, is not logged.</li>
</ul>
<p class="muted">What this means for training: in the sim the drone gets the full 0.80 N, about 25 % more than it really delivers at full throttle. Modelling the real thrust as topping out near 0.65 N (lower as the battery runs down) matters more than the motor lag, which the sim already models well. Achieved thrust uses the sim mass of 43.4 g; the drone weighs 44.0–44.2 g with a pack, which moves every number by under 2 %.</p>
{body_figs}
<h2>Per hop</h2>{table}
<p class="muted">Plateau = mean from {SPINUP:.2f} s after burn start to burn end. Rise and fall times are measured on the raw accelerometer (100 Hz), rise relative to each burn's own plateau, fall towards the 0.2 N brake command. Hover columns: the second half of the hover before each burn.</p>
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
        print(f"{h['name']:12s} hover {h['hover_cmd']:.3f} ({h['hover_gain']:.2f})  plateau {h['imu']:.3f}  "
              f"rise63 {1000 * h['rise63']:.0f} ms  vbat {h['vb_pre']:.2f}->{h['vb_min']:.2f}")  # fmt: skip

    intro_one = (f"<h2>One hop: {ONE_RUN}, hop {ONE_JUMP + 1}</h2><p class='muted'>Buttons above the plot switch "
                 "between raw and 100 ms smoothed achieved thrust.</p>")  # fmt: skip
    intro_ov = (f"<h2>All {len(hops)} burns overlaid</h2><p class='muted'>Aligned at burn start. Solid: achieved "
                "thrust (signal chosen with the buttons); dotted: each hop's commanded thrust. Black dashed: the same hop in "
                "crazyflow with the training dynamics (first_principles, cf21B_500: rotor spin-up and spin-down per motor, "
                "no command delay), 0.5 s burn. Click a hop in the legend to hide it. The morning hops (08:51, 08:59) "
                "used two different battery packs.</p>")  # fmt: skip
    out = ROOT / "reports/analysis"
    out.mkdir(parents=True, exist_ok=True)
    fr.ensure_js(ROOT / "reports")
    local = (f"<nav><a href='../index.html'>← all days</a> · <a href='../2026-12-01/jump_test/{ONE_RUN}.html'>run page</a></nav>"
             "<h1>Jump test: commanded vs. achieved thrust</h1><p class='muted'>Achieved thrust = m · specific force along "
             f"body z, m = {M * 1000:.1f} g (sim mass; measured 44.0–44.2 g). Mocap: second derivative of position plus gravity, "
             "rotated into the body frame (50 Hz). Accelerometer: acc.z (100 Hz). Numbers use raw data.</p>"
             + intro_one + fr.fig_div(f1) + intro_ov + fr.fig_div(f2) + "<h2>Per hop</h2>" + table)  # fmt: skip
    (out / "jump_hop.html").write_text(fr.page("Jump test: thrust", local, "../plotly.min.js"))
    print("wrote", out / "jump_hop.html")
    if args.share:
        figs = intro_ov + fr.fig_div(f2) + intro_one + fr.fig_div(f1)
        Path(args.share).write_text(share_page(findings(hops, sim), figs, table))
        print("wrote", args.share)


if __name__ == "__main__":
    main()
