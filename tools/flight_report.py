"""Interactive HTML reports of recorded flights: one page per run, one overview page per day.

Usage (from the repository root, in the pixi environment of this branch):
    pixi run report                                   # every run under runs/
    pixi run report runs/2026-12-01                   # one lab day
    pixi run report runs/2026-12-01/fixed_gain        # one group (the day page lists only these)
    pixi run report --out /some/dir runs/2026-12-01   # elsewhere than reports/

Open reports/index.html (or reports/<date>/index.html) in a browser. The pages are static and
load plotly.min.js from reports/, so they work offline and survive VM disconnects.
"""

from __future__ import annotations

import argparse
import html
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline
from plotly.subplots import make_subplots

from flightlog import GATE_INNER, GATE_OUTER, OBSTACLE_HEIGHT, PWM_MAX, ROOT, Run, find_runs, load_run

# Reference palette of the dataviz method (light mode). Categorical slots are used in this order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = [[0, "#cce3fd"], [0.33, "#84b9f3"], [0.66, "#257de0"], [1, "#0e3d7e"]]
TEXT, TEXT_2, GRID, GATE_COLOR, OBSTACLE_COLOR = "#191919", "#666666", "#e6e6e6", "#666666", "#a68b5b"
OUTCOME_COLOR = {  # status palette; always shown together with the outcome's name
    "finished": "#0aac23",
    "ctrl_c": "#fbb315",
    "safety_bound": "#dc3c3d",
    "terminated_other": "#f18a59",
    "no_flight": "#9c9c9c",
}
OTHER_OUTCOME = "#f18a59"
LINE = 2

CSS = """
body { font: 14px/1.45 system-ui, sans-serif; color: #191919; margin: 24px auto; max-width: 1500px;
       padding: 0 16px; background: #fff; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 28px 0 8px; }
a { color: #1b64be; } .muted { color: #666; }
table { border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 3px 10px 3px 0; border-bottom: 1px solid #eee; vertical-align: top; }
th { color: #666; font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.grid { display: grid; grid-template-columns: minmax(380px, 1fr) minmax(380px, 1fr); gap: 24px; }
.badge { white-space: nowrap; } .badge::before { content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 50%;
                 margin-right: 6px; background: var(--c); }
.events { max-height: 330px; overflow-y: auto; }
nav { margin-bottom: 12px; }
"""


# --------------------------------------------------------------------------------------- helpers
def outcome_color(outcome: str) -> str:
    return OUTCOME_COLOR.get(outcome, OTHER_OUTCOME)


def badge(outcome: str) -> str:
    return f'<span class="badge" style="--c:{outcome_color(outcome)}">{html.escape(outcome or "?")}</span>'


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of an xyzw quaternion."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def gate_rotations(track: dict) -> list[np.ndarray]:
    if track.get("gates_quat") is not None:
        return [quat_matrix(q) for q in track["gates_quat"]]
    out = []
    for _, _, yaw in track["gates_rpy"]:
        c, s = np.cos(yaw), np.sin(yaw)
        out.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return out


def gate_square(center: np.ndarray, rot: np.ndarray, half: float) -> np.ndarray:
    """Closed outline of a gate opening; gates are crossed along their local x axis."""
    local = np.array([[0, -half, -half], [0, half, -half], [0, half, half], [0, -half, half], [0, -half, -half]])
    return center + local @ rot.T


def none_join(chunks: list[np.ndarray]) -> np.ndarray:
    """Stack polylines with NaN rows between them, so one trace draws them all."""
    out = []
    for c in chunks:
        out += [c, np.full((1, c.shape[1]), np.nan)]
    return np.vstack(out) if out else np.empty((0, 3))


def style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=60, r=20, t=70, b=40),
        font=dict(family="system-ui, sans-serif", size=12, color=TEXT),
        legend=dict(orientation="h", yref="container", yanchor="top", y=0.995, x=0, font=dict(color=TEXT)),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#cccccc", tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#cccccc", tickfont=dict(color=TEXT_2))
    return fig


def fig_div(fig: go.Figure, div_id: str | None = None) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id, auto_play=False,
                       config={"displaylogo": False, "responsive": True})  # fmt: skip


def page(title: str, body: str, js_path: str) -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<script src='{js_path}'></script><style>{CSS}</style></head><body>{body}</body></html>"
    )


def table_html(rows: list[dict], columns: list[tuple[str, str]], num: set[str] = frozenset()) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for r in rows:
        cells = []
        for key, _ in columns:
            v = r.get(key, "")
            cls = " class='num'" if key in num else ""
            cells.append(f"<td{cls}>{v}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


# ------------------------------------------------------------------------------------ run figures
def track_traces_3d(track: dict) -> list[go.BaseTraceType]:
    traces = []
    rots = gate_rotations(track)
    for size, name, width in ((GATE_INNER, "gate opening", 5), (GATE_OUTER, "gate frame", 2)):
        pts = none_join([gate_square(p, r, size) for p, r in zip(track["gates_pos"], rots)])
        traces.append(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines", name=name, hoverinfo="skip",
            line=dict(color=GATE_COLOR, width=width), legendgroup="track",
        ))  # fmt: skip
    gp = track["gates_pos"]
    traces.append(go.Scatter3d(
        x=gp[:, 0], y=gp[:, 1], z=gp[:, 2] + GATE_OUTER + 0.08, mode="text", showlegend=False,
        text=[f"G{i}" for i in range(len(gp))], textfont=dict(color=TEXT_2), hoverinfo="skip",
    ))  # fmt: skip
    if len(track["obstacles_pos"]):
        poles = none_join([np.array([o, o - [0, 0, OBSTACLE_HEIGHT]]) for o in track["obstacles_pos"]])
        traces.append(go.Scatter3d(
            x=poles[:, 0], y=poles[:, 1], z=poles[:, 2], mode="lines", name="obstacles",
            line=dict(color=OBSTACLE_COLOR, width=6), hoverinfo="skip",
        ))  # fmt: skip
    lo, hi = np.array(track["safety_low"]), np.array(track["safety_high"])
    corners = [np.array([[a, b, c] for a in (lo[0], hi[0])]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    corners += [np.array([[a, b, c] for b in (lo[1], hi[1])]) for a in (lo[0], hi[0]) for c in (lo[2], hi[2])]
    corners += [np.array([[a, b, c] for c in (lo[2], hi[2])]) for a in (lo[0], hi[0]) for b in (lo[1], hi[1])]
    box = none_join(corners)
    traces.append(go.Scatter3d(
        x=box[:, 0], y=box[:, 1], z=box[:, 2], mode="lines", name="safety box", visible="legendonly",
        line=dict(color="#dc3c3d", width=2, dash="dash"), hoverinfo="skip",
    ))  # fmt: skip
    return traces


def fig_3d(run: Run) -> go.Figure:
    fig = go.Figure(track_traces_3d(run.track))
    s = run.steps
    if len(s):
        custom = np.stack([s["t"], s["speed"], s["n_gates_passed"]], axis=1)
        fig.add_trace(go.Scatter3d(
            x=s["pos_x"], y=s["pos_y"], z=s["pos_z"], mode="lines", name="flight path",
            line=dict(width=6, color=s["speed"], colorscale=BLUES, cmin=0,
                      colorbar=dict(title="speed [m/s]", thickness=12, len=0.6)),
            customdata=custom,
            hovertemplate="t %{customdata[0]:.2f} s<br>x %{x:.2f} y %{y:.2f} z %{z:.2f} m"
                          "<br>speed %{customdata[1]:.2f} m/s<br>gates passed %{customdata[2]}<extra></extra>",
        ))  # fmt: skip
        fig.add_trace(go.Scatter3d(
            x=s["pos_x"].iloc[[0]], y=s["pos_y"].iloc[[0]], z=s["pos_z"].iloc[[0]], mode="markers",
            name="start", marker=dict(size=6, color=SERIES[2], symbol="circle"),
        ))  # fmt: skip
        last = s.iloc[-1]
        fig.add_trace(go.Scatter3d(
            x=[last["pos_x"]], y=[last["pos_y"]], z=[last["pos_z"]], mode="markers", name="end",
            marker=dict(size=6, color=outcome_color(run.index.get("outcome", "")), symbol="x"),
            hovertemplate=f"end: {html.escape(run.index.get('outcome', ''))}<extra></extra>",
        ))  # fmt: skip
        g = run.events[run.events["kind"] == "gate"]
        if len(g):
            fig.add_trace(go.Scatter3d(
                x=g["x"], y=g["y"], z=g["z"], mode="markers", name="gate passes",
                marker=dict(size=4, color=TEXT, symbol="diamond"),
                text=g["label"], hovertemplate="%{text}<br>t %{customdata:.2f} s<extra></extra>",
                customdata=g["t"],
            ))  # fmt: skip
        add_drone_slider(fig, run)
    fig.update_layout(scene=dict(
        aspectmode="data", xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]",
        camera=dict(eye=dict(x=-0.95, y=-1.15, z=0.75)), uirevision="keep",
    ), uirevision="keep")  # fmt: skip
    fig = style(fig, 720)
    fig.update_layout(margin=dict(b=110))
    return fig


ARM = 0.22  # drawn arm length [m], much larger than the real drone so the attitude is readable
THRUST_LEN = 0.5  # drawn thrust axis length at the thrust cap [m]


def drone_geometry(pos: np.ndarray, rot: np.ndarray, thrust_frac: float) -> tuple[np.ndarray, ...]:
    """Body arms (X frame), heading arrow and thrust axis of one pose, in world coordinates."""
    d = ARM / np.sqrt(2)
    arms = np.array([[d, d, 0], [-d, -d, 0], [np.nan] * 3, [d, -d, 0], [-d, d, 0]])
    heading = np.array([[0, 0, 0], [1.4 * ARM, 0, 0]])
    thrust = np.array([[0, 0, 0], [0, 0, THRUST_LEN * max(thrust_frac, 0.02)]])
    world = [pos + (m @ rot.T) for m in (arms, heading, thrust)]
    return tuple(world)


def add_drone_slider(fig: go.Figure, run: Run) -> None:
    """A drone model (arms, heading, thrust axis) that a time slider moves along the path.

    The poses are not stored as Plotly frames (one full copy of four traces per slider step, most
    of the page's size). Instead the per-step state goes into ``layout.meta.drone`` and DRONE_JS
    computes the drone geometry in the browser when the slider moves.
    """
    s = run.steps
    stride = max(1, int(np.ceil(len(s) / 750)))  # at most ~750 slider positions
    idx = list(range(0, len(s), stride))
    if idx[-1] != len(s) - 1:
        idx.append(len(s) - 1)
    pos = s[["pos_x", "pos_y", "pos_z"]].to_numpy()
    rots = [quat_matrix(q) for q in s[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy()]
    thrust = s["action_3"].to_numpy() if "action_3" in s else np.full(len(s), np.nan)
    t_max = np.nanmax(thrust) if np.isfinite(thrust).any() else 1.0
    t_cap = float(run.index.get("action_thrust_max") or 0) or max(t_max, 1e-6)  # N; thrust cap of the model
    first = len(fig.data)

    def traces(i: int) -> list[go.Scatter3d]:
        arms, heading, thr = drone_geometry(pos[i], rots[i], (thrust[i] / t_cap) if np.isfinite(thrust[i]) else 0.5)
        return [
            go.Scatter3d(x=[pos[i, 0]], y=[pos[i, 1]], z=[pos[i, 2]], mode="markers", name="drone",
                         legendgroup="drone", marker=dict(size=5, color=TEXT), hoverinfo="skip"),
            go.Scatter3d(x=arms[:, 0], y=arms[:, 1], z=arms[:, 2], mode="lines", legendgroup="drone",
                         showlegend=False, line=dict(color=TEXT, width=7), hoverinfo="skip"),
            go.Scatter3d(x=heading[:, 0], y=heading[:, 1], z=heading[:, 2], mode="lines", name="heading (body x)",
                         line=dict(color=SERIES[1], width=7), hoverinfo="skip"),
            go.Scatter3d(x=thr[:, 0], y=thr[:, 1], z=thr[:, 2], mode="lines", name="thrust command (body z)",
                         line=dict(color=SERIES[6], width=7), hoverinfo="skip"),
        ]  # fmt: skip

    def readout(i: int) -> str:
        r = s.iloc[i]
        return (f"t {r.t:.2f} s · speed {r.speed:.2f} m/s · z {r.pos_z:.2f} m · "
                f"gates passed {int(r.n_gates_passed)} · roll {r.roll_deg:.0f}° pitch {r.pitch_deg:.0f}° yaw {r.yaw_deg:.0f}°"
                + (f" · thrust cmd {thrust[i]:.2f} N" if np.isfinite(thrust[i]) else ""))  # fmt: skip

    for tr in traces(0):
        fig.add_trace(tr)
    sub = s.iloc[idx]

    def col(values, digits: int) -> list:
        return [None if not np.isfinite(v) else round(float(v), digits) for v in values]

    drone = dict(
        traces=list(range(first, first + 4)), arm=ARM, thrust_len=THRUST_LEN, thrust_cap=t_cap,
        dt=float(np.median(np.diff(sub.t))) if len(idx) > 1 else 0.04,
        t=col(sub.t, 3), x=col(sub.pos_x, 4), y=col(sub.pos_y, 4), z=col(sub.pos_z, 4),
        qx=col(sub.quat_x, 4), qy=col(sub.quat_y, 4), qz=col(sub.quat_z, 4), qw=col(sub.quat_w, 4),
        thrust=col(thrust[idx], 3), speed=col(sub.speed, 2), gates=[int(g) for g in sub.n_gates_passed],
        roll=col(sub.roll_deg, 0), pitch=col(sub.pitch_deg, 0), yaw=col(sub.yaw_deg, 0),
    )  # fmt: skip
    fig.update_layout(
        meta=dict(drone=drone),
        annotations=[dict(text=readout(0), xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                          showarrow=False, font=dict(size=12, color=TEXT))],
        sliders=[dict(
            active=0, x=0.1, len=0.9, y=0, yanchor="top", pad=dict(t=20, b=10),
            currentvalue=dict(prefix="t = ", suffix=" s", font=dict(size=13, color=TEXT), xanchor="left"),
            font=dict(color="rgba(0,0,0,0)"), ticklen=0, minorticklen=0,  # one tick per step: hide labels
            steps=[dict(method="skip", label=f"{t:.2f}", args=[]) for t in sub.t],  # DRONE_JS moves the drone
        )],
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="top", pad=dict(t=45, r=10),
            showactive=False,
            buttons=[dict(label="▶ play", method="skip", args=["play"]),
                     dict(label="❚❚ pause", method="skip", args=["pause"])],
        )],
    )  # fmt: skip


def fig_planes(run: Run) -> go.Figure:
    """Top view (x-y) and side view (x-z) with the gates as line segments."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Top view (x–y)", "Side view (x–z)"),
                        horizontal_spacing=0.08)  # fmt: skip
    track = run.track
    rots = gate_rotations(track)
    for col, (a, b) in enumerate(((0, 1), (0, 2)), start=1):
        for size, width in ((GATE_OUTER, 2), (GATE_INNER, 5)):
            segs = none_join([gate_square(p, r, size)[:, [a, b]] for p, r in zip(track["gates_pos"], rots)])
            fig.add_trace(go.Scatter(
                x=segs[:, 0], y=segs[:, 1], mode="lines", line=dict(color=GATE_COLOR, width=width),
                showlegend=False, hoverinfo="skip",
            ), row=1, col=col)  # fmt: skip
        gp = track["gates_pos"]
        fig.add_trace(go.Scatter(
            x=gp[:, a], y=gp[:, b] + (0.12 if b == 1 else GATE_OUTER + 0.1), mode="text",
            text=[f"G{i}" for i in range(len(gp))], textfont=dict(color=TEXT_2), showlegend=False,
            hoverinfo="skip",
        ), row=1, col=col)  # fmt: skip
        if len(track["obstacles_pos"]):
            op = track["obstacles_pos"]
            if b == 1:
                fig.add_trace(go.Scatter(
                    x=op[:, 0], y=op[:, 1], mode="markers", name="obstacles", showlegend=False,
                    marker=dict(size=9, color=OBSTACLE_COLOR), hoverinfo="skip",
                ), row=1, col=col)  # fmt: skip
            else:
                poles = none_join([np.array([o, o - [0, 0, OBSTACLE_HEIGHT]])[:, [0, 2]] for o in op])
                fig.add_trace(go.Scatter(
                    x=poles[:, 0], y=poles[:, 1], mode="lines", showlegend=False,
                    line=dict(color=OBSTACLE_COLOR, width=4), hoverinfo="skip",
                ), row=1, col=col)  # fmt: skip
        lo, hi = track["safety_low"], track["safety_high"]
        fig.add_shape(type="rect", x0=lo[a], x1=hi[a], y0=lo[b], y1=hi[b], row=1, col=col,
                      line=dict(color="#dc3c3d", width=1, dash="dash"))  # fmt: skip
        s = run.steps
        if len(s):
            names = "xyz"
            fig.add_trace(go.Scatter(
                x=s[f"pos_{names[a]}"], y=s[f"pos_{names[b]}"], mode="markers+lines",
                line=dict(color="#b6d5f8", width=1),
                marker=dict(size=4, color=s["t"], colorscale=BLUES, showscale=col == 1,
                            colorbar=dict(title="t [s]", thickness=12, len=0.8)),
                customdata=s["t"], showlegend=False,
                hovertemplate=f"t %{{customdata:.2f}} s<br>{names[a]} %{{x:.2f}} m, {names[b]} %{{y:.2f}} m<extra></extra>",
            ), row=1, col=col)  # fmt: skip
            g = run.events[run.events["kind"] == "gate"]
            if len(g):
                fig.add_trace(go.Scatter(
                    x=g[names[a]], y=g[names[b]], mode="markers", showlegend=False,
                    marker=dict(size=9, color=TEXT, symbol="diamond", line=dict(color="#fff", width=2)),
                    text=g["label"], customdata=g["t"],
                    hovertemplate="%{text}<br>t %{customdata:.2f} s<extra></extra>",
                ), row=1, col=col)  # fmt: skip
            last = s.iloc[-1]
            fig.add_trace(go.Scatter(
                x=[last[f"pos_{names[a]}"]], y=[last[f"pos_{names[b]}"]], mode="markers", showlegend=False,
                marker=dict(size=13, color=outcome_color(run.index.get("outcome", "")), symbol="x",
                            line=dict(color="#fff", width=1)),
                hovertemplate=f"end: {html.escape(run.index.get('outcome', ''))}<extra></extra>",
            ), row=1, col=col)  # fmt: skip
    fig.update_xaxes(title_text="x [m]")
    fig.update_yaxes(title_text="y [m]", scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_yaxes(title_text="z [m]", scaleanchor="x2", scaleratio=1, row=1, col=2)
    return style(fig, 520)


def fig_timeseries(run: Run) -> go.Figure:
    s, o = run.steps, run.onboard
    has_s, has_o = len(s) > 0, len(o) > 0
    panels = []  # (title, [(x, y, name, kwargs)], reference lines)

    def col(df, c):
        return df[c] if c in df else None

    def add(title, series, refs=()):
        clean = []
        for x, y, name, kw in series:
            if y is None:
                continue
            ok = y.notna().to_numpy()  # onboard blocks have their own time stamps
            if not ok.any():
                continue
            x, y, kw = x[ok].to_numpy(dtype=float), y[ok].to_numpy(dtype=float), dict(kw)
            if kw.pop("wrap", False):  # break angle lines where they wrap at +-180 deg
                cut = np.flatnonzero(np.abs(np.diff(y)) > 180) + 1
                x, y = np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)
            clean.append((x, y, name, kw))
        series = clean
        if series:
            panels.append((title, series, refs))

    if has_s:
        add("Position [m]", [(s.t, s.pos_x, "x", {}), (s.t, s.pos_y, "y", {}), (s.t, s.pos_z, "z", {})])
        add("Velocity [m/s]", [(s.t, s.speed, "|v|", {}), (s.t, s.vel_z, "v_z", {})])
    for axis in ("roll", "pitch"):
        add(f"{axis.capitalize()} [deg]", [
            (s.t, col(s, f"cmd_{axis}_deg"), "command (host)", dict(line_shape="hv")) if has_s else (None, None, "", {}),
            (s.t, col(s, f"{axis}_deg"), "mocap / host estimate", {}) if has_s else (None, None, "", {}),
            (o.t, col(o, f"stab_{axis}_deg"), "onboard estimate", {}) if has_o else (None, None, "", {}),
        ])  # fmt: skip
    # The firmware runs yaw in angle mode (flightmode.stabModeYaw = 1): the third rpyt setpoint
    # is an absolute yaw angle, although cflib and the recording call it yaw rate.
    add("Yaw [deg]", [
        (s.t, col(s, "cmd_yaw_deg"), "command (host)", dict(line_shape="hv", wrap=True)) if has_s else (None, None, "", {}),
        (s.t, col(s, "yaw_deg"), "mocap / host estimate", dict(wrap=True)) if has_s else (None, None, "", {}),
        (o.t, col(o, "stab_yaw_deg"), "onboard estimate", dict(wrap=True)) if has_o else (None, None, "", {}),
    ])  # fmt: skip
    add("Yaw rate [deg/s]", [
        (s.t, col(s, "ang_vel_z_deg_s"), "host estimate ω_z", {}) if has_s else (None, None, "", {}),
        (o.t, col(o, "gyro.z"), "gyro z (onboard)", {}) if has_o else (None, None, "", {}),
    ])  # fmt: skip
    pwm = []
    if has_s:
        pwm.append((s.t, col(s, "cmd_collective_pwm"), "collective command (host)", dict(line_shape="hv")))
    if has_o:
        pwm += [(o.t, col(o, f"motor.m{i}"), f"motor m{i}", {}) for i in range(1, 5)]
    add("PWM", pwm, refs=[(PWM_MAX, "max")])
    if has_o:
        add("Acceleration |a| [g] (onboard)", [(o.t, col(o, "acc_norm_g"), "|a|", {})], refs=[(1.0, "1 g")])
        add("Battery [V]", [(o.t, col(o, "vbat_v"), "vbat", {})])
    if has_s and "action_3" in s:  # the controller's thrust output; its angles are in the panels above
        add("Collective thrust command [N]", [(s.t, s["action_3"], "command (host)", dict(line_shape="hv"))])
    if has_s:
        add("Host loop [ms]", [
            (s.t, col(s, "period_ms"), "step period", {}),
            (s.t, col(s, "loop_ms"), "loop work", {}),
            (s.t, col(s, "inference_ms"), "inference", {}),
        ], refs=[(float(s["deadline_ms"].iloc[0]), "deadline")] if "deadline_ms" in s else [])  # fmt: skip

    n = len(panels)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.022,
                        subplot_titles=[p[0] for p in panels])  # fmt: skip
    for row, (title, series, refs) in enumerate(panels, start=1):
        for k, (x, y, name, kw) in enumerate(series):
            fig.add_trace(go.Scattergl(
                x=x, y=y, name=name, mode="lines", line=dict(color=SERIES[k], width=LINE), legend=f"legend{'' if row == 1 else row}",
                hovertemplate=f"{html.escape(name)}: %{{y:.3~f}}<extra></extra>", **kw,
            ), row=row, col=1)  # fmt: skip
        for value, label in refs:
            fig.add_hline(y=value, row=row, col=1, line=dict(color=TEXT_2, width=1, dash="dot"),
                          annotation_text=label, annotation_font_color=TEXT_2, annotation_position="top left")  # fmt: skip
    # Event lines span all panels (shared x); one shape each instead of one per panel (add_vline is slow).
    gates = run.events[run.events["kind"] == "gate"]
    marks = run.events[run.events["kind"].isin(["terminated", "exception", "emergency_stop_sent", "race_end"])]
    vlines = [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1, layer="below",
                   line=dict(color="#bbbbbb", width=1, dash="dash")) for t in gates["t"]]
    vlines += [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1,
                    line=dict(color="#dc3c3d", width=1)) for t in marks["t"]]  # fmt: skip
    fig.update_layout(shapes=list(fig.layout.shapes) + vlines)
    if len(gates):  # gate labels along the top of the first panel
        fig.add_trace(go.Scatter(
            x=gates["t"], y=[1] * len(gates), yaxis="y", mode="markers", showlegend=False,
            marker=dict(symbol="diamond", size=7, color=TEXT), text=gates["label"],
            hovertemplate="%{text}<extra></extra>",
        ), row=1, col=1)  # fmt: skip
        fig.data[-1].y = [float(s.pos_z.max()) + 0.1] * len(gates) if has_s else [1] * len(gates)
    # One legend per panel, placed at the panel's top right (after style(), which sets "legend").
    fig = style(fig, 210 * n + 80)
    for row in range(1, n + 1):
        dom = fig.layout[f"yaxis{'' if row == 1 else row}"].domain
        fig.layout[f"legend{'' if row == 1 else row}"] = dict(yref="paper",
            y=dom[1], yanchor="top", x=1.0, xanchor="left", font=dict(size=11, color=TEXT),
            bgcolor="rgba(255,255,255,0.8)",
        )  # fmt: skip
    if has_s:  # moved by the 3D slider (see SYNC_JS)
        fig.add_shape(type="line", name="cursor", xref="x", yref="paper", x0=0, x1=0, y0=0, y1=1,
                      line=dict(color=SERIES[6], width=2))  # fmt: skip
    t_end = s.t.iloc[-1] + 1.5 if has_s else None
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor="#999", spikedash="solid")
    if has_s:
        fig.update_xaxes(range=[-1.0, t_end])
    fig.update_xaxes(title_text="t [s] since first control step", row=n, col=1)
    fig.update_annotations(font=dict(size=13, color=TEXT), xanchor="left", x=0)
    fig.update_layout(hovermode="x unified", margin=dict(r=200), showlegend=True)
    return fig


# ----------------------------------------------------------------------------------- run page
SYNC_JS = """<script>
(function () {
  // Drone slider of the 3D view (data in layout.meta.drone, see add_drone_slider) and its link to
  // the time series: the slider time is the violet cursor line; clicking a series moves the slider.
  const f3 = document.getElementById("fig3d"), ts = document.getElementById("figts");
  if (!f3 || !f3.on || !f3.layout.meta || !f3.layout.meta.drone) return;
  const D = f3.layout.meta.drone, n = D.t.length, d = D.arm / Math.SQRT2;
  const f = (v, k) => (v === null || v === undefined) ? "–" : v.toFixed(k);
  let current = 0, timer = null, busy = false, pending = null;
  function geometry(i) {
    const x = D.qx[i], y = D.qy[i], z = D.qz[i], w = D.qw[i], p = [D.x[i], D.y[i], D.z[i]];
    const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
               [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
               [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
    const world = b => b === null ? [null, null, null] : [0, 1, 2].map(r => p[r] + R[r][0] * b[0] + R[r][1] * b[1] + R[r][2] * b[2]);
    const frac = D.thrust[i] === null ? 0.5 : Math.max(D.thrust[i] / D.thrust_cap, 0.02);
    const lines = [[[d, d, 0], [-d, -d, 0], null, [d, -d, 0], [-d, d, 0]],
                   [[0, 0, 0], [1.4 * D.arm, 0, 0]], [[0, 0, 0], [0, 0, D.thrust_len * frac]]].map(l => l.map(world));
    const xs = [[p[0]]].concat(lines.map(l => l.map(q => q[0])));
    const ys = [[p[1]]].concat(lines.map(l => l.map(q => q[1])));
    const zs = [[p[2]]].concat(lines.map(l => l.map(q => q[2])));
    return {x: xs, y: ys, z: zs};
  }
  function readout(i) {
    return `t ${f(D.t[i], 2)} s · speed ${f(D.speed[i], 2)} m/s · z ${f(D.z[i], 2)} m · gates passed ${D.gates[i]} · ` +
      `roll ${f(D.roll[i], 0)}° pitch ${f(D.pitch[i], 0)}° yaw ${f(D.yaw[i], 0)}°` +
      (D.thrust[i] === null ? "" : ` · thrust cmd ${f(D.thrust[i], 2)} N`);
  }
  function cursor(t) {
    if (!ts || !ts.layout) return;
    const k = (ts.layout.shapes || []).findIndex(s => s.name === "cursor");
    if (k >= 0) Plotly.relayout(ts, {[`shapes[${k}].x0`]: t, [`shapes[${k}].x1`]: t});
  }
  function show(i, moveSlider) {
    // coalesce updates: while one redraw runs, keep only the latest request
    if (busy) { pending = [i, moveSlider]; return; }
    busy = true; current = i;
    const layout = {"annotations[0].text": readout(i)};
    if (moveSlider) layout["sliders[0].active"] = i;
    Promise.resolve(Plotly.update(f3, geometry(i), layout, D.traces)).then(() => {
      cursor(D.t[i]);
      busy = false;
      if (pending) { const [j, m] = pending; pending = null; show(j, m); }
    });
  }
  function nearest(t) {
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (D.t[mid] < t) lo = mid; else hi = mid; }
    return Math.abs(D.t[lo] - t) <= Math.abs(D.t[hi] - t) ? lo : hi;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } }
  f3.on("plotly_sliderchange", e => { stop(); if (e.slider && e.slider.active !== current) show(e.slider.active, false); });
  f3.on("plotly_buttonclicked", e => {
    const what = e.button && e.button.args && e.button.args[0];
    stop();
    if (what !== "play") return;
    if (current >= n - 1) current = 0;
    const t0 = performance.now(), i0 = current;
    timer = setInterval(() => {  // real time; skips poses when drawing is slower than the log
      const i = Math.min(n - 1, nearest(D.t[i0] + (performance.now() - t0) / 1000));
      if (i !== current) show(i, true);
      if (i >= n - 1) stop();
    }, 40);
  });
  if (ts && ts.on) ts.on("plotly_click", e => {
    if (!e.points || !e.points.length) return;
    stop(); show(nearest(e.points[0].x), true);
  });
})();
</script>"""

def run_page(run: Run, day_href: str, js: str) -> str:
    idx = {k: (v if v not in ("", None) else "–") for k, v in run.index.items()}
    meta = run.meta
    cfg = meta.get("config", {})
    fields = [
        ("Run", html.escape(run.name)),
        ("Group", html.escape(idx.get("group", "") or "–")),
        ("Policy", html.escape(idx.get("policy", "") or "–")),
        ("Model", html.escape(run.index.get("model") or cfg.get("controller", {}).get("model_dir", "–"))),
        ("Thrust cap", html.escape(idx.get("action_thrust_max", "") or "–")),
        ("Outcome", badge(idx.get("outcome", ""))),
        ("Gates", f"{idx.get('gates_passed', '')} / {idx.get('gates_total', '')}"),
        ("Duration", f"{idx.get('duration_s', '')} s ({idx.get('steps', '')} steps)"),
        ("Battery", f"{idx.get('vbat_start_v', '–')} V at start, {idx.get('vbat_min_v', '–')} V min under load"),
        ("Started (UTC)", html.escape(meta.get("started_utc", ""))),
        ("Code", html.escape(f"{meta.get('code', {}).get('commit', '')[:10]}{' (dirty)' if meta.get('code', {}).get('dirty') else ''}")),
        ("Config", html.escape(Path(meta.get("config_file", {}).get("path", "")).name)),
        ("Controller", html.escape(cfg.get("controller", {}).get("file", ""))),
        ("Drone", html.escape(", ".join(f"{d.get('drone')} #{d.get('id')}" for d in cfg.get("deploy", {}).get("drones", [])))),
        ("Notes", html.escape(idx.get("notes", "") or "")),
        ("Recorder", html.escape(f"complete={run.summary.get('complete')}, dropped={run.summary.get('records_dropped')}")),
    ]  # fmt: skip
    if run.clock:
        c = run.clock
        fields.append(("Onboard clock", f"radio latency median {c['radio_latency_ms_median']:.1f} ms, "
                       f"p99 {c['radio_latency_ms_p99']:.1f} ms; clock model {c['model']}: rate difference "
                       f"{c['rate_ppm']:.0f} ppm ({c['rate_drift_ms']:.1f} ms over the log, corrected), "
                       f"fit residual {c['fit_residual_ms']:.1f} ms"))  # fmt: skip
    info = "<table>" + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in fields) + "</table>"
    ev_rows = [{"t": f"{e.t:.2f}", "kind": html.escape(e.kind), "label": html.escape(str(e.label))} for e in run.events.itertuples()]
    events = "<div class='events'>" + table_html(ev_rows, [("t", "t [s]"), ("kind", "kind"), ("label", "event")], {"t"}) + "</div>"
    parts = [
        f"<nav><a href='{day_href}'>← {html.escape(idx.get('date', 'day'))} overview</a></nav>",
        f"<h1>{html.escape(run.index.get('policy') or run.name)} · {html.escape(run.name)}</h1>",
        f"<div class='grid'><div>{info}</div><div><h2 style='margin-top:0'>Events</h2>{events}</div></div>",
    ]
    if len(run.steps):
        parts += [
            "<h2>Flight path <span class='muted'>(3D: drag to rotate; move the slider or press play to fly "
            "the drone along the path; clicking a time series jumps here)</span></h2>" + fig_div(fig_3d(run), "fig3d"),
            fig_div(fig_planes(run)),
        ]  # fmt: skip
    else:
        parts.append("<p class='muted'>No control step was recorded (no flight).</p>")
    if len(run.steps) or len(run.onboard):
        parts.append(
            "<h2>Time series</h2><p class='muted'>Dashed gray lines: gate passes. Red lines: termination, "
            "exceptions, race end, e-stop. Roll/pitch/yaw “mocap / host estimate” is the observation the policy saw; "
            "onboard pitch is sign-flipped to the same convention. The yaw command is an absolute angle "
            "(firmware yaw in angle mode). Click legend entries to hide series; "
            "drag to zoom, double-click to reset. The violet line is the time of the 3D slider; "
            "click any series to move the slider there.</p>" + fig_div(fig_timeseries(run), "figts")
        )  # fmt: skip
        parts.append(SYNC_JS)
    return page(f"{run.name} – flight report", "\n".join(parts), js)


# ----------------------------------------------------------------------------------- day page
def group_order(runs: list[Run]) -> list[str]:
    """Groups in the order their first run was flown."""
    first = {}
    for r in sorted(runs, key=lambda r: r.meta.get("started_utc", "")):
        first.setdefault(r.index.get("group") or "(ungrouped)", None)
    return list(first)


def fig_day_paths(runs: list[Run]) -> go.Figure:
    groups = defaultdict(list)
    for r in runs:
        groups[r.index.get("group") or "(ungrouped)"].append(r)
    names = group_order(runs)
    ncols = 3
    nrows = (len(names) + ncols - 1) // ncols
    titles = [f"{g} ({len(groups[g])})" for g in names]
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, horizontal_spacing=0.05, vertical_spacing=0.08)
    seen = set()
    for i, g in enumerate(names):
        row, col = i // ncols + 1, i % ncols + 1
        ref = groups[g][0].track
        rots = gate_rotations(ref)
        segs = none_join([gate_square(p, rt, GATE_OUTER)[:, [0, 1]] for p, rt in zip(ref["gates_pos"], rots)])
        fig.add_trace(go.Scatter(x=segs[:, 0], y=segs[:, 1], mode="lines", line=dict(color=GATE_COLOR, width=3),
                                 showlegend=False, hoverinfo="skip"), row=row, col=col)  # fmt: skip
        if len(ref["obstacles_pos"]):
            fig.add_trace(go.Scatter(x=ref["obstacles_pos"][:, 0], y=ref["obstacles_pos"][:, 1], mode="markers",
                                     marker=dict(size=7, color=OBSTACLE_COLOR), showlegend=False, hoverinfo="skip"),
                          row=row, col=col)  # fmt: skip
        for r in groups[g]:
            if not len(r.steps):
                continue
            out = r.index.get("outcome", "")
            color = outcome_color(out)
            s = r.steps
            label = f"{r.name}<br>{out}, {r.index.get('gates_passed')} gates, {r.index.get('duration_s')} s"
            fig.add_trace(go.Scatter(
                x=s.pos_x, y=s.pos_y, mode="lines", line=dict(color=color, width=1.5), opacity=0.85,
                name=out, legendgroup=out, showlegend=out not in seen, hovertemplate=label + "<extra></extra>",
            ), row=row, col=col)  # fmt: skip
            seen.add(out)
            fig.add_trace(go.Scatter(
                x=[s.pos_x.iloc[-1]], y=[s.pos_y.iloc[-1]], mode="markers", legendgroup=out, showlegend=False,
                marker=dict(symbol="x", size=10, color=color, line=dict(color="#fff", width=1)),
                hovertemplate=label + "<extra></extra>",
            ), row=row, col=col)  # fmt: skip
        axis = "" if i == 0 else str(i + 1)
        fig.update_yaxes(scaleanchor=f"x{axis}", scaleratio=1, row=row, col=col)
    fig.update_annotations(font=dict(size=12, color=TEXT))
    return style(fig, 380 * nrows + 60)


def fig_day_gates(runs: list[Run]) -> go.Figure:
    rows = [r for r in runs if len(r.steps)]
    fig = go.Figure()
    for out in sorted({r.index.get("outcome", "") for r in rows}):
        sel = [r for r in rows if r.index.get("outcome", "") == out]
        fig.add_trace(go.Scatter(
            x=[r.index.get("group") or "(ungrouped)" for r in sel],
            y=[float(r.index.get("gates_passed") or 0) for r in sel],
            mode="markers", name=out, marker=dict(size=11, color=outcome_color(out), line=dict(color="#fff", width=2)),
            text=[f"{r.name}<br>{r.index.get('duration_s')} s, vbat start {r.index.get('vbat_start_v')} V" for r in sel],
            hovertemplate="%{x}<br>%{y} gates<br>%{text}<extra>" + out + "</extra>",
        ))  # fmt: skip
    fig.update_layout(yaxis_title="gates passed", scattermode="group",
                      xaxis=dict(categoryorder="array", categoryarray=group_order(runs)))  # fmt: skip
    return style(fig, 420)


def day_page(date: str, runs: list[Run], run_hrefs: dict[str, str], js: str) -> str:
    cols = [
        ("time", "time (UTC)"), ("group", "group"), ("run", "run"), ("outcome", "outcome"), ("gates", "gates"),
        ("duration_s", "duration [s]"), ("max_x", "max x [m]"), ("max_collective_pwm", "max PWM"),
        ("vbat_start_v", "vbat start [V]"), ("vbat_min_v", "vbat min [V]"), ("notes", "notes"),
    ]  # fmt: skip
    rows = []
    for r in sorted(runs, key=lambda r: r.meta.get("started_utc", "")):
        i = r.index
        rows.append({
            "time": html.escape(r.meta.get("started_utc", "")[11:19]),
            "group": html.escape(i.get("group", "")),
            "run": f"<a href='{run_hrefs[r.name]}'>{html.escape(r.name)}</a>",
            "outcome": badge(i.get("outcome", "")),
            "gates": f"{i.get('gates_passed', '')}/{i.get('gates_total', '')}",
            **{k: html.escape(str(i.get(k, ""))) for k in ("duration_s", "max_x", "max_collective_pwm", "vbat_start_v", "vbat_min_v", "notes")},
        })  # fmt: skip
    body = [
        "<nav><a href='../index.html'>← all days</a></nav>",
        f"<h1>Flights on {html.escape(date)}</h1>",
        f"<p class='muted'>{len(runs)} runs. Lines in the top views are colored by outcome; × marks where a run ended. "
        "Hover a line for the run, click an outcome in the legend to hide it.</p>",
        fig_div(fig_day_paths(runs)),
        "<h2>Gates passed per run</h2>",
        fig_div(fig_day_gates(runs)),
        "<h2>Runs</h2>",
        table_html(rows, cols, {"duration_s", "max_x", "max_collective_pwm", "vbat_start_v", "vbat_min_v"}),
    ]  # fmt: skip
    return page(f"Flights {date}", "\n".join(body), js)


def root_page(days: dict[str, int]) -> str:
    items = "".join(f"<li><a href='{d}/index.html'>{d}</a> <span class='muted'>({n} runs)</span></li>" for d, n in sorted(days.items()))
    return page("Flight reports", f"<h1>Flight reports</h1><ul>{items}</ul>", "plotly.min.js")


# --------------------------------------------------------------------------------------- output
def run_output(path: Path, out: Path) -> Path:
    """Where a run's page goes: reports/ mirrors runs/ (date, group folders, run)."""
    rel = Path(path).resolve().relative_to(ROOT / "runs")
    return out / rel.parent / f"{rel.name}.html"


def run_date(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT / "runs").parts[0]


def ensure_js(out: Path) -> Path:
    js_file = out / "plotly.min.js"
    if not js_file.exists():
        out.mkdir(parents=True, exist_ok=True)
        js_file.write_text(plotly.offline.get_plotlyjs())
    return js_file


def write_run(run: Run, out: Path) -> Path:
    run.index.setdefault("date", run_date(run.path))
    target = run_output(run.path, out)
    target.parent.mkdir(parents=True, exist_ok=True)
    js = os.path.relpath(ensure_js(out), target.parent)
    day_href = os.path.relpath(out / run_date(run.path) / "index.html", target.parent)
    target.write_text(run_page(run, day_href, js))
    return target


def write_day(date: str, runs: list[Run], out: Path) -> Path:
    day_dir = out / date
    day_dir.mkdir(parents=True, exist_ok=True)
    hrefs = {r.name: os.path.relpath(run_output(r.path, out), day_dir) for r in runs}
    target = day_dir / "index.html"
    target.write_text(day_page(date, runs, hrefs, os.path.relpath(ensure_js(out), day_dir)))
    return target


def write_root(out: Path) -> Path:
    days = {d.name: len(find_runs(d)) for d in (ROOT / "runs").iterdir() if d.is_dir()}
    target = out / "index.html"
    out.mkdir(parents=True, exist_ok=True)
    ensure_js(out)
    target.write_text(root_page(days))
    return target


# ----------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", default=["runs"], help="run folders, groups or days (default: runs/)")
    parser.add_argument("--out", default=str(ROOT / "reports"), help="output folder (default: reports/)")
    args = parser.parse_args()
    out = Path(args.out)
    by_day: dict[str, list[Run]] = defaultdict(list)
    for path in find_runs(*args.targets):
        try:
            run = load_run(path)
        except Exception as e:  # a broken run should not stop the other reports
            print(f"skip {path}: {type(e).__name__}: {e}")
            continue
        write_run(run, out)
        by_day[run_date(path)].append(run)
    for date, runs in by_day.items():
        print(f"{date}: {len(runs)} runs -> {write_day(date, runs, out)}")
    write_root(out)


if __name__ == "__main__":
    main()
