"""Sys-id flights: host thrust setpoint vs. Mellinger output vs. motor commands after the cap.

Usage (from the repository root):
    pixi run sysid-motors                       # runs/2026-12-03/sys_id -> reports/analysis/sysid_motors.html
    pixi run sysid-motors runs/<date>/<group>   # other recordings

One section per run, one figure per panel (the page can show any subset), all signals on the host clock (onboard samples mapped by flightlog's clock fit):

1. Per motor, in PWM units [0, 65535]:
   - host setpoint: the collective PWM sent with each attitude command (65535 = 0.8 N total);
   - Mellinger output: ctrlMel.cmd_thrust (= control->thrust, the collective before mixing; in
     attitude mode the firmware passes the setpoint through, but firmware 2026.08 (cf1) clamps the
     RPYT setpoint at 60000 in crtp_commander_rpyt.c; cf2's untagged build, like bitcraze master,
     passes 65535);
   - motor.m1..m4: motor_ratios, written in motorsSetRatio after battery compensation,
     powerDistributionCap and the idle floor (powerDist.idleThrust = 7000). This is a fraction of
     the battery voltage, not of 0.2 N, so it sits above the setpoint when the battery is low;
   - reconstructed max request: the firmware chain rebuilt from the logged Mellinger output
     (legacy mixing m = T -/+ roll/2 -/+ pitch/2 -/+ yaw, then motorsCompensateBatteryVoltage with
     the firmware's low-pass battery filter). Above 65535, powerDistributionCap subtracts the excess
     from all four motors.
2. Summed over the motors, in N: setpoint and Mellinger output converted with 0.8 N / 65535, and
   the sum of the four motors after the cap converted to thrust with the firmware's cubic
   T(mX / 65535 * V_bat_filtered). Without capping, the sum equals the Mellinger output (the torque
   terms cancel); a gap means the cap (or the idle floor) took thrust away, or the curve is off.
3. Achieved collective thrust in N, against the setpoint and the motor sum: mass x
   specific force along body z (mass 44.185 g for large-pack runs, weighed with drone 2; the sim's
   43.4 g otherwise), plus the drag the sim would apply at the mocap velocity along body
   z (thrust = m f + 0.0248 N s/m * v_bz). From the accelerometer (acc.z as logged, after the
   firmware's 30 Hz low-pass, and as a 100 ms centred mean) and from mocap (second derivative of a
   quadratic fitted to the positions within +-100 ms, as on the acceleration pages). Dashed: what
   the training sim would deliver for the host's commands: crazyflow's first_principles rotor
   spin-up/down of cf21B_500 at 500 Hz, capped at 0.8 N, all motors equal (no torques), no radio
   delay (accel_compare.rotor_thrust).
4. Mellinger torque terms (ctrlMel.cmd_roll/pitch/yaw, PWM units, clamped to +-32000).
5. Battery: pm.vbatMV raw and with the firmware filter used for compensation.

Grey bands: at least one logged motor at 65535.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accel_compare as ac  # noqa: E402
import flight_report as fr  # noqa: E402
from flightlog import ROOT, find_runs, load_run  # noqa: E402

DEFAULT_RUNS = ROOT / "runs/2026-12-03/sys_id"
PWM_MAX = 65535.0
TOTAL_MAX_N = 0.8  # host mapping: 65535 PWM = 0.8 N collective
THRUST_MAX = 0.2  # firmware THRUST_MAX per motor (platform_defaults_cf21bl.h)
THRUST_MIN = 0.02136263065537499
C = (-0.014058926705279723, 0.04265273261724981, 0.0018327760144017432, 0.0020576974784587178)
IDLE = 7000.0
# batteryCompensation runs every stabilizer tick (1 kHz) with b = 0.01; the log has 100 Hz samples
B_100HZ = 1 - (1 - 0.01) ** 10
MOTOR_COLORS = [fr.SERIES[i] for i in (0, 1, 2, 6)]


def describe(run) -> dict:
    """Drone, pack and run number from the folder name (sysid_<n>_cf<d>_<size>_batt_<k>) and metadata."""
    md = json.loads((run.path / "metadata.json").read_text())
    drone = md["config"]["deploy"]["drones"][0]["id"]
    m = re.search(r"sysid_(\d+)(?:_cf\d+_(small|large)_batt_(\d+))?(_fail)?", run.name)
    num, size, k, fail = m.groups() if m else ("?", None, None, None)
    pack = f"{size} pack {k}" if size else "pack ?"
    rest = run.events[run.events.kind == "battery_rest"]
    return dict(num=num, drone=f"cf{drone}", pack=pack, fail=bool(fail),
                label=f"#{num} cf{drone} · {pack}" + (" (stopped early)" if fail else ""),
                v_rest=float(json.loads(rest.iloc[0].detail).get("volt", np.nan)) if len(rest) else np.nan)  # fmt: skip


def thrust_of_voltage(v: np.ndarray) -> np.ndarray:
    return C[0] + C[1] * v + C[2] * v**2 + C[3] * v**3


def voltage_of_thrust(t: np.ndarray) -> np.ndarray:
    """Inverse of the cubic (monotonic on [0, 6] V), by bisection, vectorized."""
    lo, hi = np.zeros_like(t), np.full_like(t, 6.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        low = thrust_of_voltage(mid) < t
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def battery_filter(v: np.ndarray) -> np.ndarray:
    out = np.empty_like(v)
    s = 4.2  # firmware start value
    for i, x in enumerate(v):
        s += B_100HZ * (x - s) if np.isfinite(x) else 0.0
        out[i] = s
    return out


def reconstruct_request(o, vf: np.ndarray) -> np.ndarray:
    """motorThrustBatCompUncapped (motor.mXreq) rebuilt from the Mellinger output, shape (n, 4)."""
    T = o["ctrlMel.cmd_thrust"].to_numpy(float)
    r = np.trunc(o["ctrlMel.cmd_roll"].to_numpy(float) / 2)
    p = np.trunc(o["ctrlMel.cmd_pitch"].to_numpy(float) / 2)
    y = o["ctrlMel.cmd_yaw"].to_numpy(float)
    m = np.stack([T - r + p + y, T - r - p - y, T + r - p + y, T + r + p - y], 1)
    thrust = m / PWM_MAX * THRUST_MAX
    req = voltage_of_thrust(thrust) / vf[:, None] * PWM_MAX
    return np.where(thrust < THRUST_MIN, 0.0, req)


def saturated_spans(t: np.ndarray, sat: np.ndarray) -> list[tuple[float, float]]:
    spans, start = [], None
    for ti, s in zip(t, sat):
        if s and start is None:
            start = ti
        elif not s and start is not None:
            spans.append((start, ti))
            start = None
    if start is not None:
        spans.append((start, t[-1]))
    return spans


SIGNALS = ["motor.m1", "motor.m2", "motor.m3", "motor.m4", "vbat_v", "ctrlMel.cmd_thrust", "ctrlMel.cmd_roll",
           "ctrlMel.cmd_pitch", "ctrlMel.cmd_yaw"]  # fmt: skip


def resample_blocks(o):
    """One row per block-0 sample, the other blocks linearly interpolated onto it.

    The onboard table has a row per firmware time stamp. Blocks with different stamps (on cf2 they
    are usually 1 ms apart) end up in different rows, so motor.m1 (block 0) and motor.m2..m4
    (block 1) rarely share a row without this.
    """
    base = o[o["motor.m1"].notna()].reset_index(drop=True)
    t = base["t"].to_numpy(float)
    for c in SIGNALS:
        ok = o[c].notna().to_numpy()
        base[c] = np.interp(t, o["t"].to_numpy(float)[ok], o[c].to_numpy(float)[ok])
    return base


# Mass for the achieved thrust: drone 2 with a large pack weighed 44.185 g (2026-12-04); the large
# packs weigh about the same, so all large-pack runs use it. Other runs use the sim mass.
MASS_LARGE_PACK = 0.044185


def run_mass(info: dict) -> float:
    return MASS_LARGE_PACK if info["pack"].startswith("large") else ac.M


SIM_MAX_N = 0.8  # training sim: collective thrust limit
IMU_SMOOTH = 10  # samples: 100 ms centred moving average of the 100 Hz accelerometer


def body_z_velocity(steps, t: np.ndarray) -> np.ndarray:
    """Mocap velocity along body z [m/s] at times t."""
    q = np.stack([np.interp(t, steps.t, steps[f"quat_{a}"]) for a in "xyzw"], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T  # third column of the rotation matrix
    bz = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
    v = np.stack([np.interp(t, steps.t, steps[f"vel_{a}"]) for a in "xyz"], 1)
    return np.einsum("nj,nj->n", bz, v)


def achieved_thrust(run, o, mass: float) -> dict:
    """Collective thrust [N] the drone achieved: mass x specific force along body z, plus the drag.

    Specific force = (thrust + drag) / m with the sim's linear body-z drag (DRAG_ZZ < 0), so
    thrust = m * f - DRAG_ZZ * v_bz (m from run_mass) with the mocap velocity along body z at that time.
    Accelerometer: acc.z (g units, firmware 30 Hz low-pass) as logged and as a 100 ms centred moving
    average. Mocap: second derivative of a least-squares quadratic over +-100 ms of positions
    (accel_compare.mocap_acc), plus gravity, projected on body z.
    """
    s = run.steps
    t = o["t"].to_numpy(float)
    f_imu = ac.G * o["acc.z"].to_numpy(float)
    th_imu = mass * f_imu - ac.DRAG_ZZ * body_z_velocity(s, t)
    th_imu_s = (pd.Series(th_imu).rolling(IMU_SMOOTH, center=True, min_periods=IMU_SMOOTH // 2).mean().to_numpy())
    sig = ac.signals(run)
    t_moc = sig["t_moc"]
    th_moc = mass * sig["moc_s"] - ac.DRAG_ZZ * body_z_velocity(s, t_moc)
    # sim: crazyflow's rotor spin-up/down (first_principles, cf21B_500) on the host's commands
    t_sim = np.arange(float(s.t.iloc[0]), float(s.t.iloc[-1]), 0.01)
    th_sim = ac.rotor_thrust(s.t.to_numpy(float), s.action_3.to_numpy(float), t_sim, SIM_MAX_N)
    return dict(th_imu=th_imu, th_imu_s=th_imu_s, t_moc=t_moc, th_moc=th_moc, t_sim=t_sim, th_sim=th_sim)


def analyse(path: Path) -> dict | None:
    run = load_run(path)
    s, o = run.steps, run.onboard
    if o.empty or "ctrlMel.cmd_thrust" not in o:
        return None
    o = resample_blocks(o.sort_values("t").reset_index(drop=True))
    vf = battery_filter(o["vbat_v"].to_numpy(float))
    motors = np.stack([o[f"motor.m{i}"].to_numpy(float) for i in range(1, 5)], 1)
    req = reconstruct_request(o, vf)
    motor_n = np.where(motors > 0, thrust_of_voltage(motors / PWM_MAX * vf[:, None]), 0.0)
    info = describe(run)
    ach = achieved_thrust(run, o, run_mass(info))
    return dict(run=run, info=info, mass=run_mass(info), s=s, o=o, vf=vf, motors=motors, req=req, motor_n=motor_n, **ach)


def compact(fig: go.Figure) -> go.Figure:
    """Store trace data as small typed arrays (plotly writes numpy arrays as base64 bdata)."""
    for tr in fig.data:
        for key in ("x", "y"):
            v = getattr(tr, key, None)
            if v is None or isinstance(v, str):
                continue
            a = np.asarray(v)
            if a.dtype.kind not in "fiu":
                continue
            fin = a[np.isfinite(a)] if a.dtype.kind == "f" else a
            if fin.size and np.all(fin == np.round(fin)) and fin.min() >= 0 and fin.max() <= 65535 and fin.size == a.size:
                a = a.astype(np.uint16)
            elif fin.size and np.all(fin == np.round(fin)) and np.abs(fin).max() <= 32767 and fin.size == a.size:
                a = a.astype(np.int16)
            else:
                a = a.astype(np.float32)
            tr[key] = a
    return fig


PANELS = [("motor", "per motor [PWM]", 430), ("sum", "summed over motors [N]", 330),
          ("achieved", "collective thrust: commanded vs achieved [N]", 360),
          ("torque", "Mellinger torque terms [PWM]", 260), ("battery", "battery [V]", 260)]  # fmt: skip


def fig_panels(r: dict) -> dict[str, go.Figure]:
    """One figure per panel (see PANELS), so the page can show any subset; zoom is linked in the page."""
    s, o, t = r["s"], r["o"], r["o"]["t"].to_numpy(float)
    figs = {key: go.Figure() for key, _, _ in PANELS}
    maneuver = (s["policy_maneuver"].fillna("").astype(str) + " " + s["policy_phase"].fillna("").astype(str)).to_numpy()
    hv = dict(shape="hv")
    # per motor
    f = figs["motor"]
    f.add_scattergl(x=s.t, y=s.cmd_collective_pwm, name="host setpoint", line=dict(color=fr.TEXT, width=2.2, **hv),
                    customdata=maneuver, hovertemplate="%{y:.0f}<br>%{customdata}")  # fmt: skip
    f.add_scattergl(x=t, y=o["ctrlMel.cmd_thrust"], name="Mellinger output (collective)",
                    line=dict(color=fr.SERIES[3], width=1.6, dash="dash"))  # fmt: skip
    for i in range(4):
        f.add_scattergl(x=t, y=r["motors"][:, i], name=f"motor m{i + 1} (after cap)", line=dict(color=MOTOR_COLORS[i], width=1))
    f.add_scattergl(x=t, y=r["req"].max(1), name="max request before cap (reconstructed)",
                    line=dict(color=fr.SERIES[7], width=1, dash="dot"))  # fmt: skip
    for y, label in ((PWM_MAX, "65535 cap"), (IDLE, "idle 7000")):
        f.add_hline(y=y, line=dict(color="#999999", width=1, dash="dot"), annotation_text=label, annotation_font_color=fr.TEXT_2)
    # summed
    f, k = figs["sum"], TOTAL_MAX_N / PWM_MAX
    f.add_scattergl(x=s.t, y=s.cmd_collective_pwm * k, name="host setpoint", line=dict(color=fr.TEXT, width=2.2, **hv),
                    customdata=maneuver, hovertemplate="%{y:.3f} N<br>%{customdata}")  # fmt: skip
    f.add_scattergl(x=t, y=o["ctrlMel.cmd_thrust"] * k, name="Mellinger output (collective)",
                    line=dict(color=fr.SERIES[3], width=1.6, dash="dash"))  # fmt: skip
    f.add_scattergl(x=t, y=r["motor_n"].sum(1), name="Σ m1..m4 after cap, via thrust curve",
                    line=dict(color=fr.SERIES[5], width=1.6), hovertemplate="%{y:.3f} N")  # fmt: skip
    f.add_hline(y=TOTAL_MAX_N, line=dict(color="#999999", width=1, dash="dot"))
    # achieved collective thrust (sim mass, drag added back)
    f = figs["achieved"]
    f.add_scattergl(x=s.t, y=s.cmd_collective_pwm * k, name="host setpoint", line=dict(color=fr.TEXT, width=2, **hv),
                    customdata=maneuver, hovertemplate="%{y:.3f} N<br>%{customdata}")  # fmt: skip
    f.add_scattergl(x=t, y=r["motor_n"].sum(1), name="Σ m1..m4 after cap, via thrust curve",
                    line=dict(color=fr.SERIES[5], width=1.4), hovertemplate="%{y:.3f} N")  # fmt: skip
    f.add_scattergl(x=r["t_sim"], y=r["th_sim"], name="sim: crazyflow rotor model on the setpoint",
                    line=dict(color=fr.SERIES[6], width=1.6, dash="dash"), hovertemplate="%{y:.3f} N")  # fmt: skip
    f.add_scattergl(x=t, y=r["th_imu"], name="accelerometer", line=dict(color="#b8c7d9", width=1), hovertemplate="%{y:.3f} N")
    f.add_scattergl(x=t, y=r["th_imu_s"], name="accelerometer, 100 ms mean", line=dict(color=fr.SERIES[0], width=1.6),
                    hovertemplate="%{y:.3f} N")  # fmt: skip
    f.add_scattergl(x=r["t_moc"], y=r["th_moc"], name="mocap, quadratic fit ±100 ms", line=dict(color=fr.SERIES[1], width=1.6),
                    hovertemplate="%{y:.3f} N")  # fmt: skip
    f.add_hline(y=TOTAL_MAX_N, line=dict(color="#999999", width=1, dash="dot"))
    # torque terms
    for name, c in (("cmd_roll", 4), ("cmd_pitch", 6), ("cmd_yaw", 2)):
        figs["torque"].add_scattergl(x=t, y=o[f"ctrlMel.{name}"], name=f"Mellinger {name}", line=dict(color=fr.SERIES[c], width=1))
    # battery (10 Hz is plenty)
    d = slice(None, None, 10)
    figs["battery"].add_scattergl(x=t[d], y=o["vbat_v"].to_numpy(float)[d], name="vbat raw", line=dict(color="#b0b0b0", width=1))
    figs["battery"].add_scattergl(x=t[d], y=r["vf"][d], name="vbat filtered (firmware)", line=dict(color=fr.TEXT, width=1.4))
    # saturation bands, added in one go (add_vrect per span is very slow with hundreds of spans)
    bands = tuple(dict(type="rect", xref="x", yref="y domain", x0=a, x1=max(b, a + 0.01), y0=0, y1=1,
                       fillcolor="rgba(0,0,0,0.10)", line_width=0, layer="below")
                  for a, b in saturated_spans(t, (r["motors"] >= PWM_MAX).any(1)))  # fmt: skip
    x_range = [float(min(t[0], s.t.iloc[0])), float(max(t[-1], s.t.iloc[-1]))]
    for key, title, height in PANELS:
        f = figs[key]
        if key in ("motor", "sum", "achieved"):
            f.layout.shapes = tuple(f.layout.shapes) + bands
        f.update_layout(hovermode="x unified")
        fr.style(f, height)
        f.update_layout(margin=dict(t=48, b=36))
        f.update_xaxes(range=x_range, title_text="time [s]")
        compact(f)
    return figs


def stats(r: dict) -> dict:
    s, o, m = r["s"], r["o"], r["motors"]
    t = o["t"].to_numpy(float)
    # motors on, while the host sends attitude setpoints (not the cleanup go_to / landing)
    air = (o["ctrlMel.cmd_thrust"].to_numpy(float) > 0) & (t >= s.t.min()) & (t <= s.t.max())
    host_on_onboard = np.interp(t, s.t, s.cmd_collective_pwm)
    mel = o["ctrlMel.cmd_thrust"].to_numpy(float)
    sat = (m >= PWM_MAX).any(1) & air
    req_over = (r["req"].max(1) > PWM_MAX) & air
    gap = (mel * TOTAL_MAX_N / PWM_MAX - r["motor_n"].sum(1))[air]
    return {
        "run": html.escape(r["info"]["label"]),
        "vrest": f"{r['info']['v_rest']:.2f}",
        "air": f"{air.sum() / 100:.1f}",
        "mel_vs_host": f"{np.median(np.abs(mel - host_on_onboard)[air]):.0f}",
        "sat": f"{sat.sum() / max(air.sum(), 1):.1%}",
        "req_over": f"{req_over.sum() / max(air.sum(), 1):.1%}",
        "gap_sat": f"{np.median(gap[sat[air]]):.3f}" if sat.any() else "–",
        "gap_free": f"{np.median(gap[~sat[air]]):.3f}",
        "host_max": f"{s.cmd_collective_pwm.max():.0f}",
        "mel_max": f"{np.percentile(mel[air], 99.9):.0f}",
    }


COLS = [("run", "run (drone, pack)"), ("vrest", "battery at rest [V]"), ("air", "motors on [s]"),
        ("mel_vs_host", "|Mellinger − host| median [PWM]"), ("host_max", "host max [PWM]"),
        ("mel_max", "Mellinger 99.9 % [PWM]"), ("sat", "a motor at 65535"),
        ("req_over", "reconstructed request > 65535"), ("gap_free", "Mellinger − Σ motors, unsaturated [N]"),
        ("gap_sat", "Mellinger − Σ motors, saturated [N]")]  # fmt: skip


FILTER_CSS = """
.filters { display: flex; flex-wrap: wrap; gap: 8px 24px; margin: 16px 0; align-items: center; }
.filters span { color: #666666; margin-right: 6px; }
.filters button { font: inherit; padding: 6px 14px; min-height: 36px; border: 1px solid #cccccc;
                  background: #fff; color: #191919; cursor: pointer; }
.filters button + button { border-left: 0; }
.filters button[aria-pressed=true] { background: #191919; color: #fff; border-color: #191919; }
.filters button:focus-visible { outline: 2px solid #257de0; outline-offset: 2px; }
.panels label { display: inline-flex; align-items: center; gap: 6px; min-height: 36px; cursor: pointer; }
.panels input { width: 18px; height: 18px; }
section { margin-top: 28px; border-top: 1px solid #e6e6e6; }
section h2 { margin: 14px 0 0; }
section h3 { font-size: 13px; font-weight: 600; margin: 12px 0 0; color: #191919; }
.zoom select { font: inherit; min-height: 36px; padding: 4px 8px; border: 1px solid #cccccc; background: #fff;
               color: #191919; max-width: 100%; }
.zoom button { border-left: 1px solid #cccccc !important; }
.hidden { display: none; }
"""

FILTER_JS = """
<script>{
const sel = {drone: 'all', pack: 'all'};
const panelOn = k => document.querySelector(`[data-panel-toggle="${k}"]`).checked;
function apply() {
  let n = 0;
  for (const el of document.querySelectorAll('[data-drone]')) {
    const show = (sel.drone === 'all' || el.dataset.drone === sel.drone) &&
                 (sel.pack === 'all' || el.dataset.pack === sel.pack);
    el.classList.toggle('hidden', !show);
    if (show && el.tagName === 'SECTION') n++;
  }
  for (const p of document.querySelectorAll('[data-panel]')) p.classList.toggle('hidden', !panelOn(p.dataset.panel));
  document.getElementById('nshown').textContent = n ? n + (n === 1 ? ' run' : ' runs') : 'no run matches';
  for (const b of document.querySelectorAll('.filters button'))
    b.setAttribute('aria-pressed', String(sel[b.dataset.key] === b.dataset.val));
}
for (const b of document.querySelectorAll('.filters button'))
  b.addEventListener('click', () => { sel[b.dataset.key] = b.dataset.val; apply(); });
for (const c of document.querySelectorAll('[data-panel-toggle]')) c.addEventListener('change', apply);
// Plots are created when they come near the screen and purged when far away (WebGL context limit).
// Zoom and pan in one panel move the time axis of the run's other panels.
const config = {displaylogo: false, responsive: true};
function syncFrom(sec, g, ev) {
  let range = null;
  if ('xaxis.range[0]' in ev) range = [ev['xaxis.range[0]'], ev['xaxis.range[1]']];
  else if ('xaxis.range' in ev) range = ev['xaxis.range'];
  else if (ev['xaxis.autorange']) range = g.layout.xaxis.range.slice();
  if (!range || sec._busy) return;
  sec._range = range;
  sec._fit = false;
  sec._busy = true;
  const others = [...sec.querySelectorAll('.plot')].filter(o => o !== g && o._live);
  Promise.all(others.map(o => Plotly.relayout(o, {'xaxis.range': range}))).finally(() => { sec._busy = false; });
}
function yFit(g, r) {
  let lo = Infinity, hi = -Infinity;
  for (const tr of g._fullData || []) {
    if (tr.visible !== true || !tr.x || !tr.y) continue;
    for (let i = 0; i < tr.x.length; i++) {
      const x = tr.x[i], y = tr.y[i];
      if (x >= r[0] && x <= r[1] && Number.isFinite(y)) { if (y < lo) lo = y; if (y > hi) hi = y; }
    }
  }
  if (!Number.isFinite(lo)) return null;
  const pad = Math.max((hi - lo) * 0.06, Math.abs(hi) * 0.01, 1e-3);
  return [lo - pad, hi + pad];
}
function zoomPlot(g, sec) {  // x to the section's range (or whole flight), y fitted to what is visible
  if (!g._live || !g._fullLayout) return Promise.resolve();
  if (!sec._range) return Plotly.relayout(g, {'xaxis.autorange': true, 'yaxis.autorange': true});
  const upd = {'xaxis.range': sec._range.slice()}, y = yFit(g, sec._range);
  if (y) upd['yaxis.range'] = y;
  return Plotly.relayout(g, upd);
}
function show(div) {
  if (div._live) return;
  div._live = true;
  const fig = JSON.parse(div.nextElementSibling.textContent);
  const sec = div.closest('section');
  if (sec._range) fig.layout.xaxis = Object.assign(fig.layout.xaxis || {}, {range: sec._range, autorange: false});
  Plotly.newPlot(div, fig.data, fig.layout, config).then(() => {
    div.on('plotly_relayout', ev => syncFrom(sec, div, ev));
    if (sec._range && sec._fit) { sec._busy = true; zoomPlot(div, sec).finally(() => { sec._busy = false; }); }
  });
}
const msel = document.getElementById('maneuver');
function zoomManeuver() {
  const lab = msel.value;
  for (const sec of document.querySelectorAll('section')) {
    const w = lab ? JSON.parse(sec.dataset.maneuvers)[lab] : null;
    sec._range = w ? [w[0] - 0.3, w[1] + 0.3] : null;
    sec._fit = !!w;
    sec._busy = true;
    Promise.all([...sec.querySelectorAll('.plot')].map(g => zoomPlot(g, sec))).finally(() => { sec._busy = false; });
  }
}
msel.addEventListener('change', zoomManeuver);
for (const [id, step] of [['man-prev', -1], ['man-next', 1]])
  document.getElementById(id).addEventListener('click', () => {
    const n = msel.options.length;
    msel.selectedIndex = (msel.selectedIndex + step + n) % n;
    zoomManeuver();
  });
function drop(div) {
  if (!div._live) return;
  div._live = false;
  Plotly.purge(div);
}
const near = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) show(e.target); }, {rootMargin: '400px 0px'});
const far = new IntersectionObserver(es => { for (const e of es) if (!e.isIntersecting) drop(e.target); }, {rootMargin: '1000px 0px'});
for (const div of document.querySelectorAll('.plot')) { near.observe(div); far.observe(div); }
apply();
}</script>
"""


def maneuver_windows(r: dict) -> dict[str, list[float]]:
    """Time window [start, end] of every labelled maneuver (maneuver, catch and settle phases)."""
    st_ = r["s"]
    idx = st_["policy_maneuver_index"].to_numpy()
    t = st_["t"].to_numpy(float)
    out = {}
    for i in sorted(set(idx[idx >= 0])):
        sel = idx == i
        label = str(st_["policy_maneuver"][sel].iloc[0] or "")
        if not label or label == "nan":  # unlabelled tail (drift)
            continue
        later = t[idx > i]
        out[label] = [round(float(t[sel][0]), 3), round(float(later[0] if later.size else t[sel][-1]), 3)]
    return out


def maneuver_select_html(runs: list[dict]) -> str:
    """Selector over the maneuvers of the first run (all runs fly the same sequence), grouped by kind."""
    labels = list(maneuver_windows(runs[0])) if runs else []
    groups: dict[str, list[str]] = {}
    for lab in labels:
        kind = lab.split(" ", 2)[1] if " " in lab else lab
        groups.setdefault({"step": "thrust steps", "prbs": "prbs", "doublet": "doublets",
                           "sat": "saturated doublets"}.get(kind, kind), []).append(lab)  # fmt: skip
    opts = "<option value=''>whole flight</option>" + "".join(
        f"<optgroup label='{html.escape(g)}'>" + "".join(f"<option>{html.escape(lab)}</option>" for lab in labs) + "</optgroup>"
        for g, labs in groups.items()
    )
    return ("<div class='filters zoom'><span>zoom to maneuver</span>"
            "<button type='button' id='man-prev' aria-label='previous maneuver'>◀</button>"
            f"<select id='maneuver'>{opts}</select>"
            "<button type='button' id='man-next' aria-label='next maneuver'>▶</button>"
            "<span>every run zooms to its own time window of the maneuver; c0/c1 = first/second cycle</span></div>")


def pack_size(info: dict) -> str:
    return next((k for k in ("small", "large") if info["pack"].startswith(k)), "unknown")


def lazy_div(fig: go.Figure, height: int) -> str:
    """Placeholder plus the figure as JSON; the page plots it only while it is near the screen.

    Browsers keep only about 16 WebGL contexts per page (Safari fewer) and silently drop the
    oldest, which leaves scattergl plots blank until they are redrawn. Plotting on demand and
    purging far-away plots keeps the number of live contexts small.
    """
    data = fig.to_json().replace("</", "<\\/")
    return f"<div class='plot' style='height:{height}px'></div><script type='application/json'>{data}</script>"


def panel_toggles_html() -> str:
    boxes = "".join(f"<label><input type='checkbox' data-panel-toggle='{k}' checked> {html.escape(t)}</label>" for k, t, _ in PANELS)
    return f"<div class='filters panels'><span>diagrams</span>{boxes}</div>"


def filters_html(runs: list[dict]) -> str:
    def group(key: str, label: str, values: list[tuple[str, str]]) -> str:
        buttons = "".join(f"<button type='button' data-key='{key}' data-val='{v}'>{html.escape(t)}</button>" for v, t in values)
        return f"<div><span>{label}</span>{buttons}</div>"

    unknown = any(pack_size(r["info"]) == "unknown" for r in runs)
    note = " Runs with an unknown pack show only under “both”." if unknown else ""
    return (
        "<div class='filters'>"
        + group("drone", "drone", [("all", "both"), ("cf1", "cf1"), ("cf2", "cf2")])
        + group("pack", "battery pack", [("all", "both"), ("small", "small"), ("large", "large")])
        + f"<div><span id='nshown'></span><span>{note}</span></div></div>"
    )


def table_with_filters(runs: list[dict], rows: list[dict]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in COLS)
    num = {k for k, _ in COLS} - {"run"}
    body = "".join(
        f"<tr data-drone='{r['info']['drone']}' data-pack='{pack_size(r['info'])}'>"
        + "".join(f"<td{' class=num' if k in num else ''}>{row.get(k, '')}</td>" for k, _ in COLS)
        + "</tr>"
        for r, row in zip(runs, rows)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(DEFAULT_RUNS), help="folder with the sys-id runs")
    parser.add_argument("--share", help="also write a self-contained page to this path (plotly from cdn.plot.ly)")
    parser.add_argument("--skip", action="append", default=[], metavar="TEXT[=REASON]",
                        help="leave out runs whose folder name contains TEXT; REASON is shown on the page")
    args = parser.parse_args()
    skip = dict(k.split("=", 1) if "=" in k else (k, "") for k in args.skip)
    all_paths = find_runs(Path(args.folder).resolve())
    paths = [p for p in all_paths if not any(k in p.name for k in skip)]
    left_out = []
    for p in all_paths:
        k = next((k for k in skip if k in p.name), None)
        if k is not None:
            info = describe(load_run(p))
            left_out.append(info["label"] + (f": {skip[k]}" if skip[k] else ""))
    runs = [r for r in (analyse(p) for p in paths) if r]
    runs.sort(key=lambda r: (r["info"]["drone"], r["info"]["pack"], r["run"].name))
    rows = [stats(r) for r in runs]
    doc = __doc__.split("\n\n", 2)[2]
    def section(r: dict) -> str:
        figs = fig_panels(r)
        panels = "".join(f"<div data-panel='{k}'><h3>{html.escape(t)}</h3>{lazy_div(figs[k], h)}</div>" for k, t, h in PANELS)
        windows = html.escape(json.dumps(maneuver_windows(r)), quote=True)
        return (f"<section data-drone='{r['info']['drone']}' data-pack='{pack_size(r['info'])}' data-maneuvers=\"{windows}\">"
                f"<h2>{html.escape(r['info']['label'])} · mass {1000 * r['mass']:.3f} g</h2>{panels}</section>")  # fmt: skip

    sections = "".join(section(r) for r in runs)
    skipped = f"<p>Left out: {html.escape('; '.join(left_out))}.</p>" if left_out else ""
    body = (
        f"<style>{FILTER_CSS}</style>"
        "<h1>Sys-id: setpoint, Mellinger output and motors after the cap</h1>"
        f"<pre style='white-space:pre-wrap'>{html.escape(doc)}</pre>"
        + skipped
        + filters_html(runs)
        + panel_toggles_html()
        + maneuver_select_html(runs)
        + table_with_filters(runs, rows)
        + sections
        + FILTER_JS
    )
    out = ROOT / "reports/analysis"
    out.mkdir(parents=True, exist_ok=True)
    fr.ensure_js(ROOT / "reports")
    path = out / "sysid_motors.html"
    path.write_text(fr.page("Sys-id motors", body, "../plotly.min.js"))
    print("wrote", path)
    if args.share:
        Path(args.share).write_text(fr.page("Sys-id motors", body, "https://cdn.plot.ly/plotly-3.0.1.min.js"))
        print("wrote", args.share)
    for row in rows:
        print({k: v for k, v in row.items()})


if __name__ == "__main__":
    main()
