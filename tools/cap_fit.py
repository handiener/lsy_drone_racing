"""Fit the thrust cap of the sim model (tools/accel_compare.py) to every flight of a day.

Usage: pixi run capfit [2026-12-01]

Per run, up to 0.2 s before the largest impact (> 3 g): RMS of model minus accelerometer (both 100 ms
averages, airborne) for caps 0.56-0.80 N, the best-RMS cap, and the unbiased cap where the mean error
at full command crosses zero. Runs with less than 0.5 s at full command get no fit.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accel_compare as ac  # noqa: E402
from flightlog import ROOT, load_run  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("day", nargs="?", default="2026-12-01")
args = parser.parse_args()
CAPS = np.round(np.arange(0.56, 0.801, 0.01), 2)
r = pd.read_csv(ROOT / "runs.csv"); r = r[r.path.str.contains(args.day) & (r.outcome != "no_flight")]
rows = []
for _, row in r.iterrows():
    run = load_run(ROOT / row.path); s, o = run.steps, run.onboard
    if not len(s) or "acc.z" not in o: continue
    sig = ac.signals(run); t = sig["t_imu"]
    a = o.dropna(subset=["acc_norm_g"]); w = a[(a.t > sig["t_air"]) & (a.t <= s.t.iloc[-1] + 0.05)]
    t_end = float(w.t.iloc[w.acc_norm_g.to_numpy().argmax()]) - 0.2 if len(w) and w.acc_norm_g.max() > 3 else float(s.t.iloc[-1])
    z = np.interp(t, sig["t_cmd"], sig["z"]); imu = ac.box(sig["imu"], 10)
    ok = (z > 0.15) & (t >= sig["t_air"]) & (t <= t_end) & (np.abs(sig["imu"]) < 40)
    full = ok & (np.interp(t, sig["t_cmd"], sig["cmd"]) >= 0.78 / ac.M)
    if full.sum() < 50: 
        rows.append(dict(group=row.group, run=row.run_id[9:22], outcome=row.outcome, flight_s=ok.sum()/100, full_s=full.sum()/100)); continue
    # velocity term needs vel_*; model per cap
    rms, bias = [], []
    for cap in CAPS:
        m = ac.box(ac.model_acc(run, sig, cap), 10)
        rms.append(np.sqrt(np.mean((m[ok] - imu[ok])**2))); bias.append(np.mean(m[full] - imu[full]))
    rms, bias = np.array(rms), np.array(bias)
    cap0 = float(np.interp(0, bias, CAPS)) if bias[0] < 0 < bias[-1] else np.nan
    rows.append(dict(group=row.group, run=row.run_id[9:22], outcome=row.outcome, gates=row.gates_passed,
                     vbat=row.vbat_start_v, flight_s=ok.sum()/100, full_s=full.sum()/100,
                     cap_rms=CAPS[rms.argmin()], rms_best=rms.min(), rms_067=rms[CAPS == 0.67][0], rms_080=rms[-1],
                     cap_unbiased=cap0, achieved_full=imu[full].mean()))
d = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(d.round(3).to_string(index=False))
out = ROOT / "reports/analysis" / f"capfit_{args.day}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(out, index=False)
print("wrote", out)
f = d.dropna(subset=["cap_unbiased"])
print(f"\n{len(f)} runs with >=0.5 s at full command: unbiased cap median {f.cap_unbiased.median():.3f} N, IQR {f.cap_unbiased.quantile(.25):.3f}-{f.cap_unbiased.quantile(.75):.3f}, range {f.cap_unbiased.min():.3f}-{f.cap_unbiased.max():.3f}")
print(f"best-RMS cap median {f.cap_rms.median():.2f}; RMS at 0.67 median {f.rms_067.median():.2f} vs 0.80 {f.rms_080.median():.2f} m/s²")
print(f"corr(unbiased cap, vbat start) = {f[['cap_unbiased','vbat']].corr().iloc[0,1]:.2f}")
print(f.groupby("group").cap_unbiased.agg(["count", "median", "min", "max"]).round(3))
