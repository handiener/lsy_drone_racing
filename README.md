# Flight logs

This is a data-only branch of `lsy_drone_racing` (orphan, with no code history). It
collects every real-world deployment recording in one place. Code and experiments live on
the normal branches. Analysis scripts read the logs from a worktree of this branch.

## Setup

```bash
# from the lsy_drone_racing checkout
git fetch origin flight-logs
git worktree add ../lsy_flight_logs flight-logs
```

## Layout

```text
runs/<YYYY-MM-DD>/<run_id>/           ungrouped recordings, files unchanged
runs/<YYYY-MM-DD>/<group>/<run_id>/   recordings grouped by experiment, e.g. MLP_D2_iizjabi3_s1_real,
                                     fixed_gain, jump_test
  events.jsonl                host recording: mocap poses sent, observations, actions,
                              attitude commands (collective PWM), loop timing, e-stop
  metadata.json               resolved config, code commit, clock anchor
  summary.json                recorder integrity (complete != flight success)
  onboard.jsonl               firmware telemetry: IMU, motor PWMs, battery,
                              controller commands (from 24 Nov on)
labels.csv                    hand-written: policy, model, action thrust_max, notes
runs.csv                      generated index (do not edit): python tools/build_index.py
tools/build_index.py          builds runs.csv from the run folders and labels.csv
notes/                        lab-day notes
```

`runs.csv` columns: `outcome` is `finished`, `safety_bound`, `ctrl_c`, `no_flight`
or `terminated_other`. `vbat_*` come from the onboard log and need motors running.
`group` is the folder a run sits in (empty for ungrouped runs); `path` locates each run relative
to this worktree. `notes` falls back to the description given with `deploy.py --log "..."`.

Run folders are found by their `deploy_` prefix, at any depth under `runs/<date>/`. Keep that
prefix when renaming a folder. A suffix is fine: `labels.csv` rows still match by the time stamp,
so `deploy_20261201T103607.979340Z_success` keeps the label of `deploy_20261201T103607.979340Z`.

## Flight reports

`pixi.toml` here sets up a small environment (numpy, pandas, plotly) for the analysis tools:

```bash
pixi run serve                     # http://localhost:8000/, pages rebuild when you reload them
pixi run report                    # or: write all pages once -> reports/index.html
pixi run report runs/2026-12-01    # one day (or a group / a single run folder)
```

`serve` rebuilds a page when you request it and its inputs changed since it was written: the
run's files, new or removed run folders, `runs.csv` / `labels.csv`, or the code in `tools/`
(reloaded without a restart). After copying new runs, editing labels or changing the plots, a
browser reload is enough. Runs missing from `runs.csv`, or all runs when `labels.csv` is newer
than `runs.csv`, get their index row computed on the fly; `runs.csv` itself still needs
`pixi run index` before committing. `serve` listens on this machine only (`--host 0.0.0.0` to
share it on the network).

The pages are static HTML in `reports/` (git-ignored, regenerate at will): one page per day
with all flight paths per group colored by outcome, gates passed per run and the run table,
and one page per run with a 3D path, top and side views, and time series. In the 3D view a time
slider (or play) moves a drone model along the path: attitude, heading (body x) and the thrust
command (body z, length proportional to the command). A readout shows time, speed, height, gates passed, attitude and
thrust. The slider time is drawn as a violet line in the time series; clicking a time series moves
the slider there. The time series are
position, velocity, commanded vs. measured roll/pitch/yaw, yaw rate, collective thrust command
vs. motor PWMs, acceleration, battery and host loop timing, with gate passes marked.
`tools/flightlog.py` loads a run into pandas tables for your own analysis:

```python
from flightlog import load_run   # with tools/ on sys.path
run = load_run("runs/2026-12-01/fixed_gain/deploy_20261201T103607.979340Z_success")
run.steps, run.onboard, run.events, run.track
```

Onboard samples are mapped to the host clock with a linear clock model (offset and rate) fitted
through the fastest packets of every 2 s window (`flightlog.fit_clock`). The two clocks run about
0.8 ms per second apart (on 1 Dec; linear to 0.1 ms), which a single offset would leave in as up
to ±11 ms at the ends of a 40 s flight. Onboard and mocap attitude line up within a few ms.
`pixi run test` checks the clock fit on a synthetic drifting clock. `stabilizer.pitch` has the legacy
Crazyflie sign and is flipped (`stab_pitch_deg`). The firmware runs yaw in angle mode, so the
`yaw_rate_deg_s` of `attitude_command_sent` is an absolute yaw setpoint (`cmd_yaw_deg`). The
logged `action` is the controller's output (roll, pitch, yaw in rad, collective thrust in N),
not the normalized [-1, 1] policy output.

### Jump test acceleration analysis

`pixi run jump` writes `reports/analysis/jump_hop.html`: commanded thrust ÷ m vs. achieved
acceleration along body z (specific force, i.e. thrust plus drag over mass, from mocap and the
accelerometer) for one hop and for all 8 burns of the 1 Dec jump test overlaid, with the
simulated hop as its accelerometer would read it (drag included) and a per-hop table (hover gain,
burn level, change during the burn, climb speed, rise/fall times, battery).
`pixi run jump --share out.html` also writes a standalone page with the findings (Plotly from
cdn.plot.ly). The simulated hop is `analysis/jump_sim_step.json`, written by
`tools/sim_jump_step.py` with crazyflow's training dynamics (needs the `lsy_drone_racing`
environment, see the script's docstring).

### Sys-id motor commands

`pixi run sysid-motors` writes `reports/analysis/sysid_motors.html` for the sys-id flights of
3 Dec (`runs/2026-12-03/sys_id`, or pass another folder). Each run gets five panels on the host
clock:
- **Per motor:** the host thrust setpoint, the Mellinger output (`ctrlMel.cmd_thrust`), `motor.m1..m4`
  after the cap, and the largest motor request before the cap. That request is rebuilt from the
  firmware chain: legacy mixing, battery compensation with the firmware's voltage filter, and
  `powerDistributionCap`.
- **Summed over the motors:** in N, using the firmware's thrust curve.
- **Achieved collective thrust:** mass × specific force along body z, plus the drag the sim would
  apply at the mocap velocity along body z (0.0248 N per m/s). From the accelerometer (as logged
  and as a 100 ms centred mean) and from mocap (quadratic fit over ±100 ms, as in
  `accel_compare.py`). Mass: 44.185 g for large-pack runs (weighed with drone 2), the sim's 43.4 g
  otherwise. A dashed line shows what the training sim's rotor model (`accel_compare.rotor_thrust`)
  would deliver for the host's commands, capped at 0.8 N.
- **Mellinger torque terms.**
- **Battery:** raw and filtered voltage.

The page has toggles for the drone (cf1/cf2), the battery pack (small/large) and the panels. A
maneuver selector zooms every run to its own time window of one sys-id maneuver and fits the
y-axes to it. `--skip TEXT=REASON` leaves out runs whose folder name contains TEXT and names the
reason on the page. `--share out.html` also writes a standalone page (Plotly from cdn.plot.ly).
The plots are WebGL and created only near the screen, because browsers keep few WebGL contexts
per page. The published page:

```bash
pixi run sysid-motors --skip "sysid_3_=weak pack, battery collapsed" \
    --skip "sysid_1_=flew out of bounds" --share sysid_motors_share.html
```

## Recording names

`python scripts/deploy.py --config <file>.toml --log` records host events and onboard
telemetry to `runs/deploy_<UTC stamp>/`, e.g. `deploy_20261201T132920`. With a description,
`--log "new battery"` gives `deploy_20261201T132920_new-battery`. Runs before 2 Dec were
recorded with `--record --onboard_log` and have microseconds in the stamp
(`deploy_20261201T132920.751029Z`).

## Adding a lab day

1. Copy the new `runs/deploy_*` folders from the deployment PC to `runs/<date>/`.
   Group runs of one experiment in a subfolder, e.g. `runs/<date>/fixed_gain/deploy_*`.
   Use `git mv` for runs that are already committed.
2. Add one row per run to `labels.csv` (`policy`, `model`, `action_thrust_max`, `notes`).
   The controller, config and model folder of a run are in its `metadata.json`; the thrust
   cap of an RL model is `thrust_max` in the model's `config.json`.
3. Run `python tools/build_index.py`, then commit and push. It lists runs without a label
   and stops if a label names no existing run. `.gitignore` re-includes `runs/`, which
   checkouts often exclude locally; check that `git status` lists the new runs.

## Known issues in the data

- **24 Nov, new track:** the deploy toml had `pos_limit_high` x = 1.5 m while the split-S
  gates are at x = 2.0 m. Every run reaching the split-S ended at x ≈ 1.5 as
  `safety_bound`. This was the software limit, not a crash.
- **1 Dec:** `deploy_20261201T121147.859966Z` (attitude MPC, `level2_mpc.toml`) was copied
  inside the `MLP_D2_iizjabi3_s1_real` folder; it is now in `attitude_mpc/`. The fixed-gain
  runs `131440` and `131551` started on a low battery (3.79 V and 3.77 V).
- **17 Nov:** host recordings only (no onboard log). Gate-3 debugging; see
  `notes/2026-11-17_debug_real.md`. The analysis files referenced there are on
  `origin/debug_real` under `runs/deployment_analysis/`.
- Sources: runs were copied byte for byte from `origin/debug_real`,
  `origin/logging-no-simtoreal`, `origin/simtoreal-logging-26-11-24` and
  `origin/26-11-24_log-multi-course`.
