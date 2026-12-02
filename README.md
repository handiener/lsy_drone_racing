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
