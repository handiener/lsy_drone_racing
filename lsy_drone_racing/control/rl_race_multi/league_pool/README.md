# Frozen opponent league pool

The active pool now contains **12 residual-A-finetuned MLPs**, **9 residual-A-finetuned
Solo LSTMs**, and **4 slow PID reference followers**. The full neural selection,
evaluation reports and SHA-256 checksums are in [selection.json](selection.json).
MLP profiles are 6 conservative / 3 default / 3 aggressive. LSTM profiles are
5 conservative / 2 default / 2 aggressive (nearest integer split to 50/25/25).
The three zero-completion `bb0hobql_s2` finetunes are excluded. The old pool was
copied to `outputs/league_pool_legacy_20261210/` before replacing active weights.

The local starting policy is `outputs/finetuned_starting/checkpoints/race_final.pkl`,
a byte-identical copy of `foz8qdfb_s1_A_ramp20_s22_default`. It has 99.67% mixed
completion / 16.71 s and 99.58% residual-only completion / 16.86 s in the existing
3072-episode evaluations. Starting provenance is saved next to it. Its copy in
the curated pool is deduplicated against the initial frozen Solo entry, leaving
exactly **21 neural + 4 analytic active fixed entries**, not two copies of that actor.

## Episode sampling with reference followers

`controller_opponent_fraction=0.25` reserves **25% of episode starts** for the four
PID variants, uniform within that category. This share stays fixed when history
snapshots appear. The other **75%** uses the existing neural selection:

* Before history exists: all of that 75% goes to the frozen neural pool.
* With history: `fixed_opponent_fraction=0.25` splits the neural mass into 18.75%
  overall fixed neural and 56.25% overall history, with the old chronological
  `rank**sampling_exponent` weighting inside history.

An opponent and its controller state remain fixed until that world resets.
Controller cursor, last-leg index and limited integral occupy that opponent's own
carry and reset with it. Neural inference contracts and per-actor action mappings
are unchanged. Old manifests without controllers preserve their previous sampling.

## Slow reference controllers

The four tracked `weights/pd/*.pd.json` specifications combine two references
(collision-aware polyline / checked Hermite smoothing) and two requested cursor
speeds (0.55 / 0.8 m/s). Their actual speed is lower: a distance-gated cursor slows
at turns and whenever tracking error grows. PID uses velocity damping, a bounded
integral, bounded acceleration and the original attitude/thrust control channel.
It runs once per 50 Hz control step and uses the same Crazyflow/residual physics
as its opponent. It does not teleport or bypass collision/termination rules.

`pd_reference.py` plans 23 directed gate legs on this stack's own track with
inflated collision geometry and obstacle clearance. Gate approach/exit segments
force correct direction; corners may be smoothed only after a clearance check.
These are new slow guides, not the old minimum-time dynamic asset. No code or
assets are imported from another worktree. Actual sampled gate positions/orientations
adapt the reference endpoints. This is not a guarantee under arbitrary randomization
or collisions caused by another drone; use physical rollout diagnostics.

These are deliberately very slow opponents. A full-course diagnostic uses an extended
deadline; normal Multi training retains its 25 s deadline. Their purpose during
training is overtaking/avoidance exposure, not strong race-time competition.
Validation reports live in `outputs/pd_validation/`: 64/64 extended-deadline
full-course flights finished without detected contact (32 original plant + 32
residual A), plus 32 normal 25 s flights at gain endpoints 0.9/1.1 with no contact.
The latter all advanced at least one gate; they are not full-course completions.
Full courses took approximately 154–219 s. These tests use one active follower,
not a racing learner, so they do not establish collision-free competitive interaction. Final evaluation reports also
separate `*_vs_controllers` and `*_vs_neural_fixed` metrics so easy slow-opponent wins
are visible instead of hidden in the combined score. Fixed-pool evaluation is uniform
per opponent, rather than sampled with the training 25/75 category weights.

Neural `.pkl`/sidecar files and `outputs/finetuned_starting/` retain the project's
existing Git-ignore policy; synchronize these artifacts to each training machine.
The selection manifest and PID JSON specifications are tracked.

## Other supported frozen opponents

Drop trusted local opponents into the matching category under `weights/`, or set
`--league_weights=OTHER_FOLDER`. All `*.pkl` files are scanned recursively, once
when a fresh Multi stage starts. Existing files directly under `weights/` also work.
No import/conversion command, training job or sim-to-real wrapper is needed.

* **Recurrent v3 checkpoints:** copy `race_final.pkl`, `multi_final.pkl`, etc. under unique
  names. One file contains the architecture, normalizer and action mapping. LSTM widths and
  MLP head sizes may differ from the learner. Solo checkpoints receive zero opponent features;
  Multi checkpoints receive the other drone's features.
* **Existing `rl_race` MLP weights:** copy a pickle and its original stage config as a
  same-stem pair, e.g. `H1.pkl` + `H1.json`. Rename the original `race_config.json` (or
  `anneal_config.json` for those weights) to `H1.json`; do not construct new metadata by hand.
  The old pickle has no architecture/action metadata. Each MLP uses its original 49 ego
  features, normalizer and physical action limits, including differing tilt limits.

The learner remains an LSTM. MLP weights are frozen opponents, not learner resume weights.
Supported external MLPs use the existing two-gate/four-obstacle 49D layout, tanh-normal actor,
and 50 Hz attitude commands. Incompatible metadata fails before rollout.

Weight files in `weights/` are ignored by Git. Each training run saves self-contained copies in
`RUN/league/fixed/`, folding MLP sidecar metadata into the copy, and records the pool in
`RUN/league/manifest.json`. Resume and evaluation use that recorded pool; later folder changes
do not silently alter it. Passing an explicit folder alongside a manifest extends the pool.

Without analytic controllers, `fixed_opponent_fraction=0.25` reserves 25% of episodes for the fixed
set (uniform among the original solo and manual opponents), and 75% for historical Multi
snapshots (`rank**sampling_exponent`). Before history exists all episodes use the fixed set.
Manual files never get replaced. `league_capacity` includes the original solo, manual files
and history slots; leave room for history. Episode opponents change only on world reset.
With no manual files, the original `solo_opponent_fraction` sampling is preserved.

Pool inference is part of training's wrapper. This folder contains no simulator calibration
or sim-to-real adaptation code. Different inference architectures add compilation and memory
cost; an empty directory preserves the original single-architecture path.

## Files and inference

```text
league_pool/
  __init__.py  # Model contracts, LSTM inference and dispatch
  brax_mlp.py  # Brax 49D MLP loading, inference and simulator controller
  weights/
    mlp/       # Brax MLP .pkl + same-stem .json in this directory
    lstm/
      solo/    # LSTM stage=pretrain or race; .pkl is self-contained
      multi/   # LSTM stage=multi; .pkl is self-contained
```

These directories organize models for people. Model kind, architecture and solo/Multi
behavior are still read from metadata; moving a file does not rewrite its stage.
Sampling shares apply to individual models, not categories: splitting directories
does not give a category an extra share. Keep each legacy MLP's JSON next to its pickle.

`../league.py` manages sampling and snapshots; the environment wrapper calls the
adapters here. Production code never imports the old `control/rl_race` package.
The MLP path matches its unclipped normalization and tanh-normal action mapping.
The LSTM path shares this project's network implementation, without copying a
second architecture. Model structure, weights, normalizer and physical action
limits stay attached to each opponent. File names do not select architecture.

A Multi-trained LSTM receives the learner's relative position, relative velocity,
progress difference and presence from the opponent's own frame. A solo LSTM gets
eight zeros. MLPs consume their original 49 ego features. Supported policies
control one drone with four actions; a central policy jointly emitting both drones'
actions needs another adapter. LSTM memory is stored at the largest pool width,
sliced to the selected network and zero-padded afterwards. It resets when that
drone finishes/crashes or the world resets, including on opponent changes.

Sampling shares refer to **episode starts**, not simulator timesteps. Fixed
opponents are uniform within their reserved share. History has chronological
weights `k**sampling_exponent`, oldest `k=1`. An already active world retains its
opponent when a new snapshot arrives. Different episode lengths can therefore
produce different proportions when counting individual timesteps.

## Run a pooled MLP in the official simulator

Use the same `.pkl` and metadata as training; no export/conversion command is
required. In a **copy** of the desired official TOML, select this file for either
controller entry (and keep a second entry for the other drone):

```toml
[[controller]]
file = "rl_race_multi/league_pool/brax_mlp.py"
weights = "/absolute/path/to/league_pool/weights/mlp/H1.pkl"
```

The same entry with `[controller]` works for single-drone simulation. Absolute
weight paths are easiest; relative paths resolve against this pool directory.
A run's self-contained `RUN/league/fixed/*.pkl` copies also work without sidecars.
The controller has independent state per rank and holds each trained 50 Hz action
for two calls when the official runner schedules that drone at 100 Hz.

```bash
pixi run -e gpu python scripts/multi_sim.py \
  --config=/tmp/pool_race.toml --n_runs=1 --render=False
```

Existing recurrent export/controller commands remain available for LSTM models.
This change does not modify official TOMLs, rewards or race termination rules.

Future distilled opponents can be added through a format-specific adapter with
an explicit observation/action/clock/memory contract. Online MPPI execution,
PyTorch checkpoint loading and distillation training are not implemented here.
