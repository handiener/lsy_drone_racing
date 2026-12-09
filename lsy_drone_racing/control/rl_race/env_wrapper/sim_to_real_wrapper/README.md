# CF2 recurrent residual wrapper

The active backend is `residual_v1`: original Crazyflow `cf21B_500` first-principles
attitude dynamics plus a deterministic LSTM mean correction. Physics runs at 500 Hz;
commands and the recurrent model update at 50 Hz. Both policy stacks contain independent,
identical implementations of the checkpoint/model/physics/data/training interfaces.

## Model and simulator contract

The 20 inputs are body velocity (3), body angular velocity (3), body-to-world rotation
matrix (9), requested roll/pitch/yaw/collective command (4), and height (1). Commands use
**absolute roll, pitch and yaw angles in radians, plus total thrust in newtons**.
The historical collector field `yaw_rate_deg_s` is misleading: the recorded firmware
uses `flightmode.stabModeYaw=1`, and the third Crazyflow attitude command is yaw angle.
There are no gate identities, gate coordinates, lap phase or horizontal position inputs.

An LSTM (default hidden size 64, one layer; configurable with `--hidden-size` and
`--num-layers`, including two stacked layers) outputs body-frame linear acceleration (3)
and angular acceleration (3). These become a temporary world-frame wrench immediately
around upstream integration. No original controller, motor model or integration stage is
replaced. The wrench is removed after each substep, so it cannot accumulate. Zero residual
and zero IO delay reproduce the original dynamics. Output limits are 50 m/s² and
1500 rad/s² by default; they are configurable guards, not identified uncertainty.

The residual backend disables the course TOML mass/inertia randomizations and injected
action/dynamics disturbances, keeping its fitted nominal plant consistent with fitting.
Track and initial-position/attitude sampling remain. The speculative battery, thrust,
COM, inertia, torque-noise and wake terms are archived rather than composed with the
new residual. Optional multi-drone downwash is off by default. A single-drone residual
cannot identify interactions with a second drone.

## Selected model A and episode setup

Both independent stacks now ship a local copy of selected model **A** at
`weights/residual.npz`: run `evg0kgo8_h256_l2_grow1to25_lr1e4`, best epoch 96,
256 hidden units, two LSTM layers. Other sweep candidates are left in the sweep
outputs. See [weights/README.md](weights/README.md) for the checksum and provenance.

At each environment/drone reset, recurrent memory and the control-step counter reset.
During the first **20 control steps (0.4 s at 50 Hz)**, the LSTM updates its memory
normally and the applied residual ramps in linearly: **0.05, 0.10, ..., 0.95, 1.00**.
The first control step is index 0 and uses 0.05; the twentieth uses 1.0, and later
steps remain at 1.0. The ramp multiplies the bounded, episode-gain-scaled correction
(after output clipping), so even a saturated NN output starts gently. This lets
causal context build without a hard zero-to-full switch. Commands execute normally;
this is not an input delay. Each reset restarts that episode's ramp independently.

Each drone samples one scalar gain from **Uniform(0.9, 1.1)** on reset and holds it for
the entire episode. That same scalar multiplies all six residual components before
output clipping. It never rescales the control command. The existing independent
**20% nominal episodes** still apply zero correction throughout. Memory continues to
update throughout the ramp and in nominal episodes; a partial reset leaves other episodes'
memory, counters and gains unchanged.

Residual-mode ground starts use XY offsets uniformly sampled from **[-0.13, 0.13] m**
around the configured start. For the current Solo and Multi start `(0.5, -1.0)`, this
covers the same full square: **x=[0.37, 0.63], y=[-1.13, -0.87] m**. The square covers
both drones' possible start positions; Solo does not impose Multi's pair-separation
conditioning. Existing height/attitude sampling is preserved. This wrapper override
also applies to the nominal episodes within residual training. Raw `none` training,
legacy profiles and the source TOMLs keep their original sampling.

The CLI settings in both stacks are:

| Setting | Default |
| --- | ---: |
| `--sim_to_real_warmup_steps` (linear ramp length) | `20` |
| `--sim_to_real_gain_min` | `0.9` |
| `--sim_to_real_gain_max` | `1.1` |
| `--sim_to_real_start_xy_half_width_m` | `0.13` |

For fixed-mean diagnostics, set `--sim_to_real_warmup_steps=0` (full correction
from the first control step) and both gain bounds to `1.0`.
Set the start half-width to `None` to use the TOML's original sampling.
These are PPO/runtime settings; they do not change residual fitting targets or the
training dataset. Command/observation delay defaults remain zero.

Finetuning continues directly from the selected raw policy on the current **23-pass**
course (last gate `-2`) with the existing policy-std reset. No intervening nominal/raw
course-adaptation training stage is introduced. Existing three-profile sequencing
and budgets are retained; all profiles use A and the above episode setup by default.

## Batched inference and PPO cost

NPZ is only the on-disk checkpoint format. A vectorized wrapper loads its local file
once at construction; parameters and normalization become JAX arrays captured by the
compiled simulator. The environment batch shares these parameters. Every drone keeps
its own hidden/cell state, shaped `[world, drone, layer, hidden]`; resetting one world
does not change another world's history. PPO optimizes its policy/value parameters,
not these fixed plant weights. There is no per-step file access or Python loop over
environments, and no PyTorch/ONNX inference bridge.

A scalar JAX conditional runs the batched feature/LSTM calculation only on 50 Hz
control ticks. The other nine 500 Hz physics substeps reuse the six correction values;
world-frame wrench conversion/application still runs each physics substep. Sharing
weights saves model duplication and allows batched matrix products, but computation
still grows with the number of drones and model size. Larger/two-layer models can
materially reduce PPO throughput. Actual slowdown requires a warmed-up simulator/PPO
benchmark on the intended GPU and environment count; it has not been measured here.

## IO and geometry

Residual fitting uses the recorded host command timeline directly: the base simulator
receives each command at its recorded host send time, with **no imposed post-send delay**.
The residual models the effective host-command-to-state response, including downstream
communication/firmware effects that are not separately measured. A recorded new command
need not have affected the simultaneously observed state yet; its history is retained.
Host inference timing differs by flight/policy and remains in the recorded timeline.

The runtime command queue defaults to 0 ms unless explicitly configured. Residual
checkpoint metadata never enables a delay. The prepared dataset stores 0 ms. The previous guessed extra
2 ms and the derived 4 ms total-delay recommendation were removed. The 2 ms **physics
integration step** remains; it is numerical discretization, not an added transport delay.
Optional explicit queue settings support 0–26 ms for later IO experiments. Introducing
an extra command delay changes the fitted convention and requires validation/refitting
to avoid counting the same response lag twice. Policy observation/inference modeling
can be considered separately later; it is not optimized by residual fitting.

Pose age, rate age and rate filtering are optional observation-channel settings for
later explicit experiments. Their current defaults are all zero. They are never enabled
from a residual checkpoint or dataset diagnostic. The offline 12 ms relative rate delay /
75 ms filter comparison is retained as a diagnostic only, and does not participate in
residual fitting or automatically alter PPO observations. It compares two measured
channels, not noise-free physical truth. Absolute pose latency remains unidentified.

Training retains gate inward shrink of 1.5 cm and episode-fixed XY boundary margins
sampled up to 10 cm / 8 cm. Evaluation restores official geometry. The residual PPO
profile additionally enforces the flight limits described below. The underlying course
environment still performs its standard contact and boundary checks.

## PPO flight limits, mixture and motor effort

These rules apply only when the active preset is `residual`, including episodes
sampled with zero residual. They do not alter residual-model fitting, its dataset,
the NPZ format, or the original Crazyflow integration/controller functions.

| PPO setting | Default | Meaning |
| --- | ---: | --- |
| `sim_to_real_min_height_m` | 0.10 | Fail below this actual world-frame Z after takeoff. |
| `sim_to_real_takeoff_grace_s` | 1.0 | Ground starts have at most this long to reach the height threshold. Airborne starts are armed immediately; once armed, the exemption never returns. |
| `sim_to_real_max_tilt_deg` | 80 | Fail when the actual body vertical axis tilts farther from world vertical. Combined roll/pitch is checked; yaw is unrestricted. |
| `sim_to_real_motor_free_fraction` | 0.80 | Each motor request is unpenalized up to this fraction of the configured maximum RPM. |
| `sim_to_real_motor_penalty` | 0.05 | Weight of the normalized, squared motor-request excess. This is an initial tunable value, not an identified physical constant. |

Height/tilt are checked before and after each 2 ms integration substep. Excursions
are latched until the episode resets, so recovery before the 20 ms policy tick does
not erase the failure. Such a failure takes precedence over a simultaneous final-gate
crossing and receives the ordinary crash penalty. Actual pose and motor requests are
never clipped by these rules. Desired-attitude action scaling still comes from the
source policy; it is not changed to match the actual-tilt threshold.

The default nominal probability is **0.20**, held fixed for the episode. The final
nominal probability defaults to the same value, and finetuning no longer defaults
to annealing this fraction away. Explicit zero remains supported. `none` and archived
legacy presets retain their previous zero nominal default. In a two-drone world each
drone samples independently, then keeps its selected plant until the world resets.
Nominal selection disables the residual wrench only, not these flight/reward rules.

Motor cost reads `sim_data.controls.rotor_vel`, the four nonnegative RPM requests
**after the original motor allocation/limits**, not the lagged actual
`sim_data.states.rotor_vel`. Direction is already accounted for by the motor model.
For each physical substep and motor, define
`e = max(0, (rpm / rpm_max - free_fraction) / (1 - free_fraction))`.
The PPO reward term is `-motor_penalty * mean(e**2)`, averaged over all four motors
and the ten 2 ms substeps. A single saturated motor cannot hide behind three low
requests. With all motors at maximum throughout the control step, the default cost
is -0.05; with requests at/below 80%, it is zero. No gravity subtraction or additional
acceleration reward is involved. Residual force/torque still acts normally.

The existing angular-rate term remains `-ang_vel * norm(body_omega)`; its usual
coefficient is 0.005. Motor effort does not replace that term. Ordinary gate, finish,
time, crash and optional lap-bonus rewards remain. The component `r_motor_speed` and
height/tilt/takeoff failure counters are logged separately. `motor_peak_fraction_sum`
is the sum of per-control-step peak request fractions; divide by episode length for
the episode's mean of those peaks.

Evaluation restores official gate/XY geometry but retains these rules for residual
profiles. Selecting `none` bypasses the wrapper entirely. For a nominal-physics
comparison that keeps the same rules, use a residual profile with nominal probability
1 and final nominal probability 1. Configurations record all these values explicitly;
copying a residual NPZ between independent stacks does not copy PPO settings.

Single `train` and `finetune_sim_to_real` expose every setting in the table as a CLI
flag with the same name. The existing mixture flags are
`--sim_to_real_nominal_prob=0.2 --sim_to_real_nominal_final_prob=0.2`; use
`--sim_to_real_nominal_decay_fraction=0` for an explicitly fixed mixture.
`--race_ang_vel` adjusts the angular-rate coefficient; finetuning otherwise inherits
that coefficient from the source policy.

For example, after selecting a trained residual checkpoint, finetune using a source
run that contains its trusted PPO checkpoint (this command has not been launched):

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.finetune_sim_to_real \
  --source=/path/to/source_run \
  --sim_to_real_weights_path=/path/to/local/residual.npz \
  --sim_to_real_max_tilt_deg=80 \
  --sim_to_real_motor_free_fraction=0.80 \
  --sim_to_real_motor_penalty=0.05
```

## Sequential PPO finetune profiles

The finetune entrypoint now defaults to three **independent** PPO continuations,
run sequentially in this order. The middle recipe is named `default`.

| Profile / folder suffix | Actual tilt failure threshold | Motor free fraction | Motor weight | Time cost |
| --- | ---: | ---: | ---: | --- |
| `aggressive` | 90 degrees | 0.80 (inactive cost) | 0 | Source time cost |
| `default` | 80 degrees | 0.80 | 0.05 | Half the source time cost |
| `conservative` | 70 degrees | 0.80 | 0.10 | 0 |

For the common source time cost 0.05, these are 0.05 / 0.025 / 0. A source with
0.025 instead gives 0.025 / 0.0125 / 0. The comparison always uses the same original
source value; the second run is not initialized from the first or halved twice.
Source discount factor, GAE, angular-rate coefficient, network, action mapping,
normalization, seed and per-run budget are otherwise retained across the variants.
The 10 cm floor, finite takeoff grace, fixed 20% nominal mixture and existing gate/XY
margins remain common unless explicitly changed using their existing flags.

The initial source PPO checkpoint, residual NPZ and selected current track TOML(s)
are copied once, with SHA-256 hashes, into the new group folder before any variant starts. Every variant reads
these same snapshots even if the original files subsequently change. The two policy
stacks each contain their own local orchestration implementation. A residual model
is not trained by this command.

The group also contains `track_config.toml` (from `config/level2.toml` by default).
These use the current 23-pass course, ending at `-2`, even when the source policy
was trained on an older course. Old source snapshots are preserved for provenance.

Each variant gets the **full** requested PPO budget: three variants take three times
one variant's requested transitions. Optimizers and recurrent episode state restart
independently, and compilation caches are released between variants. Child checkpoints,
evaluations and exported actors stay inside their own suffixed folder. For example:

```text
outputs/sim_to_real_finetune/cf2_profiles_s22/
  profiles.json
  source_checkpoint.pkl
  residual_snapshot.npz
  cf2_profiles_s22_aggressive/
  cf2_profiles_s22_default/
  cf2_profiles_s22_conservative/
```

`profiles.json` stores the complete plan, track gate orders, frozen-input hashes and each child's job
status. A failed/interrupted child stops the sequence and records the error; completed
children are retained. Existing group directories are never overwritten: choose a new
`run_name` for another attempt. Job completion does not imply flight success.

The base motor-weight flag applies to `default`; `conservative` doubles that value
and starts penalizing at 80% RPM. `aggressive` always disables motor cost. The base
actual-tilt flag customizes the middle recipe; the outer recipes keep 90/70 degrees.
These are PPO finetune recipes; low-level raw-policy training and residual fitting
keep their existing entrypoints.

From the repository root, launch the default three-run comparison:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.finetune_sim_to_real \
  --source=/path/to/source_run \
  --sim_to_real_weights_path=/path/to/local/residual.npz \
  --run_name=cf2_profiles_s22
```

Use `--profiles=default` to run only the new default, or another profile name/a
comma-separated subset. Add `--dry_run=True` to print the complete plan without
creating folders or starting training. `--output_root=/path/to/results` changes the
parent of the group folder. `--steps` is the transition budget **per variant**.

## Data and recurrent fitting

`single_residual_data/`, next to `runs/`, contains reviewed CF2 sequences, provenance and
flight-disjoint train/validation/test splits. Contact is inferred from combined IMU and
Vicon evidence, then masked locally. Clean recovery after a bounce is a new sequence;
all segments of the same original flight stay in the same split. Low passes are retained.
Documented manual interval decisions handle sustained post-crash support/tumbling.

Vicon position/orientation and aligned gyro are smoothed within each segment, with guards
preventing impact samples from entering the smoother. Vicon derivatives provide velocity;
acceleration derivatives are auxiliary diagnostics, not noisy supervised residual labels.
Recorded command sends are held over 2 ms physics substeps directly from host send times.
No guessed radio/firmware execution delay is added.
Host `transition.next_obs` is not used as a 20 ms target: it was sampled almost immediately
after the send. Targets come from successive time-aligned observations instead.

Fitting differentiates state prediction error through the same original Crazyflow plus
six-dimensional acceleration correction used at inference. Acceleration outputs are not
compared directly to a 13-dimensional state difference. Physical state errors remain the
supervised objective; no new residual labels or command schedules are added to the dataset.

### Measured history and forecast windows

There are two independent recurrent streams during fitting:

1. A causal **context stream** reads every measured state and recorded command in order.
   Its LSTM memory always represents measured history. Motor/controller latent states are
   carried through the recorded commands, with measured kinematics supplied each step.
2. A **forecast branch** starts by copying the context's memory and physical/controller
   state, then predicts continuously for the configured number of steps. Its predictions
   never overwrite the context stream. The next branch copies a fresh, consistent context.

This replaces the former operation that corrected kinematics every ten steps while keeping
memory derived from the previous prediction. Each independent recovery segment still resets
both streams, followed by its saved warm-up mask. Padding freezes both streams per world.

The default horizon is **one step (20 ms)**: all recurrent inputs are measured states.
The 100-step / 2-second TBPTT gradient blocks do not reset either stream or shorten the
available forward memory; gradients are detached between optimizer blocks. A forecast may
cross a TBPTT boundary, but a full horizon within one block gives its full trajectory gradient.
Inference uses one recurrent stream and never receives periodic measurement corrections.

### Configurable horizon curriculum

| Option | Meaning |
| --- | --- |
| `--horizon-schedule fixed` | Use `--rollout-steps` for every epoch; default is 1. |
| `--horizon-schedule grow` | Increase from `--min-rollout-steps` to `--rollout-steps`. |
| `--horizon-schedule shrink` | Reverse that curriculum, from the maximum to the minimum. |
| `--curriculum-start 0.2 --curriculum-end 0.8` | Hold the initial horizon for the first 20%, interpolate over the middle 60%, hold the final horizon for the last 20%. |

Interpolation is logarithmic between the endpoints and rounded to whole 50 Hz steps.
The horizon changes only between epochs. For example, `grow` with minimum 1 and maximum
25 moves from one-step fitting toward 0.5-second forecasts. No real/predicted state mixing
or forced truth correction occurs *inside* a forecast. These are configurable training
functions, not a launched experiment or a guarantee that a larger horizon is better.

### Validation and evaluation

Every epoch uses the same fixed validation horizons, by default `1,10,50` (20 ms, 0.2 s,
1 s), independently of the training curriculum. Best weights use the 50-step validation
prediction loss, averaged equally over original flights. All recovery segments of a flight
are combined before that averaging. `--selection-horizon` must belong to
`--validation-horizons`. Training loss includes the residual penalty; validation prediction
scores exclude it. Reports include sample-weighted and flight-weighted results and per-flight
position/velocity/angular-velocity/orientation RMSEs in physical units. Long recordings
therefore cannot silently dominate the model-selection score.

The explicit `evaluate` command also supports horizon `0`: one uninterrupted forecast
from the segment start, with no later truth corrections. For example, *after training*,
`evaluate --weights PATH --horizons 1,10,50,100,0` compares local and long predictions.
`evaluate --baseline` uses zero residual without fitting weights. Evaluation defaults to
validation; the held-out test split is used only when explicitly selected with `--split test`.
The fitting loop never reads the test split.

Train-only normalization, flight-disjoint splits, zero added command delay and identical
single/multi checkpoint conventions are unchanged. No standard-deviation head or GP is used.

### Single-residual sweep

This wrapper's `sweep.py` entrypoint uses `../../sweeps/residual_model.yaml`, which
enumerates exactly ten configurations. It trains only
the plant residual. Single and multi accept the same one-layer or stacked-LSTM NPZ;
multi has no residual sweep entrypoint. This implementation has not started any trials.

| Recipe | Hidden size | Layers | Training forecast horizon | Learning rate |
| --- | ---: | ---: | --- | ---: |
| `h64_l1_step1` | 64 | 1 | Fixed 1 | 0.0003 |
| `h128_l1_step1` | 128 | 1 | Fixed 1 | 0.0003 |
| `h256_l1_step1` | 256 | 1 | Fixed 1 | 0.0003 |
| `h128_l2_step1` | 128 | 2 | Fixed 1 | 0.0003 |
| `h256_l2_step1_lr1e4` | 256 | 2 | Fixed 1 | 0.0001 |
| `h128_l1_grow1to10` | 128 | 1 | Grow 1 → 10 | 0.0003 |
| `h128_l2_grow1to10` | 128 | 2 | Grow 1 → 10 | 0.0003 |
| `h256_l2_grow1to25_lr1e4` | 256 | 2 | Grow 1 → 25 | 0.0001 |
| `h128_l2_step10` | 128 | 2 | Fixed 10 | 0.0003 |
| `h128_l2_shrink10to1` | 128 | 2 | Shrink 10 → 1 | 0.0003 |

One step is 20 ms. The changing quantity is the **forecast window**, not the available
measured history or a forced LSTM reset. Grow/shrink schedules hold their first value for
20 epochs, interpolate logarithmically over the middle 60%, then hold the final value.
All recipes use 100 epochs, seed 22, four complete segments per batch, 100-step gradient
blocks, residual penalty 0.0001, and the same reviewed flight-disjoint split. The largest
two-layer models use a smaller learning rate. This is an initial capacity/curriculum
comparison with one seed, not a full factorial search or a repeated-seed result.

Every epoch logs train loss, current training horizon, and fixed 1/10/50-step validation
prediction errors and physical RMSEs. `validation/best_score` is the minimum 50-step
flight-weighted validation prediction loss so far; it ranks trials and selects each NPZ.
The held-out test split is not used to select hyperparameters or weights.

From the repository root, create the sweep **once**:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.sweep \
  --machine 9-2-3 \
  --create lsy_drone_racing/control/rl_race/sweeps/residual_model.yaml
```

Creation prints `ENTITY/PROJECT/SWEEP_ID` and does not start training. Then start an agent
on each available machine with the **same** sweep ID and its own machine number:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.sweep \
  --machine 9-2-3 --sweep ENTITY/PROJECT/SWEEP_ID
```

For another machine, replace `9-2-3`, for example with `9-1-2`. W&B assigns the ten recipes
across the agents; do not create a new sweep for every machine. The existing
`rl_race/sweeps/wandb-<machine>/` directories are reused. Optional `--count 2` limits this
agent to two trials; `--hours 12` interrupts it after twelve hours. `--dry-run` prints the
launcher command without creating a cloud sweep, starting an agent or training.

Trial outputs live entirely under the Git-ignored directory:

```text
rl_race/env_wrapper/sim_to_real_wrapper/outputs/
  sweeps/<sweep-id>/runs/<run-id>_<recipe>/
    residual.npz               # Best validation checkpoint, not the last epoch
    residual.config.json
    residual.training.json
    trial_manifest.json
```

The YAML, model/training code and prepared dataset remain tracked. The best NPZ is also
uploaded as a W&B model artifact by default. Failed fits are marked failed, not complete.
After selecting a trial, copy **that same** `residual.npz` to the desired single and multi
`sim_to_real_wrapper/weights/` directories. Each stack loads its own copy using its local
implementation; neither imports code or weights from the other. There are no shared paths,
symlinks or automatic synchronization. Normalization and layer configuration travel in the
NPZ; no separately copied configuration or conversion is required. Existing v1 one-layer
checkpoints remain loadable; newly saved checkpoints use schema v2.

### Relation to the papers

[Beintema et al., L4DC 2021](https://proceedings.mlr.press/v144/beintema21a.html) use a
history encoder to initialize short simulation sections and optimize multi-step prediction
error. Our causal measured-history LSTM supplies context instead of adding their separate
feed-forward encoder. The growing/shrinking horizon is an experimental curriculum option,
not a claim to reproduce that paper's exact procedure. It is related in motivation to
[scheduled sampling](https://arxiv.org/abs/1506.03099), but it does not randomly replace
individual states with measurements inside a forecast. The classical progression from
one-step initialization to simulation-error refinement is also described in
[MathWorks' neural state-space training guide](https://www.mathworks.com/help/ident/ug/training-neural-state-space-models.html).

## Commands and weights

Run this from the repository root to inspect prepared data; it does not train:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.train inspect
```

Only an explicit `fit` starts residual training. The following is a future command;
**it has not been run as part of this preparation**:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.train fit \
  --device gpu --data single_residual_data \
  --output lsy_drone_racing/control/rl_race/env_wrapper/sim_to_real_wrapper/weights/residual.npz
```

Selected trained model **A** is installed in this module's `weights/residual.npz`.
`weights/STATUS` and [weights/README.md](weights/README.md) record its provenance.
Enabling `residual` requires a valid trained `.npz`; missing/untrained weights raise an error.
There is no silent fallback to randomly initialized or zero residual weights.
The NPZ includes parameters, normalization, model schema, command units, IO metadata and
fitting provenance. After fitting in single, copy that NPZ into the multi stack's
`sim_to_real_wrapper/weights/residual.npz`; no conversion or cross-stack import is needed.

Single PPO finetuning defaults to `--sim_to_real=residual`; multi training uses
`--multi_sim_to_real=residual`. Both accept `--sim_to_real_weights_path=/path/to/residual.npz`.
Raw single PPO training still defaults to `none`. Setting `none` selects ordinary course
simulation. No residual or PPO training was launched during this implementation.

## Historical replay

`../legacy/sim_to_real_wrapper_v7_legacy/` contains the exact previous active source from
`b5a7f249e71f48f1f465b8e4e9fb764772a9c3a3`; v4 is from
`31b8e8a99ab53c778540400dfbedc40d3ff3577b`. Both have file-hash manifests and unchanged
source/README files. Use `legacy_v4` / `legacy_v7` explicitly, or load a versioned historical
record with `SimToRealConfig.from_record`. Ambiguous unversioned `realistic_mix` records
require an explicit choice; v5/v6 require their own historical Git revision.
