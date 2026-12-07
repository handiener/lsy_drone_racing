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

A one-layer LSTM (default hidden size 64) outputs body-frame linear acceleration (3)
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
sampled up to 10 cm / 8 cm. Evaluation restores official geometry. There is no additional
height-based cutoff in this wrapper. The underlying course environment still performs
its standard contact and safety checks.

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

Fitting differentiates multi-step state error through the same original Crazyflow plus
correction used at inference. The default 100-step TBPTT blocks carry LSTM and motor/
controller states chronologically and detach gradients between blocks. Ten-step prediction
windows re-anchor observed kinematics while retaining latent motor/controller state.
Each discontinuous recovery resets memory and has 200 ms of context warm-up. Inference
carries memory for the entire uninterrupted episode, with no reset every 100 steps.
Normalization uses training flights only; validation selects weights and test stays held out.
No standard-deviation head, GP, collision model, or residual sampling is included.

## Commands and weights

Run this from the repository root to inspect prepared data; it does not train:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper.train inspect
```

Only an explicit `fit` starts residual training. The following is a future command;
**it has not been run as part of this preparation**:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper.train fit \
  --device gpu --data single_residual_data \
  --output lsy_drone_racing/control/rl_race_multi/env_wrapper/sim_to_real_wrapper/weights/residual.npz
```

There are currently **no trained weights**. `weights/STATUS` records that state. Enabling
`residual` requires a valid trained `.npz`; missing/untrained weights raise an error.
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
