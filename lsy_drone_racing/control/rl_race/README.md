# Drone racing with Brax PPO and an aggressiveness knob

Four-action policy `[roll, pitch, yaw, thrust]`. Training runs **pretrain → race → optional anneal**.
Run all commands from the repository root.

Every episode samples an **aggressiveness knob** `a ∈ [0, 1]` (0 = most conservative,
1 = fastest). The policy and the critic observe it, and all behaviour costs move linearly
with it, so one policy covers the whole range and the knob is set at deployment:

| Knob (`a = 0 → a = 1`) | Default | Effect |
| --- | --- | --- |
| `--aggr_tilt_deg` | `(70, 90)` | Actual tilt beyond this is a crash (checked at 500 Hz, yaw free). |
| `--aggr_motor_penalty` | `(0.2, 0.0)` | Weight of the squared rotor-request excess above 80% RPM. Mainly sets the `a = 0` speed; 0.4 made `a = 0` too slow to finish in 25 s. |
| `--aggr_time_scale` | `(1.0, 1.0)` | Multiplies the stage's time penalty (`pretrain_time` / `race_time`). Constant by default: scaling it alone did not change behaviour, and 0 at `a = 0` made that level hover. |
| `--aggr_progress_speed` | `(3.0, 8.3)` | m/s; pretrain path progress faster than this earns nothing. a=1 is 1.25 × the dynamic reference's peak speed (6.63 m/s), so it never limits the fastest level. |
| `--aggr_endpoint_prob` | `2/3` | Share of episodes with `a` exactly 0 or 1 (half each); the rest is uniform. |
| `--aggr_eval_levels` | `(0, 0.5, 1)` | Fixed levels of intermediate and final evaluation. |

The 10 cm floor (`--min_height_m`) and the takeoff grace (`--takeoff_grace_s`) apply only
with `--sim_to_real=residual`; plain simulation has neither. The free motor fraction
(`--motor_free_fraction=0.8`) applies everywhere. The knob enters the observation as Fourier features
`[a, sin(2^k πa), cos(2^k πa)]`, k < `--knob_frequencies` (3 → 7 features; 0 → `a` alone),
and, with `--film=True`, scales and shifts every hidden layer of actor and critic (FiLM,
zero-initialized). Implementation: [aggressiveness](env_wrapper/aggressiveness.py),
[rules](env_wrapper/rules.py), [network](network.py).

## Setup

```bash
pixi install --locked -e gpu -e gpu-tests -e default
export XLA_PYTHON_CLIENT_PREALLOCATE=false SCIPY_ARRAY_API=1
```

With the knob, the defaults peak at **10.1 GiB** in use on an RTX 5090 (JAX
`peak_bytes_in_use`, pretrain + race + final evaluation), so they fit a 16 GB card. Policy
3×512: 9.4 GiB; policy 4×256: 10.8 GiB; policy and value 512 wide: 14.8 GiB. `nvidia-smi`
shows about 12.5 GiB on a 16 GB RTX 5080, above JAX's default cap of 75% of the card, so on
16 GB cards also `export XLA_CLIENT_MEM_FRACTION=0.9` (the sweep YAML sets it). A 512-wide critic does not fit a
5080 at these sizes even then; 12288 worlds with batch 3072 do (12.9 GiB in `nvidia-smi`).

## 1. Train one model

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.train \
  --run_name=race_s1 --seed=1
```

All other options use the defaults below. Override any option with `--name=value`:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.train \
  --run_name=race_custom --seed=2 --race_steps=10000000000 \
  --policy_layers='(256,256,256)' --anneal_steps=400000000 \
  --pretrain_eval_every_steps=80000000 --race_eval_every_steps=1600000000
```

Pretrain stops early when success reaches the switching threshold; if the threshold is not
reached within its budget, race is skipped. Weight continuation requires a new run name,
matching network/environment settings and
`--start_stage=race --continue_race=True --start_params=PATH/race_final.pkl`.
This restores weights/normalization; Adam and rollout state start fresh.

`--reference_path=hermite` keeps the original cubic reference (default).
`--reference_path=dynamic` loads the bundled offline dynamic-model reference. The choice controls
pretrain path-progress shaping and path-based training starts in all stages; official-start
evaluation and the race reward are unchanged. The dynamic guide adapts to randomized gate poses.
Training loads a 33-point polyline per leg; it never runs a trajectory optimizer during rollouts.
The guide is not replanned for every randomized obstacle. Path-start proposals still undergo
the existing bounds and collision checks in the current scene.
The bundled dynamic route is the simplified model's estimate (0.8 N, 80-degree tilt,
8 rad/s thrust-direction rate), which has known simulator geometry contacts. Like the original
Hermite curve, it is a soft guide, not a collision-free trajectory or an optimality certificate.
The bundled artifact is a full solve of the current 23-pass course (estimated lap
12.62 s, peak speed 6.63 m/s). See the [reference generator](env_wrapper/reference_generator/README.md).

The current Level 2 course has 23 signed gate passes and finishes at `-2`. Gate and
obstacle poses follow `config/level2.toml`. New training saves `track.toml` in its run;
evaluation reads that snapshot. Pass `--track_config=/path/to/track.toml` to select an
explicit course for training or evaluation. Checkpoints from before the knob (49-D
observation) are not compatible with this branch.

Pretrain **always evaluates** because evaluation success (averaged over the evaluation
levels) determines when to switch to race. Each evaluation prints and logs success, lap time
and mean speed per level (`eval/a0/...`, `eval/a0.5/...`, `eval/a1/...`): if these curves do
not separate, the policy ignores the knob.
Intermediate evaluation during race/anneal is **on by default**.
Disable it with `--intermediate_eval=False`;
`--pretrain_eval_every_steps` and `--race_eval_every_steps` independently control spacing.
By default, pretrain uses `--eval_every_steps` (80M); race/anneal uses 20 times the
pretrain interval (1.6B). Setting `--race_eval_every_steps` overrides that ratio.
Intervals count environment transitions and round up to training boundaries; lower
`--eval_every_steps` if finer race spacing is needed.
Final evaluation after race/anneal still runs regardless of this flag.
Use `--final_eval=False` to skip final evaluation explicitly.

<details>
<summary><strong>Training arguments: meaning and actual defaults</strong></summary>

Defaults come from `train.py`; `None` reward overrides use the preset described in the table.
Boolean/list examples: `--continue_race=True`, `--policy_layers='(256,256)'`.

| Argument | Default when omitted | Meaning |
| --- | --- | --- |
| `--run_name` | `None` | Output folder name; generated from the current time when omitted. |
| `--output_root` | `None` | Parent output folder; None uses rl_race/outputs. |
| `--seed` | `0` | Training random seed. |
| `--device` | `gpu` | Simulator device: gpu or cpu. |
| `--roll_limit_deg` | `70.0` | Absolute target roll limit, degrees (plus/minus). |
| `--pitch_limit_deg` | `70.0` | Absolute target pitch limit, degrees (plus/minus). |
| `--yaw_limit_deg` | `70.0` | Absolute target yaw limit, degrees (plus/minus). |
| `--thrust_min_fraction` | `0.0` | Lower fraction of the official thrust range, between 0 and 1. |
| `--thrust_max_fraction` | `1.0` | Upper fraction of the official thrust range, between 0 and 1. |
| `--n_gates` | `2` | Upcoming gates encoded in the observation: 2 gives 49D; 3 gives 56D. |
| `--official_start_prob` | `0.5` | Official-start probability; remaining starts are sampled along the path. |
| `--max_episode_steps` | `1250` | Maximum control steps per episode: 25 seconds at 50 Hz. |
| `--reference_path` | `hermite` | `hermite` or the bundled offline `dynamic` guide. |
| `--sim_to_real` | `none` | `none`, `residual` (requires trained weights), `legacy_v4`, or `legacy_v7`. |
| `--sim_to_real_nominal_prob` | `0.0` | Original-plant episode probability when a sim-to-real profile is enabled. |
| `--pretrain_max_steps` | `2000000000` | Maximum pretrain environment transitions; may switch earlier. |
| `--pretrain_crash` | `20.0` | Pretrain crash penalty. |
| `--pretrain_time` | `0.2` | Pretrain time penalty per control step. |
| `--pretrain_progress` | `None` | Path-progress coefficient; None uses dense_path preset (15). |
| `--pretrain_path_lateral` | `None` | Path-distance weight; None uses preset (1). |
| `--race_steps` | `12000000000` | Requested race environment transitions, rounded up by Brax. |
| `--switch_success` | `0.3` | Pretrain official-start success threshold for switching to race. |
| `--critic_only_iterations` | `10` | PPO iterations freezing the actor after resetting the critic. |
| `--start_params` | `None` | Checkpoint path for weight continuation; None starts from scratch. |
| `--start_stage` | `pretrain` | Starting stage: pretrain, race or anneal. |
| `--continue_race` | `False` | Keep the restored critic for race continuation; otherwise reset it. |
| `--start_step` | `0` | Offset for cumulative step logs; does not advance optimizer state. |
| `--lr_decay_to` | `1.0` | Final learning-rate multiplier for race continuation. |
| `--warmup_iterations` | `0` | Learning-rate warmup iterations for race continuation. |
| `--anneal_steps` | `0` | Anneal transitions after race; 0 disables anneal. |
| `--anneal_to` | `0.1` | Final learning-rate multiplier during anneal. |
| `--anneal_warmup_iterations` | `5` | Learning-rate warmup iterations during anneal. |
| `--race_time` | `0.05` | Race time penalty per control step (2.5 per second at 50 Hz). |
| `--race_crash` | `20.0` | Race crash penalty. |
| `--race_gate` | `5.0` | Reward per gate passed. |
| `--race_lap` | `10.0` | Reward for finishing a lap. |
| `--race_lap_bonus` | `None` | Optional lap-time bonus coefficient; None uses preset (0). |
| `--race_lap_ref` | `None` | Reference lap time in seconds for that bonus; None uses preset (4). |
| `--num_envs` | `16384` | Parallel simulator worlds. |
| `--unroll_length` | `32` | Consecutive steps in each trajectory segment / GAE window. |
| `--batch_size` | `4096` | Trajectory segments per SGD minibatch (not individual transitions). |
| `--num_minibatches` | `32` | Minibatches covering one collected rollout per epoch. |
| `--num_updates_per_batch` | `4` | Epochs over the same collected rollout. |
| `--learning_rate` | `0.0003` | Pretrain learning rate; critic learning rate in race/anneal. |
| `--policy_lr_after_switch` | `0.0001` | Actor learning rate in race/anneal. |
| `--entropy_cost` | `0.005` | Entropy regularization coefficient. |
| `--noise_scale` | `1.0` | Exploration standard-deviation multiplier; deterministic export is unaffected. |
| `--discounting` | `0.995` | Discount factor gamma. |
| `--gae_lambda` | `0.95` | GAE lambda. |
| `--clipping_epsilon` | `0.2` | PPO ratio clipping threshold. |
| `--max_grad_norm` | `1.0` | Global gradient norm limit. |
| `--policy_layers` | `(256, 256, 256)` | Actor hidden-layer widths. |
| `--value_layers` | `(256, 256, 256, 256)` | Critic hidden-layer widths. |
| `--activation` | `swish` | swish, elu, relu or tanh. |
| `--intermediate_eval` | `True` | Run periodic evaluation during race/anneal; pretrain always evaluates for stage switching. |
| `--eval_every_steps` | `80000000` | Common evaluation interval; also controls race/anneal training and checkpoint spacing. |
| `--pretrain_eval_every_steps` | `None` | Pretrain evaluation interval; None uses eval_every_steps. |
| `--race_eval_every_steps` | `None` | Race/anneal evaluation interval with intermediate_eval=True; None uses 20 × the pretrain interval. Does not change the training budget. |
| `--num_eval_envs` | `512` | Intermediate evaluation worlds. |
| `--final_eval_episodes` | `1024` | Final official-start episodes PER evaluation seed. |
| `--final_eval_seeds` | `(100000, 200000, 300000)` | Seeds for final evaluation, independent of the training seed. |
| `--final_eval_batch_size` | `256` | Worlds per final evaluation batch. |
| `--save_step_checkpoints` | `False` | Also retain numbered checkpoints at training chunk boundaries. |
| `--final_eval` | `True` | Run independent final evaluation after race/anneal. |
| `--wandb_project` | `None` | Standalone-run logging project; None disables standalone W&B initialization. |
| `--wandb_entity` | `None` | Standalone W&B user/team; None uses account default. |
| `--wandb_group` | `None` | Optional standalone W&B run group. |
| `--knob_frequencies` | `3` | Fourier frequencies of the knob features; 0 appends `a` alone. |
| `--film` | `True` | FiLM conditioning of every hidden layer on the knob features. |

</details>

**PPO counts:** one rollout has `batch_size × num_minibatches × unroll_length` transitions;
one iteration makes `num_minibatches × num_updates_per_batch` SGD updates. With the defaults,
12B requested race steps round to **3,000 PPO iterations / 384,000 SGD updates**.
Changing batch size changes these counts; it is not only a VRAM setting.

### Fine-tune in the residual sim-to-real plant

`--sim_to_real=residual` replaces plain Crazyflow by the learned CF2 residual plant
(see the [wrapper guide](env_wrapper/sim_to_real_wrapper/README.md)). `finetune_sim_to_real`
continues a finished run in it with the run's own race reward and knob ranges:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.finetune_sim_to_real \
  --source=lsy_drone_racing/control/rl_race/outputs/league_pool_candidates/raw/bpkxw6ao_s3
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--source` | Required | Run directory (its final evaluated stage) or a `checkpoints/{race,anneal}_final.pkl`. |
| `--run_name` | `<source>_residual_s<seed>` | Output folder under `outputs/sim_to_real_finetune/`. |
| `--seed` | `22` | Training seed. |
| `--iterations` | `768` | PPO iterations at the source's PPO sizes (~2 h on an RTX 5080). |
| any `train` option | | E.g. `--sim_to_real_gate_margin=0.03`. |

Recipe: exploration std of all four actions reset to 0.25, critic and normalizer kept,
policy lr 2e-5, value lr 1e-4 (5-iteration warmup, decay to 0.5×), entropy 1e-3.
Plant and conservative rules are the `train` residual defaults: 20% nominal episodes,
residual gain U(0.9, 1.1) per episode, gate shrink 1.5 cm, boundary margins up to
10 cm (x) / 8 cm (y), 10 cm floor and takeoff grace. The run holds `final_evaluation.json`
(residual mixture, official geometry), `nominal_evaluation.json` (plain simulation) and
`exported/` for deployment. Peak on an RTX 5080 with `XLA_CLIENT_MEM_FRACTION=0.9`:
13.2 GiB in `nvidia-smi`.

## 2. Run a sweep on one or more machines

Create a sweep **once**:

```bash
pixi run -e gpu wandb login
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.sweep \
  --machine 9-2-3 --create lsy_drone_racing/control/rl_race/sweeps/aggressiveness_large.yaml
```

Copy the returned `ENTITY/PROJECT/SWEEP_ID`. Start an agent in tmux on each machine,
using the **same sweep ID and a different machine label**:

```bash
# Machine 9-2-3
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.sweep \
  --machine 9-2-3 --sweep ENTITY/PROJECT/SWEEP_ID

# Machine 9-1-2, from the same shared project directory
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.sweep \
  --machine 9-1-2 --sweep ENTITY/PROJECT/SWEEP_ID
```

Each agent runs one trial at a time. Directories are created automatically.
Without arguments, `sweep.py` executes one agent-assigned trial; users normally use the launcher flags below.

| Launcher argument | Default when omitted | Meaning |
| --- | --- | --- |
| `--machine` | Required with create/join | Unique machine/agent label; isolates local W&B state. |
| `--create` | None | YAML path; create a cloud sweep. Mutually exclusive with `--sweep`. |
| `--sweep` | None | Existing `ENTITY/PROJECT/SWEEP_ID` to join. |
| `--project` | lsy-drone-racing | Project for sweep creation. |
| `--count` | Unlimited | Maximum trials for this agent, until the sweep is exhausted. |
| `--hours` | Unlimited | Wall-time limit; interrupts the current trial at the deadline. |
| `--dry-run` | False | Create local directories and print the command without starting W&B. |

**YAMLs.** Two short sweeps (1000 race iterations, default sizes) chose the current defaults;
[sweeps/aggressiveness_large.yaml](sweeps/aggressiveness_large.yaml) is the full-length study.

- Round 1 (W&B `8enzjh6a`, one change each around the old defaults): `a` orders lap time and
  speed monotonically, also at untrained interior levels (holdout at a = 0, 0.1, …, 1), except
  with a narrow range. The motor penalty sets the `a = 0` speed (0.2 / 0.1 / 0.05 → 22.9 /
  19.4 / 16.6 s); no tilt rule of 60–70° ever triggered; time scale 0 at `a = 0` made that
  level hover early; γ 0.995 gave the fastest `a = 1`.
- Round 2 ([sweeps/aggressiveness_small.yaml](sweeps/aggressiveness_small.yaml), W&B
  `vkxogdgn`, around motor 0.2–0, time 0.25–1, γ 0.995): three seeds differ by 0.3 s at
  `a = 1`. Scaling only the time term leaves `a` without effect (0.1 s spread), a constant
  time term gave the best `a = 1` success (99.4%), motor 0.4–0 is too slow at `a = 0` (50%
  finish in 25 s), tilt 45–90° widened the spread to 7.6 s without slowing `a = 1`. Network
  size, FiLM vs. concatenation, the dynamic reference and γ 0.998 stayed within seed noise.

The large sweep runs 20 conditions × 3 training seeds = 60 runs at the default sizes
(16384 worlds, batch 4096, 32 minibatches, unroll 32, four epochs: 4,194,304 transitions and
128 updates per iteration): 3000 race iterations (384,000 updates), then 400 anneal iterations
on every run. `race_final.pkl` keeps the pre-anneal policy, so each run also compares anneal on
the same seed. About 4.5 h per run on an RTX 5090 and 8 h on a 5080.

| Condition | Change from the defaults |
| --- | --- |
| `base` | none |
| `motor_0.1`, `motor_0.3` | motor penalty 0.1–0, 0.3–0 |
| `tilt_55`, `tilt_45`, `tilt_45_motor_0.3` | tilt 55–90°, 45–90°, 45–90° with motor 0.3–0 |
| `time_floor` | time scale 0.25–1 instead of constant |
| `progress_flat` | pretrain progress cap 8.3 m/s at every level |
| `specialist_a1`, `specialist_a0` | every knob fixed at its `a = 1` / `a = 0` value: one-level policies |
| `concat_raw`, `concat_fourier`, `film_raw` | no FiLM with `a` alone / with Fourier features; FiLM with `a` alone |
| `dynamic_reference` | dynamic guide |
| `gamma_0.99`, `gamma_0.998` | discount |
| `actor_lr_5e-5`, `actor_lr_2e-4` | actor learning rate after the switch |
| `net_wide`, `net_deep` | policy 3×512, policy 4×256 |

Large-sweep result (W&B `vfiobi9q`, 47 of 60 runs finished): `a = 1` lands at 15.1–15.8 s for every
recipe, the `a = 0` costs set the spread (tilt 45° + motor 0.3: 8.4 s), and anneal changes nothing.
The three dynamic runs fly almost the same path (about 10 cm apart against 13 cm between Hermite runs).
So [sweeps/aggressiveness_dynamic.yaml](sweeps/aggressiveness_dynamic.yaml) runs 16 dynamic-reference
recipes, one seed each, to find dynamic policies with different paths: knob ranges, PPO and network
variants, and how strongly pretraining pulls towards the reference (`pretrain_path_lateral`
0.3 / 3, `switch_success` 0.15). 1800 race iterations, no anneal: about 2.5 h per run on an
RTX 5090 and 4.5 h on a 5080.

The YAML command calls `python` instead of `pixi run`, so each trial uses the Python
environment that launched it. A failed trial (OOM, crash) stops its agent, so a broken GPU loses
one run instead of the rest of the grid: check the log and restart the agent there. A W&B stop or
Ctrl-C still reaches the training process. Keep this command in new sweep YAMLs.

Each entry of `parameters.experiment.values` is one complete grid point merged over the fixed
parameters. Training options go inside YAML `parameters`; omitted options inherit `train.py`
defaults. The adapter records the experiment name in W&B and the trial manifest, and sets run
names, output subdirectories and W&B ownership automatically.

| Additional YAML parameter | Default when omitted | Meaning |
| --- | --- | --- |
| `experiment` | None | Named dictionary of training overrides, selected as one complete grid point. |
| `tilt_limit_deg` | None | Set roll and pitch limits together; cannot combine with separate roll/pitch limits. |
| `upload_checkpoint` | True | Include the final checkpoint in the model artifact. |
| `sweep_trial_count` | 1 | Total planned trials for estimating cloud weight storage. |
| `cloud_checkpoint_budget_gb` | None (unlimited) | Optional explicit storage cap; skip weight uploads only when the estimated sweep storage exceeds this cap. |

All supplied sweep YAMLs enable checkpoint uploads. Standalone training with
`--wandb_project` also uploads each completed stage's weights and replay configuration
before final evaluation. Pass `--upload_checkpoint=False` to explicitly disable it.

Changing a local YAML does **not** update an existing cloud sweep: create a new sweep.
An interrupted trial keeps its saved checkpoints but does not automatically resume.
The sweep command sets `XLA_CLIENT_MEM_FRACTION=0.9` (see Setup); do not also set the legacy
`XLA_PYTHON_CLIENT_MEM_FRACTION`, JAX rejects both together. A 16 GB card must otherwise be empty.

## 3. Find results

```text
outputs/RUN/                              # standalone training
outputs/sweeps/SWEEP_ID/runs/RUN_ID_sSEED/ # sweep trial
  checkpoints/{stage}_latest.pkl          # rolling checkpoint
  checkpoints/{stage}_final.pkl           # stage-end checkpoint
  {stage}_config.json, stages.json        # settings and actual update counts
  final_evaluation.json, final_episodes.json
sweeps/wandb-MACHINE/                     # machine-specific agent logs/cache
```

Final evaluation uses official starts; default is 3 seeds × 1,024 episodes.
No intermediate best-checkpoint selection. Completed sweep trials attach the final model,
config and evaluation to W&B. Confirm the cloud artifact is available before deleting local weights.
Final evaluation runs every level of `--aggr_eval_levels` with the same seeds and reports
`per_level` (`final/a0/...`, `final/a0.5/...`, `final/a1/...`: success, lap time, mean speed,
tilt failures). The top-level success, lap time and scores belong to the most aggressive
level. `final/lap_time_spread` and `final/speed_spread` (slowest minus fastest level) show
whether the knob changes behaviour. Sort `final/leaderboard_score` ascending (success ≥50%,
then successful mean time), or `final/balanced_score` for an 80% threshold.

## 4. Evaluate, export and record

```bash
# Independent evaluation; adds holdout reports without replacing the original final report.
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.evaluation \
  --run_dir=PATH_TO_RUN --stage=race --episodes=1024 \
  --seeds='(900001,900002,900003)' --levels='(0,0.25,0.5,0.75,1)' --report_name=holdout

# Portable actor + normalizer. Use --stage=anneal when that was the final stage.
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.export \
  --run_dir=PATH_TO_RUN --stage=race --destination=PATH_TO_RUN/exported
```

Export defaults: `checkpoint=final`, `destination=rl_race/deploy_model`, `overwrite=False`.
The bundle (format v3) contains the normalizer, MLP and FiLM layers. The controller reads
the knob from `controller.aggressiveness` in the level TOML (default `0`, most conservative);
the attribute `RaceController.aggressiveness` may also change between control steps.

Exports for the 2026-12-14 flight test (paths relative to `rl_race/`; `level2.toml` selects the
first, set `controller.model_dir` to switch):

| `model_dir` | Source |
| --- | --- |
| `deploy_model/aggressiveness_residual_finetune/bpkxw6ao_s3_residual_s22` | Hermite, tilt 45 deg at a = 0, residual finetune |
| `deploy_model/aggressiveness_residual_finetune/n8f0pthg_s1_residual_s22` | dynamic, residual finetune |
| `deploy_model/aggressiveness_raw/sdwdrnza_s1` | Hermite, no finetune (`anneal_final`) |
| `deploy_model/aggressiveness_raw/pb2724gi_s1` | dynamic, no finetune (`race_final`) |

Run the single policy with:

```bash
pixi run -e default python scripts/sim.py --config=level2.toml \
  --controller=rl_race_controller.py --n_runs=20 --render=False
pixi run -e default python personal_tools/record_run.py --config level2.toml \
  --controller rl_race_controller.py --output-dir runs/my_run --n_runs 1 \
  --width 640 --height 360 --fps 30
```

Recording/replay details: [personal_tools guide](../../../personal_tools/README.record_replay.md).
Implementation: [train](train.py), [networks](network.py), [environment](env_wrapper/), [sweep](sweep.py).
