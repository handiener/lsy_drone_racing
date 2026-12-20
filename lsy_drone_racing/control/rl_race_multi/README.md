# Recurrent drone racing

LSTM PPO with a three-stage curriculum: **Dense solo → Sparse solo → Multi**.
Multi trains one learner against frozen opponents in a shared two-drone world.
This package runs independently of `rl_race`.

The default actor and critic each use LSTM(256) → MLP(512,512). Observations have
57 dimensions: 49 ego features and 8 opponent features. Solo training keeps the
opponent features zero; LSTM state persists across rollout segments and resets
at episode boundaries.

## Setup

Run commands from the repository root, using the GPU Pixi environment.
The sweep launcher sets the required environment variables automatically;
single-GPU sweep workers need no manual exports. For direct training/evaluation:

```bash
export SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
# Optional GPU availability check.
pixi run -e gpu python -c 'import jax; print(jax.devices("gpu"))'
```

On a machine with multiple GPUs, set `CUDA_VISIBLE_DEVICES` for each worker.

[configs/full.yaml](configs/full.yaml) contains shared training defaults;
[configs/smoke.yaml](configs/smoke.yaml) provides a small flow test. The full
recipe uses 16,384 worlds and batch 4,096. Override execution sizes for smaller
GPUs, as in the examples below. Required shape constraint:
`batch_size × num_minibatches` must be divisible by `num_envs`.

## Training

All stages use `train.py`. Define a common command once in your Bash session:

```bash
train=(pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train
  --config_file=lsy_drone_racing/control/rl_race_multi/configs/full.yaml
  --batch_size=512 --unroll_length=64
  --pretrain_max_steps=503316480 --race_steps=629145600 --multi_steps=671088640
  --eval_every_steps=41943040)

# Dense → Sparse, saving a standalone solo LSTM.
"${train[@]}" --num_envs=2048 --end_stage=race --run_name=solo_s1

# Dense only.
"${train[@]}" --num_envs=2048 --end_stage=pretrain --run_name=dense_s1

# Sparse only, starting from Dense weights.
"${train[@]}" --num_envs=2048 --start_stage=race --end_stage=race \
  --start_params=PATH/checkpoints/pretrain_final.pkl --run_name=sparse_s1

# Multi only, starting from the chosen Sparse weights.
"${train[@]}" --num_envs=2048 --start_stage=multi --run_name=multi_s1 \
  --start_params=SOLO_RUN/checkpoints/race_final.pkl \
  --solo_checkpoint=SOLO_RUN/checkpoints/race_final.pkl

# Complete Dense → Sparse → Multi curriculum.
"${train[@]}" --num_envs=2048 --run_name=curriculum_s1
```

These examples preserve the full recipe's PPO iteration caps (3,840 / 4,800 /
5,120) at the smaller collection size. Sweep files specify their own budgets.

| Stage | Reward | Default transition condition |
| --- | --- | --- |
| `pretrain` | Dense reference-path reward | Evaluation success ≥ 30% |
| `race` | Sparse gate/finish reward with time/crash costs | Evaluation success ≥ 70% |
| `multi` | Competitive sparse (default), or safe progress | Full stage budget |

A solo stage below its success threshold stops at its budget and saves its
checkpoint. `--stop_on_success=False` runs the selected final solo stage for its
full budget; earlier stages still require their success gates. Stage switches
retain the actor and normalizer, with configurable critic reset/warmup.

Stage budgets count learner transitions. One PPO iteration collects
`batch_size × num_minibatches × unroll_length` transitions and performs
`num_minibatches × num_updates_per_batch` optimizer updates. When changing the
collection size, scale stage budgets to preserve the intended update count.
`critic_only_iterations` counts PPO iterations.

Select a reference with `--reference_path=hermite` (default) or
`--reference_path=dynamic`. It affects Dense guidance and solo path starts.
The [reference generator](env_wrapper/reference_generator/README.md) is bundled
locally. Architecture flags are `--hidden_size`, `--policy_layers`,
`--value_layers` and `--activation`, for example:

```bash
"${train[@]}" --num_envs=2048 --end_stage=race --run_name=large_dynamic \
  --reference_path=dynamic --hidden_size=512 \
  '--policy_layers=(512,512)' '--value_layers=(512,512)'
```

Loaded weights require matching architecture and action limits. YAML contains
training keyword arguments; explicitly supplied CLI values override it, including
values equal to Python defaults. Unknown keys fail.
Use `pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train --help`
for all options.

Training uses `config/level2_LSTM_solo.toml` and `config/multi_level2_RL.toml`, pinned into
each run. The current course has 23 signed passes, ending at `-2`; gate and obstacle geometry
is shared with the single-policy track. The dynamic reference is a full solve of this
course. Existing model architectures and weights remain loadable.
Evaluation defaults to each run's pinned course; pass `--track_config` to evaluate an
old raw policy explicitly on the current course.
Control is 50 Hz and the default episode limit is 25 seconds. New Multi
training continues after an opponent crashes or finishes; it resets at the learner's
own crash, finish or deadline. A win requires completion. Evaluation waits for both
drones to end, or the deadline; an unresolved training crash is logged separately.

`multi_level2_RL.toml` is the shared current Multi configuration for PPO training,
simulation and deployment. Its default controllers are the retained Solo LSTM and
MLP actors. PPO constructs its learner and league opponents independently of the
TOML's controller entries, so sharing this file does not change policy selection
during training. The original `multi_level2.toml` remains the old default course
for generic environment examples/tests.

Multi runs in plain simulation by default. `--multi_sim_to_real=residual` adds the learned plant
together with shrunk gates and boundaries and a floor rule. `--multi_downwash=True` enables
[Crazyflow downwash](https://learnsyslab.github.io/crazyflow/examples/plugins/#downwash)
between the drones (default off; a saved run is evaluated with its own setting).

## Aggressiveness knob

The `rl_race` knob also exists for all three LSTM stages (`sim_to_real=none` and
`multi_sim_to_real=none`; residual fine-tuning does not accept knob policies yet).
Each episode draws `a` in [0, 1]; a = 0 is the most conservative, a = 1 the fastest.
`a` sets the tilt limit (crash beyond it, checked at 500 Hz), the motor penalty, the time
cost and the pretrain progress cap, all linear in `a` (`--aggr_*`, defaults as in `rl_race`:
tilt 70→90°, motor 0.2→0, time 1→1, progress cap 3→8.3 m/s). The knob is appended after the
57 league features as `[a, sin(2^k πa), cos(2^k πa)]`, k < `--knob_frequencies` (64D for 3).

`--knob` selects how the LSTM reads it (actor and critic alike):

| `--knob` | LSTM input | Head after the LSTM |
| --- | --- | --- |
| `none` (default) | 57D, no knob | plain (league-compatible policy) |
| `append` | 57D + knob: the memory depends on `a` | plain |
| `film` | 57D only: the memory is knob-free | FiLM `h·(1+γ)+β` from the knob |
| `append_film` | 57D + knob | FiLM (the `rl_race` MLP default) |

FiLM layers start at zero and never act on the LSTM cell or carry. By default `a` stays fixed
for an episode; `--aggr_redraw_prob=p` redraws it with probability `p` per step (the tilt limit
follows at once), so the LSTM also trains on knob changes mid-flight. Evaluation runs the
fixed levels `--aggr_eval_levels` (default 0, 0.5, 1): W&B `eval/a{level}/...` during
training and `per_level` in `final_evaluation.json`, whose top-level numbers belong to the
most aggressive level. The exported controller reads `aggressiveness` from its
`[controller]` entry (default 0); `controller.aggressiveness` may change between steps.

```bash
"${train[@]}" --num_envs=2048 --end_stage=race --knob=film --run_name=knob_film_s1
```

`sweeps/aggressiveness_lstm.yaml` (60 runs) compares the three modes, mid-flight redraws,
references and knob ranges, with seeds and one-factor variations. It uses the recipe of the
best solo LSTM `8i8g46fq_s1` (8,192 worlds, 262,144 transitions per iteration) with 36,000
race iterations: ~12.5 h per run on an RTX 5080 (~18.5 h with hidden 512), about half on a
5090; both sizes fit a 16 GB card with `XLA_CLIENT_MEM_FRACTION=0.9`. Knob policies need
`--end_stage=race --stop_on_success=False`, otherwise the race stage stops at 70% success.

Result (W&B `9k81bcvx`, 53 of 60 runs finished):
- `a = 1` reaches 14.9–16.2 s, as fast as the MLP knob.
- `append` and `append_film` are equal; `film` is less reliable.
- Redraw is what makes mid-flight changes of `a` safe. Without it, sudden drops 1 → 0 often fail;
  with 0.0005–0.002 every plan stays near 90% or above.
- Redraw costs `a = 1` speed, because the tilt limit moves at once: +0.4 s with the default range,
  +2.7 s with tilt 45°.
- Hidden 512 does not help, and `a = 1` plateaus after ~16–20k race iterations.
- In pure simulation 10 of 52 runs slide along the floor on one leg (no floor rule there).

Use `append_film` with the default range and redraw 0.0005–0.002.

### Knob and opponent mix in Multi

With `--knob`, both drones of a race have their own `a`: the learner's is drawn as in the solo
stages, the opponent's uniformly from `--aggr_opponent_range` (default 0 to 1) and fixed for the
race. Every opponent reads it in its own way: knob LSTMs and MLPs through their own encoding, PD
controllers as cruise speed. Policies without a knob ignore it. The environment checks each drone's
tilt limit at 500 Hz in plain simulation. Unlike the solo stages it also requires takeoff within 1 s
and at least 10 cm of height afterwards, so waiting on the ground is no way to avoid collisions.

`--aggr_collision_scale='[1.5, 1]'` multiplies the cost of a collision with the knob: careful drones avoid
contact more than fast ones (default `[1, 1]`: the same cost for all). Keep the crash cost close to it:
if a crash is much cheaper than a collision, careful drones crash on purpose.

`--league_mix='{"pd":0.15,"solo":0.25,"ippo":0.25,"history":0.35}'` sets the share of races per
opponent kind (pool members of a kind are drawn uniformly, snapshots by rank). Kinds without members
leave their share to the others. `final_evaluation.json` reports every learner level against every
kind in `per_kind`. See [league_pool](league_pool/README.md) for the kinds and
[rl_race_multi_ippo](../rl_race_multi_ippo/README.md) for training IPPO opponents. The `boomer` kind is legacy (see
[rl_race_boomer](../rl_race_multi_ippo/rl_race_boomer/README.md)); the pool holds no boomers.

## Multi rewards

Select `--multi_reward=competitive_sparse` or `--multi_reward=safe_progress`.
They adapt [Agile Flight](https://arxiv.org/abs/2512.11781) and
[Superhuman Safe and Agile Racing](https://arxiv.org/abs/2605.22748), respectively;
they retain this project's official collision rules and attitude-control interface.

| Term | Competitive sparse | Safe progress |
| --- | ---: | ---: |
| Gate | 5, plus 5 if first (half bonus for a same-step tie) | 0 |
| Actual completion / additional win bonus | 10 / 50 | 10 / 50 |
| Next-gate distance reduction | 0 | 1 per metre |
| Centered ranking per step | 0 | ±0.005 while both race |
| Proximity coefficient | 0 | 0.02, speed-dependent exponential |
| Time / body-rate coefficient | 0.05 / 0.005 | 0.02 / 0.005 |
| Ordinary crash / inter-agent collision / timeout | 20 / 40 / 20 | 20 / 40 / 20 |

Override fields with `--multi_reward_overrides='{"lead_bonus":10,"win_bonus":50}'`.
Distance progress uses the same target on both sides of a gate-crossing step.
Ranking cannot make stationary flight profitable. Crashes are charged once,
rewards stop after the learner ends, and the hard deadline is not bootstrapped.
Opponent failure alone gives no win bonus. The two Solo rewards are unchanged.

On entering Multi, the learner's pre-tanh action std is reset to
`--multi_initial_std=0.25`, including resumed Multi runs. Only the std output
columns are reset; means, recurrent features and normalizer are retained, and
std remains learnable. Use `--multi_initial_std=None` to inherit the saved std,
or a larger value to increase initial exploration. Solo stages and frozen
opponents are unaffected.

Solo never trains the opponent input weights, so they hold random values. With
the default `--opponent_input_ramp_iterations=0` Multi starts them at zero: the
policy first flies like Solo and learns to use the opponent. A positive value
keeps the random weights and multiplies the normalized opponent features by a
gain that rises linearly from 0 to 1 over that many actor PPO iterations, after
critic-only warmup. Rollout and PPO loss use the same gain; checkpoints,
evaluation, exports and frozen opponents retain it. Multi resume continues the
saved weights, ramp and speed; legacy Multi starts at gain 1.
The reward sweep compares 128/512/1536 iterations. New profiles retain at least
`fixed_opponent_fraction` against the original Solo when no manual pool exists.
Use `--multi_reward=legacy` for the archived rewards and first-event training.
Old checkpoints retain their recorded behavior when evaluated.

## Sim-to-real

Solo Dense/Sparse training keeps its original environment by default. Continue a
chosen Sparse LSTM with the mixed profile through the same training entry:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train \
  --finetune_source=lsy_drone_racing/control/rl_race_multi/outputs/best_candidates/nqrtdfwp_s1 \
  --run_name=nqrtdfwp_mixed_s22
```

`--finetune_source` accepts a run directory or a trusted race `.pkl`. It inherits
the network, normalization, reference, reward, action limits, batch settings and
other policy settings. Finetuning selects the current master Solo/Multi TOMLs rather
than the source run's old course snapshots; explicit `--solo_config`/`--multi_config`
overrides remain available. Actor and critic are restored; optimizer and recurrent carry restart.
Each child saves numbered checkpoints, final mixed/nominal/perturbed evaluation
reports and an `exported/` actor.

The local default residual is selected model **A** (256 hidden units, two layers,
epoch 96). The first 20 control steps update its LSTM while linearly ramping the
residual weight from 0.05 to 1.0; later steps keep weight 1.0. Each episode also uses
a fixed random gain from 0.9–1.1. Residual finetuning samples
the full Multi launch square, x=[0.37, 0.63], y=[-1.13, -0.87] m, preserving height
and attitude sampling. Continue raw policies directly on the current 23-pass track;
no separate raw course-adaptation stage is required. Existing std reset is retained.

The finetune entrypoint now runs `aggressive → default → conservative`, each starting
from the same frozen source and residual. Actual-tilt thresholds are 90/80/70 degrees,
motor weights 0/0.05/0.10, and time costs source/half-source/zero; discount and
angular-rate cost are retained. Results use
`outputs/sim_to_real_finetune/RUN/RUN_<profile>/` plus a group `profiles.json`.
Use `--finetune_profiles=default` for one run or `--finetune_dry_run=True` to inspect
the plan. Iteration/step budgets below apply **per profile**. See the
[profile guide](env_wrapper/sim_to_real_wrapper/README.md#sequential-ppo-finetune-profiles).

The default per-profile budget targets 98,304 optimizer updates: 6,144 PPO iterations with
four minibatches and four epochs. Each iteration collects
`batch_size × num_minibatches × unroll_length` transitions. Override the budget
with `--finetune_iterations=4096` or `--finetune_steps=536870912` (whole rollouts).
`--checkpoint_every_iterations=1024` sets checkpoint spacing and must divide the
iteration budget. Defaults use actor/critic LR `2e-5/1e-4`, five warmup iterations,
decay to 50%, and entropy `0.001`. Execution sizes remain overridable.

The active `residual` backend uses original Crazyflow plus a learned recurrent mean
correction and separate IO timing/filtering. It requires a trained checkpoint; preparation
does not launch fitting. Copy the single stack's trained NPZ into this stack's local weights
directory without conversion. See the [wrapper guide](env_wrapper/sim_to_real_wrapper/README.md).

**Multi training and evaluation use the same environment wrapper for both drones**,
including every league opponent. New Multi training defaults to `residual`;
solo uses `--sim_to_real`, Multi uses `--multi_sim_to_real`, and both use
`--sim_to_real_weights_path=/path/to/trained/residual.npz`. Nominal probability defaults
to zero. Setting the stage's profile to `none` provides
a nominal baseline. Evaluation inherits the checkpoint's saved profile; legacy
checkpoints without a profile retain their original nominal evaluation.

```bash
# Learned-plant evaluation; use --sim_to_real=none for ordinary simulation.
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.evaluation \
  --run_dir=RUN --stage=race --sim_to_real=residual \
  --sim_to_real_nominal_prob=0 --report_name=perturbed_holdout
```

Use `--checkpoint_label=step_000134217728` to evaluate a numbered checkpoint.
Exported controllers contain no simulator perturbations; `scripts/multi_sim.py`
uses its own official environment and TOML.

## Outputs and resume

Runs are saved under `rl_race_multi/outputs/RUN/`:

- `settings.json`, `stages.json`, `metrics.jsonl` and per-stage configuration.
- `checkpoints/{pretrain,race,multi}_{latest,final}.pkl`.
- Pinned track TOMLs, final evaluation reports and the recorded opponent league.

Resume into a new run, supplying the original architecture/action configuration:

```bash
"${train[@]}" --num_envs=2048 --start_stage=multi --run_name=multi_resume \
  --start_params=RUN/checkpoints/multi_latest.pkl \
  --solo_checkpoint=SOLO_RUN/checkpoints/race_final.pkl \
  --league_manifest=RUN/league/manifest.json
```

Resume restores weights, normalization and league models. Optimizer, RNG,
recurrent carry and local stage counters restart; set the remaining stage budget
explicitly. `start_stage=race` also accepts a Dense checkpoint. MLP weights can
be opponents but cannot initialize the LSTM learner.

## Opponent league

Place trusted checkpoints in [league_pool/weights/](league_pool/README.md):

```text
weights/
  mlp/        # MLP .pkl plus same-stem .json stage metadata
  lstm/solo/  # Self-contained recurrent pretrain/race .pkl
  lstm/multi/ # Self-contained recurrent multi .pkl
```

Files are scanned recursively when Multi starts; use unique filenames. Set
`--league_weights=OTHER_FOLDER` to select another directory. Metadata determines
model type and architecture. Different LSTM widths and supported 49D MLPs can
coexist, each with its own normalization and action limits. Solo opponents receive
zero opponent features. Opponents are frozen and change only on world reset.

With manual models, `fixed_opponent_fraction=0.25` samples the fixed set uniformly;
the remainder samples history with weights `rank**sampling_exponent`. Before
history exists, only fixed opponents are used. Without manual models,
`solo_opponent_fraction` controls the original solo/history mix. Each run records
its pool for resume/evaluation; adding files does not hot-load a running job.
See the [pool guide](league_pool/README.md) for formats, capacity and MLP inference.

Alternatively, build a manifest from compatible evaluated recurrent runs:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.league \
  --checkpoints='("RUN_A/checkpoints/multi_final.pkl","RUN_B/checkpoints/multi_final.pkl")' \
  --output=league_pool.json --minimum_success=0.5
```

## Sweeps and tmux

[sweeps/architecture.yaml](sweeps/architecture.yaml) explores solo LSTM capacity,
head depth, reference paths and sequence lengths with paired seeds.
[sweeps/scaling.yaml](sweeps/scaling.yaml) compares larger batch/world settings;
use a separate sweep ID and large-memory GPUs for that queue. Other YAMLs cover
PPO settings and behavior candidates. Create each sweep **once**:

```bash
pixi run -e gpu wandb login
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.sweep \
  --machine setup --create lsy_drone_racing/control/rl_race_multi/sweeps/architecture.yaml
```

For the large-GPU queue, create another sweep with `sweeps/scaling.yaml` instead.
Copy each returned `ENTITY/PROJECT/SWEEP_ID`.

On each machine, open tmux and change to the repository root; no manual exports
are needed for the sweep launcher. Use the existing lab convention:
host `nc-11-2-3` uses machine label `11-2-3`. Start a worker with that label and
the desired queue's ID:

```bash
tmux new -s lstm
# Inside tmux:
pixi run -e gpu python -u -m lsy_drone_racing.control.rl_race_multi.sweep \
  --machine 11-2-3 --sweep ENTITY/PROJECT/SWEEP_ID
```

Use one worker per GPU and a unique machine/GPU label. Workers request successive
trials from the supplied ID; GPU assignment is manual. Changing a local YAML
requires creating a new sweep to use the new configuration.
Optional flags: `--count N`, `--dry-run`, `--hours N` (the
last interrupts an active trial at the deadline). Detach with Ctrl+B then D;
reconnect with `tmux attach -t lstm`. Tmux survives SSH disconnects, not
shutdowns; partial trials do not resume automatically.

Trial outputs: `outputs/sweeps/SWEEP_ID/runs/RUN_ID_sSEED/`. W&B receives final metrics,
metadata and checkpoint artifacts, including league opponent weights. Uploads default
to enabled with no implicit storage cap. Set `upload_checkpoint: false` to opt out,
or explicitly set `cloud_checkpoint_budget_gb` to impose a sweep storage limit.
Standalone training with `--wandb_project` backs up each completed stage's weights
and track/configuration before final evaluation; `--upload_checkpoint=False` opts out.

For Multi reward comparisons, [sweeps/multi_reward.yaml](sweeps/multi_reward.yaml)
contains 18 trials: two finetuned LSTM512 starts (Hermite/Dynamic), three rewards
(sparse, stronger first-gate bonus, progress/safety), and 128/512/1536-iteration
input ramps. Each run uses 2,048 worlds, 262,144 transitions per PPO iteration,
and 6,144 PPO iterations (98,304 optimizer updates, including 80 critic-only PPO).
It uses the prepared 16-model fixed pool; each initial Solo points to its existing
pool copy. Final evaluation runs 4,096 races against that same fixed pool.
`competitive_score` requires 80% completion before comparing wins, collisions and time.
Create once, then start one agent on each 32GB GPU machine:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.sweep \
  --machine "$(hostname -s)" --create lsy_drone_racing/control/rl_race_multi/sweeps/multi_reward.yaml

tmux new -s multi-night 'pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.sweep \
  --machine "$(hostname -s)" --sweep ENTITY/lsy-drone-racing/SWEEP_ID'
```

Use the same sweep ID on every machine; agents stop after the shared 18-trial budget.

[sweeps/league_knob.yaml](sweeps/league_knob.yaml) trains the aggressiveness knob against the mixed
league (PD, solo, IPPO and own history) in plain simulation: 16 runs over the knob's motor and
collision costs, two starting policies and two seeds. Create and join it in the same way.
[sweeps/league_boomer.yaml](sweeps/league_boomer.yaml) (legacy) compared opponent mixes with a few
boomers and more PD opponents: 18 runs over three mixes, two starting policies and three seeds.

## Evaluation and official simulation

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.evaluation \
  --run_dir=RUN --stage=multi --episodes=128 --report_name=holdout

pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.export \
  --run_dir=RUN --stage=multi --destination=RUN/exported
```

Use `--stage=race` for solo evaluation/export. Multi evaluation races against the
recorded pool under full-race rules; `--official=False` selects training rules.
`--opponents=fixed` evaluates only the recorded fixed league for fair comparisons.
Actor bundles for the 2026-12-14 flight test are in `deploy_model/aggressiveness_raw/`:
`poxezooq_s1` (Hermite) and `eiuxelhb_s1` (dynamic), knob LSTMs without residual finetune
(`race_final`). No training outputs are needed to load the portable actor.
`--overwrite=True` replaces only bundle files, preserving archived subfolders.

```bash
pixi run -e gpu python scripts/sim.py --config=level2_LSTM_solo.toml --n_runs=1 --render=True
pixi run -e gpu python scripts/multi_sim.py \
  --config=multi_level2_RL.toml --n_runs=1 --render=True
```

`multi_level2_RL.toml` defaults to `poxezooq_s1` versus `eiuxelhb_s1`.
Change either `[[controller]]` block to select another model:

| Policy | `file` | `model_dir` |
|---|---|---|
| MLP | `rl_race_controller.py` | `deploy_model/aggressiveness_residual_finetune/NAME` or `deploy_model/aggressiveness_raw/NAME` |
| Solo LSTM | `rl_race_multi_controller.py` | `deploy_model/aggressiveness_raw/NAME` |

Paths resolve relative to the selected controller's `rl_race` or `rl_race_multi`
package. Each drone retains its own policy state; Solo exports ignore opponent
features. At 100 Hz, each controller holds its trained 50 Hz action for two calls.
Deployment requires JAX/Flax, without Brax. Observation encoding, recurrent actor
and action conversion share one JIT; memory stays on the compute device between calls.
The TOML copies preserve official physics and randomization; they do not add the
training-only `estimator_mix` wrapper.

## Validation

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train \
  --config_file=lsy_drone_racing/control/rl_race_multi/configs/smoke.yaml \
  --run_name=smoke

SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu MUJOCO_GL=egl pixi run -e gpu-tests pytest -q \
  tests/unit/control/test_rl_race_multi.py \
  tests/unit/control/test_rl_race_multi_sweep.py \
  tests/unit/control/test_rl_race_multi_extensions.py \
  tests/unit/control/test_rl_race_multi_sim_to_real.py \
  tests/unit/control/test_rl_race_multi_performance.py \
  tests/unit/control/test_rl_race_multi_rewards.py \
  tests/integration/test_rl_race_multi.py \
  tests/integration/test_rl_race_multi_aggressiveness.py \
  tests/integration/test_rl_race_multi_extensions.py \
  tests/integration/test_rl_race_multi_sim_to_real.py
```
