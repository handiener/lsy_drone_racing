# Sim-to-real wrapper: Solo LSTM

Independent implementation for `rl_race_multi`: it does not import the sibling training stack. Both stacks use matching physics and priors, with different batch layouts and default execution delays.

## Usage

```python
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import SimToRealConfig

training = SimToRealConfig("realistic_mix", nominal_prob=0.5)
evaluation = training.for_evaluation()       # Original XY bounds; same physics mixture.
nominal = training.for_evaluation("none")    # Clean physics; retain ground-failure rules.
```

Control runs at 50 Hz and physics at 500 Hz. Actor inputs, action limits, source rewards and gate geometry are preserved. Episode parameters are fixed until reset; battery, disturbances and observation history evolve during flight.

## Components

| File | Responsibility |
|---|---|
| `config.py` | Configuration, checkpoint compatibility, evaluation bounds |
| `wrapper.py` | Episode sampling, observation history and masked resets |
| `actuator.py` | Nonlinear voltage/PWM/thrust mapping, common-mode motor limiting and idle PWM |
| `plant.py` | Battery load/sag, separate motor rise/fall response, COM/inertia, sensor errors, delays, disturbances and ground/boundary guards |
| `prior.py` | Fifteen joint hardware hypotheses, with 38 parameter dimensions and small local perturbations |

Recommended sampling: **50% nominal physics, 35% joint AB prior, 15% broad perturbations**. The joint prior is shared across policies; it never uses policy names, gate indices or future log samples to trigger failures. Nominal physics still obeys the training boundary and ground rules.

The model combines nonlinear thrust and motor differences; fixed, noisy and turn-dependent COM offsets; positive-definite inertia variation; angular-rate filtering, observation age and attitude/gyro biases; cumulative thrust decay and brief stochastic losses. Default command-execution delay is **18 ms** in perturbed episodes and zero in nominal episodes. LSTM memory still advances at 50 Hz.

The aerodynamic proxy reduces body-axis thrust according to descent, horizontal speed, angular rate and collective thrust:

```text
flow = max(-vz, 0) / (1 + horizontal_speed)
turn = clip(norm(omega) / 10, 0, 1)
loss_target = clip(k * (0.6*flow + 0.4*turn) * clip(T/0.6, 0, 1.5), 0, 0.20)
```

Loss is smoothed with a 100 ms time constant. Velocities use m/s, angular rates rad/s and thrust N. This is a handcrafted stress hypothesis, not an identified wake/VRS model; it does not resolve rotor flow or differential aerodynamic torque.

## Training boundary and evaluation

Training independently samples a symmetric inward margin per axis: **X 0–0.10 m, Y 0–0.08 m per side**. It remains fixed throughout the episode, including nominal-physics episodes. Configure the maxima with `sim_to_real_boundary_margin_x/y`; zero disables an axis. Z bounds and gate positions remain unchanged.

**Every evaluation uses the original XY boundary**, including intermediate, final, perturbed and nominal evaluations. Custom evaluation code must call `for_evaluation()`. Once the drone has risen above 0.25 m, ground contact or center height at/below 0.07 m ends the episode as a crash, including nominal episodes. This prevents learning recovery from the stock simulator's floor clipping.

## Evidence and limits

Historical reproduction used unchanged deployed actors in closed loop, stopped at the first failure; post-impact behavior was excluded. Seven AB records were tested with two new seeds, 256 episodes per record/seed, using the full 50/50 mixture and original bounds. An onset match requires the same first event and stage, position error <=0.45 m, height error <=0.25 m, time error <=max(0.3 s, 20%), and compatible tilt/inversion.

- **H2 lower-gate ground crashes:** 21–27% onset matching across two records and two seeds.
- **H3 lower-gate descent ending at the X boundary:** 8–11%. These are boundary-event matches, not ground-crash matches.
- **LSTM first-gate contact:** two representative records matched in 89/256 and 48/256 episodes; this does not establish coverage of all seven LSTM records.

Paired seed-47 ablation, 256 episodes per record:

| Model | H2 onset matches (joint branch) | H3 onset matches |
|---|---:|---:|
| Complete | 70 (9) | 22 |
| Remove COM terms | 65 (4) | 5 |
| Nominal inertia | 69 (8) | 13 |
| Nominal motor response | 61 (0) | 0 |

H2 includes 61 nominal matches; an independent 128/128 standard-environment check exposed floor contact followed by simulated recovery. The ablation supports combined coverage, not unique identification of hardware causes.

**D4 remains unresolved:** neither its C-to-D overshoot/ground crash nor its later lower-frame contact has a strict match. Real C-exit speeds were 3.4–4.9 m/s versus 0.7–1.3 m/s for D2. Early failures also reduce exposure: only 32–37/85 joint-prior episodes reached C-to-D before any failure. Sensor/actuator effects are confounded; COM, wake and dropout terms remain hypotheses. Improved real performance after finetuning has not yet been demonstrated.

## Compatibility and local artifacts

The original `reference` and `estimator_mix` presets remain for compatibility. The latter used motor-response scaling, a thrust cap, and either rate delay or filtering; it did not include the combined plant model. Old unversioned `realistic_mix` records retain `broad_v3`; new runs save `ab_joint_v4`. Finetuning defaults to the recommended profile; ordinary training defaults remain unchanged.

Figures remain local under ignored `runs/sim_to_real/`: [AB comparison](../../../../../runs/sim_to_real/v4_ab/AB_sim_real_overlay.png), [real-flight gallery](../../../../../runs/sim_to_real/real_failure_gallery/real_failure_gallery.pdf), [D4 trajectories](../../../../../runs/sim_to_real/real_failure_gallery/D4_all_five.png). Analysis scripts/rollouts and old solo deployment exports were removed; raw checkpoints, real logs and separate multi-racing exports were preserved. New actors are exported into each new run's `exported/`; default solo deployment currently has no selected weights.

Validation after restructuring: 66 unit tests, two integration tests, and standalone reset/step with sibling-stack imports blocked. The finetuning defaults and overrides also passed 47 focused tests; source-only configuration resolution was checked for all 14 raw candidates without starting training. The full historical sweep cannot be rerun from figures alone.

## Finetuning

Start from raw checkpoints and preserve each candidate's network, rewards, reference path and batch/sequence configuration. Planned budgets are 1.5x the previous runs: **6,144 PPO iterations / 98,304 optimizer updates; transition counts depend on the inherited sequence length**. Final evaluation uses 1,024 episodes per seed across three seeds. Candidate-specific launch commands are supplied separately in the conversation; no production training was started.

The finetuning entry supplies the common defaults: `realistic_mix`, `ab_joint_v4`, 50% nominal physics, 18 ms execution delay, X/Y training margins of 0.10/0.08 m, seed 22, and GPU execution. Learning rates are 1e-4/2e-5, with five warmup iterations and decay to 0.5. Pass only the raw run directory; its final stage is selected automatically. Output names default to `<source_run>_stronger_s22`. All CLI overrides remain available.

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train \
  --finetune_source="path/to/raw_run"
```

Output root: `outputs/best_candidates_stronger_sim_to_real/stronger sim to real finetune`.
