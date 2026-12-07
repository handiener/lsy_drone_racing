# Sim-to-real wrapper: Solo LSTM

`realistic_mix` adds hardware and sensing variation to drone-racing simulation. This implementation runs independently of the other training stack.

## What it models

- Battery sag, nonlinear thrust, motor differences, gradual thrust loss and brief dropouts.
- Separate motor rise/fall response, inertia variation and fixed or changing center-of-mass offsets.
- Observation delay, angular-rate filtering and small attitude/gyro biases.
- Smooth thrust loss during descent and fast rotation, plus small correlated disturbances.

Solo finetuning starts with 50% nominal physics. This decreases linearly to 25% over the first 75% of the budget; the last 25% stays at 25% nominal / 75% perturbed. Perturbed episodes sample 70% joint hardware hypotheses and 30% broad randomization (`ab_joint_v4`). New episodes use the current ratio; existing episodes finish with their sampled physics. Parameters are sampled per episode; disturbances evolve during flight. Perturbed episodes use an **18 ms execution delay**; nominal episodes use zero.

## Training and evaluation

**Training:** each episode samples an inward margin of 0–10 cm per X side and 0–8 cm per Y side. Margins stay fixed for the episode; Z bounds and gate positions stay unchanged.

**Evaluation:** all built-in evaluation modes restore the original XY bounds. A curriculum-trained model defaults to pure-perturbation evaluation; nominal evaluation remains separately available. For custom evaluation, use `config.for_evaluation()`; use `config.for_evaluation("none")` for nominal physics. Ground contact after takeoff still counts as a crash in both training and evaluation.

Multi-racing training uses a fixed 25% nominal / 75% perturbed mixture from the start, sampled independently for both drones. Training evaluation uses pure perturbations; standalone Multi evaluation uses the saved mixture unless overridden with `--sim_to_real_nominal_prob=0`.

## Finetune

Run from the repository root:

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train \
  --finetune_source="path/to/raw_run"
```

Defaults select the final wrapper, GPU, seed 22 and 6,144 PPO iterations with the original batch and sequence settings. The source model's network, rewards and reference path are retained. Output directories are selected automatically; actors are saved under each run's `exported/`. CLI flags can override the defaults.

## Ablation findings

Paired comparisons used the same seed and 256 episodes per policy:

- Removing COM offsets/noise reduced H3 onset matches from 22 to 5; nominal inertia reduced them to 13, and nominal motor response to 0. Their combination therefore matters for simulated failure coverage.
- H2 matched in 70 episodes, including 61 nominal-physics episodes. Its ground-crash reproduction also exposes the stock floor-recovery loophole, rather than proving a hardware mismatch alone.
- These tests support retaining multiple mechanisms together. Battery, wake and dropout effects were not individually established as real-world causes; D4 remains unresolved.

## Notes

The new model reproduces some lower-gate failures, but D4's C-to-D crash remains unresolved. Aerodynamic and center-of-mass terms are stress hypotheses, not uniquely identified hardware effects.

## Previous wrapper

The original `estimator_mix` remains available for old checkpoints. It sampled the following per episode and held them fixed until reset:

| Term | Perturbed episodes |
| --- | --- |
| Motor dynamics | Original rotor-dynamics coefficient multiplied by 0.75–0.90 |
| Thrust limit | Total maximum thrust 0.68–0.74 N, divided equally among four motors |
| Angular-rate observation | Equal chance of a 20/40/60 ms delay or a low-pass filter with a 20–60 ms time constant; these were not stacked |

Nominal episodes used the original motor coefficient, a 0.8 N cap and no angular-rate delay/filter. Their probability came from the saved config (default 35%). This was episode-level randomization, not independent Gaussian noise added every step; the delayed/filtered rate changed the policy observation, not the true angular velocity. Legacy profiles did not add command inference delay, battery, COM, inertia or wake effects. The fixed `reference` preset instead used coefficient ×0.8, a 0.70 N cap and a 40 ms rate delay.
