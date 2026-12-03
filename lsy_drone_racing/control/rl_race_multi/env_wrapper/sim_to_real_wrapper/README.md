# Sim-to-real wrapper (LSTM)

`realistic_mix` uses one calibrated physical model with episode-level uncertainty. The MLP and LSTM stacks own independent implementations.

| Part | Current model |
| --- | --- |
| Thrust | Firmware voltage compensation and common PWM saturation. The physical motor curve has a small gain variation around 0.97. A measured total-force envelope scales all four forces together when needed. Its reference is 0.66 N at loaded 3.15 V, with slope 0.235 N/V and bounds of 0.50–0.82 N. |
| Battery | Episode-fixed initial voltage and effective resistance, driven by current load and accumulated discharge. The discharge coefficient is 0.003 V per normalized-load second. |
| Motors | Crazyflow's rotor ODE, small motor-to-motor gain differences and modest rise/fall variation. |
| Angular response | Payload mass variation, a roll/pitch effective inertia multiplier centered at 2.0, and the original small COM offsets. The multiplier captures the attitude response observed in SysID. |
| Observations | Separate pose and angular-rate ages. The rate filter is centered at a 75 ms time constant with 12 ms sample age. Command execution uses the configured 18 ms default at 500 Hz in perturbed episodes. |
| Other disturbances | Existing rotor-wake approximation, correlated force noise, and rare brief force drops. |

The full-command SysID burns measured about 0.52–0.77 N across batteries and airframes. Allowing a different response time for each motor did not improve held-out prediction. Inclined starts and measured battery state explain part of the lateral drift; the cf2 low-voltage drift direction remains unresolved.

## Training and evaluation

Solo finetuning decreases nominal probability from **50% to 10%** over the first 75% of the budget, then holds 10%. Multi training uses a fixed **10% nominal / 90% perturbed** mixture, independently per drone. Existing episodes retain their sampled physics until reset.

Training samples inward margins of 0–10 cm per X side and 0–8 cm per Y side. The gate collision bars extend 1.5 cm inward on each edge (`--sim_to_real_gate_margin=0.015`), so a near-frame hit ends the flight before gate credit. This clearance applies throughout sim-to-real training, including nominal-physics episodes. Evaluation restores the official XY bounds and gate geometry. Built-in curriculum/Multi training evaluation uses pure perturbations; nominal evaluation is separately available. Standalone Multi evaluation uses its saved mixture unless overridden with `--sim_to_real_nominal_prob=0`.

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train --finetune_source="path/to/raw_run"
```

Defaults retain the source network, rewards and reference path, use seed 22 and 6,144 PPO iterations with the existing batch settings, and export the final actor under the run's `exported/`. Existing actors remain usable as finetune starting weights. Saved v5 configurations load the current plant. Historical evaluation uses the corresponding Git revision.

## Original wrapper

Historical description only; this implementation is no longer included.

The original `estimator_mix` sampled a rotor-dynamics multiplier of 0.75–0.90 and total thrust cap of 0.68–0.74 N per episode. With equal probability, angular-rate observations use either a 20/40/60 ms history delay or a low-pass filter with a 20–60 ms time constant, never both. This is coherent episode uncertainty, not independent white noise at every step.

Its nominal branch uses the original motor coefficient, a 0.8 N cap and no rate delay/filter; nominal probability is read from the saved config (original default 35%). It has no additional execution delay, battery, COM, inertia or wake model. The fixed `reference` preset used multiplier 0.8, cap 0.70 N and rate delay 40 ms.
