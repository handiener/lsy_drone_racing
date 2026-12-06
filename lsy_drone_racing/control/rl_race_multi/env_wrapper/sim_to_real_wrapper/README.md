# Sim-to-real wrapper (LSTM)

`realistic_mix` uses the `calibrated_v7` physical-output model. The MLP and LSTM stacks own independent implementations.

| Part | Current model |
| --- | --- |
| Firmware commands | Fixed brushless inverse curve, battery compensation and common PWM saturation. Compensation uses filtered battery voltage. |
| Physical thrust | Final PWM times raw battery voltage enters a monotone measured voltage-to-thrust curve. CF2 defines the center. Whole-flight bootstrap curves provide correlated episode uncertainty, followed by small per-motor gain differences. |
| Maximum output | The fitted forward curve determines the output. The former `gamma`, common `gain`, `collective_reference` and voltage-dependent total-force cap are removed. A compensated full command gives about 0.689 N at the center, including when battery voltage is 4 V. |
| Battery | Joint voltage-intercept, load-sag and discharge profiles from measured step windows, with a paired initial compensation-filter voltage. Raw voltage resets to the sampled V0; there is no separate initial raw-voltage parameter. Raw loaded voltage and the firmware's approximately 100 ms voltage filter evolve separately. |
| Motors | Crazyflow's original rotor ODE and existing rise/fall uncertainty. |
| Angular actuation | Episode-fixed roll/pitch/yaw motor-moment gains centered at 0.80/0.70/0.90, plus small bounded correlated body-frame torque noise. Gain acts on actual-RPM motor moments; total thrust and inertia are preserved. Nominal episodes use gain 1 and zero extra noise. |
| Inertia | All three multipliers are centered on 1.0 times Crazyflow defaults, with a truncated-normal standard deviation of 0.05 and bounds 0.90–1.10. This is placement uncertainty, not a fitted angular-response correction. |
| Observations | Existing separate pose/rate ages, rate filtering and command execution delay. |
| Other physics | Existing mass/inertia, COM, correlated disturbances and wake approximations. |

`calibration.py` stores the measured curve and joint battery profiles used by training. Fits and plots are reproducible with `runs/sim_to_real/calibrated_v7/fit_motor_curve.py` and `battery_fit.py`. The CF2 fit uses six independent flights across the December 1 jumps and December 3 HTML SysID. CF1 provides a separate validation comparison. Fitting uses final recorded PWM and raw voltage, and corrects the former 49.5 g large-pack assumption to the HTML's measured 44.185 g.

The center predicts about 0.689 N at the firmware's 3.1257 V full-command motor voltage. Whole-flight bootstrap examples span about 0.681–0.703 N there. The low-voltage region below 1.5 V is anchored to the reference because it lacks direct measurements. Beyond the measured domain, predictions remain extrapolations. This calibration alone does not establish a cause for any real crash.

The 67-record angular-response audit is in `runs/sim_to_real/calibrated_v7/angular_report.md`. The previous 2× roll/pitch inertia was an unseparated response correction. Restoring the default inertia center does not establish improved angular prediction: significant residuals remain. Tested passive angular damping and fixed COM corrections did not provide reliable roll/pitch holdout gains. A separate bounded empirical motor-moment randomization now covers response uncertainty; its implementation and paired replays are in `runs/sim_to_real/calibrated_v7/TORQUE_RESPONSE.md`. It is not an identified aerodynamic model, and early D3 C-to-D ground failure is still not reproduced.

## Training and evaluation

Solo finetuning decreases nominal probability from **50% to 10%** over the first 75% of the budget, then holds 10%. Multi training uses a fixed **10% nominal / 90% perturbed** mixture, independently per drone. Existing episodes retain their sampled physics until reset.

Training samples inward margins of 0–10 cm per X side and 0–8 cm per Y side. The gate collision bars extend 1.5 cm inward on each edge (`--sim_to_real_gate_margin=0.015`), so a near-frame hit ends the flight before gate credit. This clearance applies throughout sim-to-real training, including nominal-physics episodes. Evaluation restores the official XY bounds and gate geometry. Built-in curriculum/Multi training evaluation uses pure perturbations; nominal evaluation is separately available. Standalone Multi evaluation uses its saved mixture unless overridden with `--sim_to_real_nominal_prob=0`.

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train --finetune_source="path/to/raw_run"
```

Defaults retain the source network, rewards and reference path, use seed 22 and 6,144 PPO iterations with the existing batch settings, and export the final actor under the run's `exported/`. Existing actors remain usable as finetune starting weights. Saved v5/v6 configurations load the current plant. Historical evaluation uses the corresponding Git revision.

## Original wrapper

Historical description only; this implementation is no longer included.

The original `estimator_mix` sampled a rotor-dynamics multiplier of 0.75–0.90 and total thrust cap of 0.68–0.74 N per episode. With equal probability, angular-rate observations use either a 20/40/60 ms history delay or a low-pass filter with a 20–60 ms time constant, never both. This is coherent episode uncertainty, not independent white noise at every step.

Its nominal branch uses the original motor coefficient, a 0.8 N cap and no rate delay/filter; nominal probability is read from the saved config (original default 35%). It has no additional execution delay, battery, COM, inertia or wake model. The fixed `reference` preset used multiplier 0.8, cap 0.70 N and rate delay 40 ms.
