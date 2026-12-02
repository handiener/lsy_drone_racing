# Sim-to-real wrapper: LSTM

`realistic_mix` uses one physical reference (`calibrated_v5`) with bounded variation around it. Each training stack owns its implementation and runs independently.

## Model

The actor's action range and linear force-to-command mapping stay unchanged. Firmware allocation/voltage compensation is followed by a physical motor-capacity limit and Crazyflow's rotor dynamics.

| Term | Current distribution or behavior |
| --- | --- |
| Maximum total thrust | Reference 0.65 N at **loaded 3.2 V**, standard deviation 0.015 N, truncated to 0.60–0.70 N |
| Voltage-dependent capacity | Reference + 0.20 N/V × voltage difference; bounded to 0.50–0.70 N during flight |
| Mid-throttle gain | Center 0.94, standard deviation 0.045, bounds 0.85–1.03; separate from capacity |
| Motor response | Original rotor ODE with modest rise/fall variation near its nominal coefficients |
| Execution delay | 18 ms in perturbed episodes, resolved at 500 Hz; zero in nominal episodes |
| Observation | Small rate filtering, observation age, attitude and gyro biases |
| Mechanics | Small COM offsets/drift and turn-dependent bias; inertia variation around nominal |
| Flight disturbances | Small correlated forces, descent/turn-dependent lift loss and rare brief dropouts |

Capacity limits apply per motor, with a common reduction when allocation saturates. They preserve mid-throttle lift and reduce available collective thrust during aggressive attitude commands. Capacity is not a uniform 20% scaling of every action.

`prior.py` groups uncertainty by actuator, battery, mechanics, sensing and disturbances. Parameters are sampled once per episode. Voltage, accumulated load, capacity fade and correlated noise evolve during flight. The discharge and capacity-fade coefficients are fixed at 0.002 V and 0.0004 N per accumulated normalized-load second, respectively; gain is not independently faded again. Nominal physics is preserved exactly apart from the shared training bounds and ground-failure rule.

The supplied eight jump tests support a 0.61–0.66 N full-command plateau and near-simulator motor response. Other uncertainty ranges are engineering assumptions, not identified causes of the real crashes. Battery pack, mass and hardware condition are physical uncertainties; time of day is not an input.

## Training and evaluation

Solo finetuning decreases nominal probability from **50% to 10%** over the first 75% of the budget, then holds 10%. Multi training uses a fixed **10% nominal / 90% perturbed** mixture, independently per drone. Existing episodes retain their sampled physics until reset.

Training samples inward margins of 0–10 cm per X side and 0–8 cm per Y side; Z bounds and gate positions stay unchanged. Evaluation restores official XY bounds. Built-in curriculum/Multi training evaluation uses pure perturbations; nominal evaluation is separately available. Standalone Multi evaluation uses its saved mixture unless overridden with `--sim_to_real_nominal_prob=0`. Ground contact after takeoff ends the episode; post-impact motion is not a calibration target.

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi.train --finetune_source="path/to/raw_run"
```

Defaults retain the source network, rewards and reference path, use seed 22 and 6,144 PPO iterations with the existing batch settings, and export the final actor under the run's `exported/`. Only the current implementation is included. Historical wrapper evaluation requires its Git revision; existing actors remain usable as finetune starting weights.

## Original wrapper

Historical description only; this implementation is no longer included.

The original `estimator_mix` sampled a rotor-dynamics multiplier of 0.75–0.90 and total thrust cap of 0.68–0.74 N per episode. With equal probability, angular-rate observations use either a 20/40/60 ms history delay or a low-pass filter with a 20–60 ms time constant, never both. This is coherent episode uncertainty, not independent white noise at every step.

Its nominal branch uses the original motor coefficient, a 0.8 N cap and no rate delay/filter; nominal probability is read from the saved config (original default 35%). It has no additional execution delay, battery, COM, inertia or wake model. The fixed `reference` preset used multiplier 0.8, cap 0.70 N and rate delay 40 ms.
