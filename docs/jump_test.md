# Jump test: maximum upward acceleration

A scripted flight (no learned policy) measures how fast the real drone can accelerate
upwards at full collective thrust:

1. **takeoff**: PID climb to `hover_height` (0.5 m) above the start position over 3 s
2. **hover**: 2.5 s PID hold
3. **burn**: level attitude, full thrust (PWM 65535) for `burn_s` (0.3 s)
4. **brake**: level attitude, 0.2 N, until the drone stops climbing (or reaches 1.5 m)
5. **recover**: PID hold at the highest point (at most 1.4 m) for 2.5 s
6. **drift**: 1.5 s slow move towards the arena centre. Then the controller reports finished,
   and the environment's usual return-to-start and landing take over.

With `n_jumps > 1` the drone descends back to the hover height after step 5 and repeats steps 2-5.

Files:

| File | Purpose |
| --- | --- |
| `lsy_drone_racing/control/jump_controller.py` | The controller (attitude interface, 50 Hz) |
| `config/jump_test.toml` | Arena, drone and track of `real_track.toml`, plus a `[jump]` table with all parameters |
| `scripts/analyze_jump.py` | Measures the acceleration from a recording, or simulates a jump first |

## Why a script and not a learned policy

The fastest climb is already known: stay level, apply full thrust, then brake. A script runs
exactly that, with known on/off times and the same timing on every flight. The quantity to
measure is the drone's (and the battery's) limit, not something a policy can learn in simulation.

## What it tells you

In the firmware, a full PWM command should give 4 × 0.2 N = 0.8 N, independent of the battery.
From the hover PWM, a linear thrust model predicts the full-thrust acceleration as
`g (65535 / hover PWM - 1)`. The jump measures it directly. If the measurement falls short of
the prediction, full PWM does not deliver full thrust under load (battery sag, current limit,
motor saturation). Repeat the test at different battery voltages to get the limit as a function of
the rest voltage.

Results of 2026-12-01 (two packs, rest 4.04 / 4.10 V): 5.5 / 5.0 m/s², thrust-to-weight
1.56 / 1.51, 0.94 x the hover prediction.

Reference values: the nominal model (0.8 N, 43.4 g) gives 8.6 m/s². The simulator measures
about 7.4-7.7 m/s² with this script: its motors need about 0.15 s to spin up, and drag grows
with speed. Earlier flights showed the real drone 2-12 % weaker than the simulator.

## 1. Check in simulation

```bash
pixi run python scripts/sim.py --config=jump_test.toml --render=True
pixi run python scripts/analyze_jump.py --sim=True --clean=True   # writes runs/jump_sim/
```

`--clean=True` switches off the config's random disturbance force (up to 0.1 N) and
mass randomization, so the result can be compared with the nominal model. The controller also
logs each phase and a rough acceleration from the estimator velocity.

## 2. Fly it

Set up mocap and estimator as in [Deployment](challenge/deployment.md). Check the drone `id`
and `channel` in `[[deploy.drones]]` of `config/jump_test.toml` (defaults: drone 2, channel 80).
Place the drone at the start position of the config (0.5, -1.0). Gates and obstacles need not be
set up: `check_race_track` and `real_track_objects` are off. Above the start there must be about
1.5 m of free space; nothing may be within 1 m of the start, because the drift moves the drone
towards the arena centre before the environment's return-to-start flight.

Always record the flight and the onboard log:

```bash
pixi shell -e deploy
python scripts/deploy.py --config=jump_test.toml --record=True --onboard_log=True
```

The recording goes to `runs/deploy_<UTC timestamp>/`. **Ctrl+C** stops the motors immediately
(emergency stop), as with any deployment.

After the controller finishes, the environment flies its usual return-to-start: 1 m along the
current velocity at the height of the highest gate + 0.51 m (1.91 m on this track), back above
the start, and down.

### Suggested first flights

1. `burn_s = 0.15`: a short hop to check the sequence on the real drone (the burn ends while the
   motors are still spinning up, so the acceleration number is not meaningful yet).
2. `burn_s = 0.3` (default): the measurement. In the clean simulation the drone reaches 1.9 m/s and
   a highest point of about 1.25 m.
3. Optionally `n_jumps = 2` or `3` for several measurements per pack, or a fresh and an almost
   empty pack.

If the log says the brake ended at `brake_max_z` (the drone was still climbing at 1.5 m), shorten
`burn_s`. The burn also ends early if the drone rises more than `burn_max_rise` (0.5 m) or
exceeds `burn_max_vz` (2.8 m/s).

## 3. Analyse

```bash
pixi run python scripts/analyze_jump.py runs/deploy_<stamp>
```

For each jump:

| Output | Meaning |
| --- | --- |
| `ACC` | **Main result**: the IMU value if there is an onboard log, else the mocap fit |
| `IMU` | Median of (acc.z - 1) g from the onboard accelerometer over the last `--plateau_s=0.1` s of the burn (after spin-up) |
| `mocap` | Quadratic fit of the mocap height over the burn without the first `--skip_s=0.12` s. The poses reach the host at only ~30 Hz, so this rests on 4-6 points: a rough check only |
| `estimator` | Linear fit of the estimator's vertical velocity (50 Hz, filtered) |
| `peak speed IMU / mocap` | Integrated accelerometer vs. mocap; agreement confirms the IMU scale independent of timing |
| `hover prediction` | `g (65535 / hover command - 1)` from the commanded collective PWM: what the firmware's linear thrust command promises at full command |
| `T/W`, `x hover prediction` | Measured thrust-to-weight, and its ratio to that prediction |
| PWM, battery | Commanded hover PWM; motor PWM (after battery compensation) and battery voltage in hover and burn; rest voltage before arming |

It writes `jump_analysis.json` and `jump_analysis.png` (height, velocity, accelerometer and
motor PWM, with the burn shaded) into the run directory. In the plot, check that the motors
reach 65535 and that the acceleration levels off before the burn ends; if it does not, use a
longer burn or a larger `--skip_s`.

## Parameters (`[jump]` in `config/jump_test.toml`)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `hover_height` | 0.5 | m above the start |
| `takeoff_s`, `hover_s` | 3.0, 2.5 | Takeoff and hover durations, s |
| `burn_thrust_fraction` | 1.0 | Fraction of the maximum collective thrust (0.8 N) |
| `burn_s` | 0.3 | Burn duration, s (rounded to 50 Hz steps) |
| `burn_max_rise`, `burn_max_vz` | 0.5, 2.8 | End the burn early above this rise (m) or speed (m/s) |
| `brake_thrust` | 0.2 | Collective thrust while braking, N |
| `brake_end_vz`, `brake_max_z` | 0.2, 1.5 | Brake ends below this climb rate (m/s) or above this height (m) |
| `hold_max_z` | 1.4 | Highest PID hold height after the brake, m |
| `recover_s`, `rehover_s` | 2.5, 3.0 | Hold after the jump; descent between jumps, s |
| `n_jumps` | 1 | Jumps per flight |
| `drift_speed`, `drift_s` | 0.25, 1.5 | Move towards the arena centre before handing over |
