# Sys-id flight: thrust curve, motor dynamics, torque authority, drag

A scripted flight (no learned policy, attitude interface at 50 Hz) that flies a fixed set of
maneuvers. Each one excites one part of the dynamics the simulator needs to get right. It
extends the [jump test](jump_test.md), which only measured full thrust. The jump test showed that the
real drone tops out at about 0.65 N of the commanded 0.8 N and drops with the battery. It had few
samples below full thrust, nothing on torque authority at the limit, and nothing on horizontal drag.

| File | Purpose |
| --- | --- |
| `lsy_drone_racing/control/sysid_controller.py` | The controller; all parameters and defaults in `DEFAULTS` |
| `config/sysid.toml` | Arena, drone and track of `jump_test.toml`, plus a `[sysid]` table |
| `scripts/sim_sysid.py` | Flies the sequence in the simulator and prints a table per maneuver |

## Sequence

Takeoff to `hover_height` (1.0 m above the start), 3 s hover (PID hover thrust), then
`n_cycles` (2) cycles of the maneuvers in `sequence`. Before each maneuver the PID moves the drone
to that maneuver's start point in 1.5 s and holds it for 1.5 s. The hover thrust is re-measured in
every hold. After the last maneuver the drone drifts towards the arena centre. The controller then
reports finished, and the environment flies its return-to-start and landing, as after the jump test.

| Maneuver | What it does | What it identifies |
| --- | --- | --- |
| `staircase` | One open-loop level burn per collective in `step_levels` (0.30-0.80 N), up to 0.8 s. Climbing burns start 0.3 m below hover, sinking burns 0.3 m above. A burn ends after 0.4 m, or at 1.8 m/s up / 1.2 m/s down. The order is shuffled per cycle | Thrust vs. command over the whole range (the jump test only had full thrust), and its battery dependence. Rise and fall at every level |
| `prbs` | 6 s PID hold plus a pseudo-random ±0.08 N collective offset that switches every 1-4 steps | Motor dynamics and lag near hover, with a known, broadband input (see [Lag estimation](#lag-estimation-when-it-happens-and-what-it-changes)) |
| `doublets` | Open-loop +A, −A, 0 (0.2 s each), roll and pitch at 10/20/30°, collective = hover / cos A; yaw ±45° | Attitude response and torque around hover; the onboard attitude loop |
| `sat_doublets` | Level burn at 0.72 N for 0.1 s, then a 20° roll or pitch doublet at that collective (0.12 s each) | Torque authority while the motors saturate: the firmware takes the excess off all motors, which the sim does not do |
| `dash` (off by default) | PID-tracked straight lines between `dash_a` and `dash_b` at 1/2/3 m/s (trapezoid, 3 m/s²), alternating direction | Horizontal drag (tilt needed to hold speed) |

Open-loop phases stop early (and the PID takes over) when the drone leaves the box `min_z` 0.45 m
to `max_z` 1.7 m, within `max_xy_dev` 0.7 m of the hover point. A climbing maneuver ends with a
level brake at 0.2 N until the climb rate falls below 0.2 m/s.

Every control step records `phase`, `maneuver` (a label like `c1 step 0.58 N`), `maneuver_index`,
`commanded_thrust` and `hover_thrust`, so the analysis can cut the recording into maneuvers. The
recording's metadata lists all maneuver labels in flight order.

## 1. Check in simulation

```bash
pixi run python scripts/sim_sysid.py               # clean sim (no disturbance, no randomization)
pixi run python scripts/sim_sysid.py --cap=0.65    # each motor capped at 0.65/4 N, as fitted to the 1 Dec flights
pixi run python scripts/sim_sysid.py --clean=False # the config's disturbances and randomizations
```

It prints duration, height range, vertical speed, tilt and drift for every maneuver, and checks
that the flight finishes. With the defaults (2 cycles, 36 maneuvers) all three variants finish
after about 153 s at 0.70-1.58 m, with at most 24° tilt and 0.37 m from the hover point.
`scripts/sim.py --config=sysid.toml` also works, but the registered environment stops after 30 s.

## 2. Fly it

Set up mocap and the estimator as for the jump test. Place the drone at the start (0, 0). The
drone needs a free cylinder of about 0.8 m radius from 0.4 m to 1.8 m above the start. Gates and
obstacles need not be tracked. The default sequence takes about 2.5 min of flight plus landing, so
start with a full pack.

```bash
pixi shell -e deploy
python scripts/deploy.py --config=sysid.toml --log
# short flight for a fresh pack, named so the flight-logs tools can parse it:
python scripts/deploy.py --config=sysid_fresh.toml --log sysid_1_cf2_medium_batt_1
```

**Ctrl+C** stops the motors immediately. A first flight with `n_cycles = 1` and
`sequence = ["staircase"]` checks the open-loop burns on the real drone. Watch the climbing
burns: the real drone climbs more slowly, so they run longer (up to `step_max_s`), but they still
end at 0.4 m or 1.8 m/s.

**`dash`:** before adding it to `sequence`, check that the straight line between `dash_a` and
`dash_b` (at the hover height) is free. The default line, (−0.5, 0) to (1.5, 0) at 1.05 m, passes
0.45 m from the obstacle at (1.0, 0.45) and ends 0.5 m before the gate at (2.0, 0). The settle
moves to and from the line are straight PID moves as well. At 3 m/s² the 2 m default line allows at most
2.4 m/s; the 3 m/s dash is flown at that speed. In the simulator the dashes stay within 0.1 m of
the line height and tilt up to 28°.

## 3. Plan for the identification

1. **Packs:** fly the same sequence on a fresh, a half and an almost empty pack (or keep flying
   cycles on one pack: `n_cycles = 4` lasts about 5 min). The staircase order is shuffled per
   cycle, so the voltage sweeps through all levels.
2. **Drones and packs:** repeat on a second drone and with 2-3 packs. The spread between them is
   the randomization range for training.
3. **Fit:** thrust as a function of motor PWM and battery voltage from the staircase plateaus. Use
   the onboard accelerometer and motor PWMs, which share the firmware clock, plus a body-z drag term.
   Motor time constants and delay from `prbs`. Torque authority and mixer behaviour from the
   doublets (angular acceleration from the gyro times inertia, against the motor PWMs). Horizontal
   drag from `dash`.

The logged accelerometer is low-pass filtered in the firmware (30 Hz, ~8 ms delay). Filter the
model the same way before comparing timing.

## Lag estimation: when it happens and what it changes

**When:** the controller does not estimate any lag in flight. It only plays inputs with known
times. The lags are estimated afterwards, from the recording and the onboard log
(both written by `--log`), by an analysis script that still has to be written. Four lags are measured
separately, each with its own maneuvers:

| Lag | From → to | Estimated from | Clock | 1 Dec estimate |
| --- | --- | --- | --- | --- |
| Radio + firmware | host command sent → onboard `ctrlMel.cmd_thrust` | all maneuvers, best `prbs` (many edges): fit the time shift between the two signals | host vs. onboard: needs the per-window clock offset¹ | 0–5 ms |
| Motor + propeller | onboard thrust command / motor PWM → onboard accelerometer | `staircase` edges (step response at every thrust level, rise and fall) and `prbs` (fit time constant + pure delay) | onboard only | 63 % at ~45 ms, same as crazyflow |
| Attitude loop | host roll/pitch/yaw command → onboard `stabilizer.*` attitude | `doublets`, `sat_doublets` | host vs. onboard¹ | not measured yet |
| Mocap age | real motion → pose at the host | any rotation, best `doublets`: mocap body rates vs. onboard gyro | host vs. onboard¹ | ~5–10 ms |

¹ `flightlog.load_run` still maps the onboard log with one offset per flight, which drifted by up to
25 ms on 1 Dec. It must use an offset re-estimated in windows of a few seconds before these lags
are fitted. Onboard-only lags (motor + propeller) do not need it. Timing on the accelerometer
must include its 30 Hz firmware filter (~8 ms).

**What it changes in the future:**

- **Training simulator, pure delay.** Radio + firmware + mocap age is the delay the simulator
  does not have: on 1 Dec about 5–15 ms, under one 20 ms control step. The measured value (and its
  spread across drones and packs) sets the randomization range of an action or observation delay
  in training. At 500 Hz physics, the delay can be applied in 2 ms sub-steps, not just whole 20 ms
  control steps.
- **Training simulator, motor model.** If the motor + propeller response matches crazyflow's
  spin-up and spin-down (`rotor_dyn_coef`) at every thrust level, as at full thrust on 1 Dec, the
  rotor model stays. If not, those coefficients are refitted from the staircase edges.
- **Training simulator, attitude loop.** If the onboard attitude follows commands more slowly than
  the simulated attitude controller, the simulator's attitude gains are tuned to match the doublets.
- **Residual thrust model.** The thrust model is fitted on quasi-steady data (the staircase
  plateaus) with the command and acceleration taken from the same (onboard) clock. With the
  measured motor lag, the samples right after a command change can either be dropped or modelled.
  Otherwise lag shows up as a fake thrust error.
- **Flight-log tools.** The model curves on the acceleration pages already include the
  accelerometer filter. Once the clock offset is windowed, host commands and onboard data line up
  to within a few ms on all report pages.

## Parameters

All in `DEFAULTS` of `sysid_controller.py`; `config/sysid.toml` repeats the important ones. Unknown
keys in `[sysid]` are rejected. The controller checks that up-steps start above `min_z + 0.1`,
down-steps below `max_z - 0.1`, and that `max_z` stays 0.2 m under the arena ceiling.
