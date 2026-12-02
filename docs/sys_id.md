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
| `prbs` | 6 s PID hold plus a pseudo-random ±0.08 N collective offset that switches every 1-4 steps | Motor dynamics and delay near hover, with a known, broadband input |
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

Set up mocap and the estimator as for the jump test. Place the drone at the start (0.5, -1.0). The
drone needs a free cylinder of about 0.8 m radius from 0.4 m to 1.8 m above the start. Gates and
obstacles need not be tracked. The default sequence takes about 2.5 min of flight plus landing, so
start with a full pack.

```bash
pixi shell -e deploy
python scripts/deploy.py --config=sysid.toml --record=True --onboard_log=True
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

## Parameters

All in `DEFAULTS` of `sysid_controller.py`; `config/sysid.toml` repeats the important ones. Unknown
keys in `[sysid]` are rejected. The controller checks that up-steps start above `min_z + 0.1`,
down-steps below `max_z - 0.1`, and that `max_z` stays 0.2 m under the arena ceiling.
