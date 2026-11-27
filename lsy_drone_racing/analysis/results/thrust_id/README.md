# Thrust identification from the 24 Nov flight logs

Data: 33 flights with onboard logs (`flight-logs` branch, `runs/2026-11-24/`), single-drone
track (20 flights) and new track (13 flights). All flown by the same drone, a Crazyflie 2.1
Brushless (id 2). Reproduce with:

```bash
SCIPY_ARRAY_API=1 pixi run -e gpu python -m lsy_drone_racing.analysis.thrust_id \
    --runs_dir=../lsy_flight_logs/runs
```

Numbers below are from [`thrust_curve.json`](thrust_curve.json). Thrust is given as
**specific thrust** `a_z = T / m` in g. That is what the onboard accelerometer measures, it
needs no mass, and it is what the policy feels. In the sim, full command gives
0.8 N / 43.4 g = **1.88 g**.

![thrust identification](thrust_curve.png)

## 1. What the firmware does (from source, verified against the logs)

Source: bitcraze/crazyflie-firmware, master, read 2026-11-27. Re-implemented in
[`analysis/firmware.py`](../../firmware.py). In attitude mode, the collective PWM we send
(`ctrlMel.cmd_thrust`, identical to the host command, median ratio 0.999) goes through:

1. **Mixing** (`powerDistributionLegacy`): motor = thrust ± roll/2 ± pitch/2 ± yaw, with the
   Mellinger attitude torques.
2. **Battery compensation** (`motorsCompensateBatteryVoltage`, on by default for CF21BL):
   inverts the firmware's cubic motor model `T(V_motor)` so that each motor delivers
   **`command / 65535 × 0.2 N`, independent of the battery**. The supply voltage is
   low-pass filtered (about 100 ms, starting at 4.2 V after boot).
3. **Cap** (`powerDistributionCap`): if the highest motor exceeds 65535, the excess is
   subtracted from **all four** motors. Attitude differences are kept and collective thrust
   is lost. After that, every motor gets at least 7000 (idle).

Replaying this chain from the logged controller outputs reproduces the logged motor PWM:

| | median abs. error | p90 | p99 |
|---|---|---|---|
| replay | 0.05 % | 2.5 % | 12 % |

The tail most likely comes from the different log blocks arriving at slightly different
times. **The cap was active in 17 % of in-flight samples.**

So by design the firmware already makes thrust **linear in the command and
battery-independent, with 0.8 N at full command, which is exactly the sim's assumption.** The
battery limits a motor only when the supply voltage under load drops below about 3.1 V:
0.197 N at 3.1 V, 0.186 N at 3.0 V, 0.175 N at 2.9 V. Under full load the battery sags
by 0.71 V (p10–p90: 0.64–0.87 V), so this happens at a rest voltage below about 3.8 V
when the drone is at full throttle.

**Differences between the sim and the real firmware:**
- The sim's Mellinger clips each motor separately (`crazyflow/control/mellinger/control.py:413`)
  and so loses attitude torque. The firmware caps collectively and keeps it.
- The sim has no battery limit.

## 2. How much the real drone delivers relative to the firmware's model

**Model:** per motor, the firmware's model thrust at the logged PWM and the actual battery
voltage is `T_fw = T(u × V)`. The real thrust is `gain × 0.2 N × (T_fw / 0.2 N)^p`, passed
through a first-order lag, summed over motors and divided by the sim mass. On top come an
inflow term (`d × climb speed along the body axis`) and a translational-lift term
(`e × speed across the body axis`). Fitted by least squares against `acc.z`.

| | gain | p | inflow d [g/(m/s)] | lift e [g/(m/s)] | RMS | hover cmd model / measured |
|---|---|---|---|---|---|---|
| single track (20 flights) | 0.88 | 0.98 | −0.071 | +0.026 | 0.054 g | 39.1k / 39.2k (−0.2 %) |
| new track (13 flights) | 0.90 | 0.82 | −0.058 | +0.025 | 0.085 g | 34.3k / 35.6k (−3.6 %) |
| all | 0.87 | 0.91 | −0.061 | +0.030 | 0.072 g (hold-out 0.075 g) | — |

The sim hovers at 34.9k.

- **The real drone gives about 88–90 % of the thrust the firmware assumes, at high
  command.** At full command and before any cap, that is 1.66–1.70 g instead of 1.88 g.
- `gain` combines **real mass and propeller efficiency**, and the logs cannot separate them.
  If the firmware's motor model were exact, the single-track session would imply a real mass
  of about 48 g (sim: 43.4 g).
- **The two sessions differ:** the new-track session is relatively stronger at low command
  (p = 0.82). A different battery pack is a plausible cause. **Weigh the drone with each
  battery on Tuesday.**
- The lag scan is best at 60 ms (RMS 0.092 / 0.075 / 0.072 / 0.076 g at
  20 / 40 / 60 / 80 ms). This includes the accelerometer's onboard filter, so compare it with
  the sim's rotor dynamics before adding it.

### Method in short
1. **Alignment:** the three onboard log blocks are interpolated onto the `acc.z` timestamps.
   Onboard time is mapped to host time with the fastest-arriving packets. Mocap
   position/velocity comes from the host recording (50 Hz).
2. **Selection:** in the air (mocap z > 0.15 m) during the race, no contact (sideways
   accelerometer < 1 g), all motors above 15 %.
3. **Body axis:** from the onboard attitude. The logged pitch has the opposite sign (checked
   against mocap: 2.4° median error with the flip, 49° without).
4. **Fit:** least squares over all selected samples, the lag by grid search, a hold-out on
   every other flight, and per-session refits.
5. **Hover check:** the median collective command after the race with motors running,
   `a_z` within 0.03 g of 1 and body rates < 30°/s, compared with the model's hover command.

### Uncertainties
- Mass vs propeller efficiency: not separable without weighing.
- Session-to-session spread: about ±2 % in gain, and p 0.82–0.98.
- The accelerometer scale differs from the mocap by about 3 % (mocap ≈ 0.97 × acc.z).
- The new-track hover check misses by 3.6 % (few post-race hovers, because most flights
  ended at the 1.5 m safety box).
- All four motors were never at full PWM at once, so the collective maximum is a fitted
  extrapolation.

## 3. For training

Model per motor in the sim:
1. Firmware mixing.
2. Compensation and battery limit, `min(command/65535 × 0.2 N, T(V_loaded))`.
3. **Collective cap**, then idle floor.
4. × `gain × (· / 0.2 N)^(p−1)`.

Per-episode ranges that cover both sessions: gain 0.86–0.92 (widen to 0.85–1.0 for safety),
p 0.8–1.0, rest voltage 3.6–4.1 V, sag 0.6–0.9 V.

*An earlier version of this report claimed there was no battery compensation and fitted a
convex curve. Both were wrong. The firmware source and the per-motor replay above settle it.*
