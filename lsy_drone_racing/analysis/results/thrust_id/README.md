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
voltage is `T_fw = T(u × V)`. The real specific thrust is

`a_z = gain_pack × Σ lag(T_fw) / (m_sim g) + d × climb speed along the body axis + e × speed across it`

- **Linear**, as the firmware intends. A free exponent fits 0.96 once flights are grouped by
  battery pack, and fixing it to 1 costs nothing measurable.
- **One gain per battery pack.** Lag, inflow (d) and translational lift (e) are shared.
- Fitted by least squares against `acc.z`.

**Battery packs** are detected from the rest voltage (first onboard sample, motors idle): a
new pack starts when it **rises** by more than 0.08 V over the previous flight. Discharge
only lowers it, and resting recovers about 0.05 V.

| Pack | Flights (UTC) | Rest V | Gain | Full command, unsaturated | Hover cmd model / measured |
|---|---|---|---|---|---|
| 1 | 3 (10:31–10:41) | 3.73 → 3.69 | 0.89 | 1.67 g | 39.3k / 38.6k (+1.7 %, 2 flights) |
| 2 | 20 (11:03–13:45) | 3.95 → 3.67 | 0.88 | 1.65 g | 39.8k / 39.3k (+1.2 %, 17 flights) |
| 3 | 5 (13:52–14:08) | 4.09 → 3.87 | 0.98 | 1.84 g | 35.6k / 35.0k (+1.6 %, 1 flight) |
| 4 | 5 (14:11–14:19) | 4.05 → 3.93 | 0.95 | 1.79 g | 36.7k / 35.6k (+3.0 %, 1 flight) |

Shared terms: lag 60 ms; inflow d = −0.070 g per m/s; lift e = +0.029 g per m/s.
RMS 0.055 g, hold-out (fit on even flights, test on odd) 0.057 g. The sim hovers at 34.9k.

- **The gain belongs to the pack, not to the charge.** Within pack 2 it stays at 0.87–0.89
  from 3.99 to 3.67 V rest (+0.04 per V, i.e. ≤ 1 % over a pack). At the same rest voltage
  (~3.94 V), pack 2 gives 0.88 and pack 3 gives 0.99. The most likely cause is **pack mass**
  (about 10 % of the total mass would mean ~4–5 g); weaker cells are the alternative. The
  logs cannot separate the two. **Weigh the drone with each pack.**
- **The real drone gives 88–98 % of what the firmware assumes.** At full command and before
  any cap that is 1.65–1.84 g instead of 1.88 g.
- **Why the per-track fits had different exponents:** the new-track session mixed packs 2, 3
  and 4. A single gain could not fit them, and the exponent absorbed the difference.
- The model's hover command is **1.2–3.0 % above the measured one for every pack**. That
  small systematic offset is what the free exponent (0.96) captured.
- The lag scan is best at 60 ms (RMS 0.091 / 0.064 / 0.055 / 0.058 g at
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
4. **Packs:** detected from rest-voltage rises (above).
5. **Fit:** least squares over all selected samples (one gain per pack, shared d, e), the lag
   by grid search, and a hold-out on every other flight.
6. **Hover check:** the median collective command after the race, at 1.7–1.9 m height
   (no ground effect), with motors running, `a_z` within 0.03 g of 1 and body rates
   < 30°/s, compared with `65535 × m_sim g / (0.8 N × gain)`.

### Uncertainties
- Mass vs propeller efficiency: not separable without weighing.
- Packs 3 and 4 have one hover flight each.
- The accelerometer scale differs from the mocap by about 3 % (mocap ≈ 0.97 × acc.z).
- All four motors were never at full PWM at once, so the collective maximum is the linear
  model at full command, limited by the battery (section 1).

## 3. For training

Model per motor in the sim:
1. Firmware mixing.
2. Compensation and battery limit, `min(command/65535 × 0.2 N, T(V_loaded))`.
3. **Collective cap**, then idle floor.
4. × `gain`, linear.

Per-episode ranges:
- **gain 0.85–1.0.** The packs gave 0.88–0.98; widen if lighter or heavier packs show up.
- rest voltage 3.6–4.1 V.
- sag 0.6–0.9 V.

No curve exponent.

*An earlier version of this report claimed there was no battery compensation, then fitted a
convex curve, then per-track exponents. All three were wrong. The firmware source, the
per-motor replay and the grouping by battery pack settle it.*
