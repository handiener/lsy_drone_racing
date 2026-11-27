# Thrust identification from the 24 Nov flight logs

Data: 33 flights with onboard logs (`flight-logs` branch, `runs/2026-11-24/`): single
track (old main and sim2real_mixed) and new track. Drones: Crazyflie 2.1 Brushless.
Reproduce with:

```bash
SCIPY_ARRAY_API=1 pixi run -e gpu python -m lsy_drone_racing.analysis.thrust_id \
    --runs_dir=../lsy_flight_logs/runs
```

All thrust values are **specific thrust** `a_z = T / m` in g. This needs no mass and is what
the policy feels. In the sim, full PWM gives 0.8 N / 43.4 g = **1.88 g**.

![thrust curve](thrust_curve.png)

## Findings

1. **The firmware compensates battery voltage, up to a ceiling.** At hover the commanded
   collective (`ctrlMel.cmd_thrust`) stays at about 38.8k from 3.60 V to 3.24 V, while the
   motor PWM (`motor.mX`, logged *after* compensation) rises from 1.07× to 1.20× of it.
   The rule is `motor = cmd × 3.87 V / V_battery` (spread ±0.01 V). Below the ceiling,
   thrust per command is therefore about independent of the battery. Once `motor` hits
   65535, the compensation runs out: commands above `65535 × V / 3.87` have no effect (82 %
   of full command at 3.2 V under load). **The battery only moves the ceiling, not the curve.**
2. **The battery sags 0.71 V at full throttle** (p10–p90: 0.64–0.87 V across flights). The
   voltage that sets the ceiling is about `V_rest − 0.7 V`.
3. **Thrust curve is non-linear:** per motor `a_z ∝ (u·V/3.7)^1.53` with u = motor PWM/65535.
   Seen from the command, this is `a_z = 4 · 0.529 · (1.046 · cmd/65535)^1.53` below the
   ceiling. The sim uses `1.88 · cmd/65535`: the real drone is weaker at low and medium
   command and would be stronger near full command if it weren't for the ceiling.
4. **Hover needs more command than the sim:** about 38.4k (fit) / 38.8k (measured) vs 34.9k
   in the sim. That is about 11 % more, independent of the battery. In sim units it is
   0.47 N commanded for a 0.43 N hover.
5. **Maximum at full throttle**, with sag included:

   | Battery at rest | 4.1 V | 4.0 V | 3.9 V | 3.8 V | 3.7 V | 3.6 V | 3.5 V |
   |---|---|---|---|---|---|---|---|
   | max a_z [g] | 1.85 | 1.77 | 1.69 | 1.61 | 1.53 | 1.45 | 1.38 |
   | vs sim 1.88 g | −1 % | −6 % | −10 % | −14 % | −19 % | −23 % | −27 % |

   The supervisor's "5–6 % less" matches a fully charged battery. During a lab session the
   battery typically rests at 3.8–4.0 V, which means 6–14 % less. At the sim's nominal mass,
   1.69 g corresponds to 0.72 N, so the earlier 0.70 N cap was close for a mid-charge
   battery but too optimistic for a low one.
6. **Airflow matters:** −0.062 g per m/s of climb along the body axis (inflow), and +0.030 g
   per m/s of horizontal speed (translational lift). At 4 m/s horizontal speed, that is
   about +0.12 g.
7. **Lag:** the best fit uses a 60 ms first-order lag between motor PWM and measured
   acceleration. This includes motor spin-up and the accelerometer's onboard filter.

## Fit quality and limits

- RMS error 0.072 g overall, 0.075 g on held-out flights (trained on even, tested on odd).
- The fit is dominated by racing data. In the slow hover after a race at low battery, the
  model can overestimate by up to about 0.2 g (see the right panel).
- Mocap and accelerometer agree within about 3 % (mocap ≈ 0.97 × acc.z). The absolute
  scale therefore carries about ±3 % uncertainty.
- Per-flight gains relative to the common fit: p10/p50/p90 = 0.98 / 0.99 / 1.10.
- The motors were never at full PWM long enough for a direct reading. The full-throttle
  numbers come from the fitted curve. Measured per-flight peaks (p99) lie below the curve,
  as expected.
- To check on Tuesday: weigh the drone (to convert to N); fly a hover and a full-throttle
  vertical climb at full and at low battery.

## For training (domain randomization)

Sim command → real thrust: `x = T_cmd / 0.8 N` (fraction of full command), then per motor
`a = c · min(1.046 · x, V/3.7)^γ` with `c = 0.529`, `γ = 1.53` and loaded voltage
`V = V_rest − sag · load`. The battery only enters through the ceiling `min(·, V/3.7)`.
Sensible per-episode ranges: `V_rest ∈ [3.6, 4.1] V`, `sag ∈ [0.6, 0.9] V`,
gain × [0.95, 1.10], `γ ∈ [1.3, 1.7]`, and a motor lag of 30–80 ms.
Parameters are in [`thrust_curve.json`](thrust_curve.json).
