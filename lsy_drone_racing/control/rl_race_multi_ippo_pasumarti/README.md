# IPPO opponents, Pasumarti reward

Two racers learn against each other with independent PPO (IPPO) and the competitive sparse reward
of [Pasumarti et al.](https://arxiv.org/abs/2512.11781). The paper reports that speed, overtaking
and blocking emerge from this reward because crashing costs little and only the race pays.
Agents are exported to a separate pool,
[`rl_race_multi/league_pool_pasumarti`](../rl_race_multi/league_pool_pasumarti/README.md).

The sibling [`rl_race_multi_ippo`](../rl_race_multi_ippo/README.md) trains opponents for the
league of [Geles et al.](https://arxiv.org/abs/2605.22748): same learner, network and environment,
but a high collision cost and a time cost.

## Reward

| Term | This package | `rl_race_multi_ippo` |
| --- | ---: | ---: |
| Gate / extra if passed first | 5 / 5 | 5 / 5 |
| Lap completed in the lead | 50 | – |
| Finish / extra if finished first | 0 / 0 | 10 / 50 |
| Crash / collision | −2 / −2 | −40 / −80 |
| Time per step / timeout | 0 / 0 | −0.05 / −20 |
| Body rate per rad/s | −0.005 | −0.005 |

The 23 passes of the course are two laps of 8 and a last lap of 7. A lap also counts as led once the
opponent has crashed. The paper's penalty on commanded rates is replaced by the measured body-rate
cost and the knob's motor penalty.

## Differences from the paper

- **Warm start** from two solo knob LSTMs instead of training from scratch; the paper's agents
  learn flying and racing together.
- **Contact ends the race:** drones closer than 0.2 m crash, as in the rest of the project. In the
  paper's Isaac Sim a touch is a physical contact that may not end the race.
- **Knob:** every drone draws its own aggressiveness `a`; tilt limit 70→90° and motor penalty
  0.6→0 keep a = 0 gentle.
- **Course:** our 23-pass course in Crazyflow at 50 Hz, LSTM policy.

## Results (December 2026)

The paper's behaviour did not appear here. Each line is 256 races per knob level a = 0 / 0.5 / 1
against the other candidates. Overtakes are counted per race.

| Variant | Outcome |
| --- | --- |
| Warm start, std 0.25, entropy 1e-3 (`full.yaml`) | Plateau from iteration 200 (std 0.25→0.04). Win−loss up to +0.22, as strong as the Geles IPPO. Overtakes ≤ 0.03 per race; solo finish at a = 0 is 0.33–0.84. |
| From scratch, 3,000 iterations (≈1.5e9 agent steps) | Never finishes the course: the sparse reward is too thin for 23 passes. |
| Warm start, std 0.5, entropy 1e-2 | Exploration lasts, but self-play splits into a winner and a quitter (finish 0.79 vs 0.08). Winner: win−loss −0.05, 0.05 overtakes per race. |
| As above, crash/collision −10 | Same split. Winner: win−loss −0.22. |
| Multi learner with this reward (`rl_race_multi/configs/league_pasumarti.yaml` reward, Geles pool) | Faster than `b_base` (16.1 vs 17.2 s at a = 1) and wins more often at a = 0.5, but at a = 0 it crashes much more: it finishes 23–28 % of races against solo opponents, vs 59–66 %. |

Likely causes: the course is long for a sparse reward, contact ends the race for both drones
(Crazyflow has no contact forces, so blocking cannot work), and two-player self-play with a lead
bonus collapses. The agents in `league_pool_pasumarti` come from the first row.

## Training

```bash
export SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
tmux new -s pasumarti
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.train \
  --config_file lsy_drone_racing/control/rl_race_multi_ippo_pasumarti/configs/full.yaml --run_name pas_s1
```

2,000 iterations of 4,096 worlds × 64 steps per agent take about 45 min and 11 GiB on an RTX 5090.
`--reward`, `--ppo` and `--aggressiveness` take a dictionary that replaces fields of the YAML.

## Into the Pasumarti pool

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi_ippo_pasumarti.export RUN --labels final
```

copies both agents to `rl_race_multi/league_pool_pasumarti/weights/lstm/ippo/`.
`evaluation.py` races any two checkpoints:
`python -m ...rl_race_multi_ippo_pasumarti.evaluation A.pkl B.pkl`.
