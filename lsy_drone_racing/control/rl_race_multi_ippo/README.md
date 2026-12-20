# IPPO opponents

Two racers learn against each other with independent PPO (IPPO) and are exported as frozen league
opponents of [`rl_race_multi`](../rl_race_multi/README.md). Their high collision cost follows the safety-first league
of [Geles et al.](https://arxiv.org/abs/2605.22748); the sibling
[`rl_race_multi_ippo_pasumarti`](../rl_race_multi_ippo_pasumarti/README.md) trains with the cheap
crashes of Pasumarti et al. instead. Unlike the solo policies in the pool,
they see the other drone, race it and react to it.

Brax trains one policy per environment, so the learner is written in plain JAX ([ippo.py](ippo.py)):

- **Independent:** each agent has its own actor, critic, normalizer and optimizers and learns only
  from its own transitions. The update is vmapped over both agents.
- **Own episodes:** a drone ends with its crash, finish or the 25 s deadline and waits for the other
  one; its waiting steps have weight zero. The survivor keeps racing, as in
  [Pasumarti et al.](https://arxiv.org/abs/2512.11781).
- **Own knob:** every drone draws its own aggressiveness `a ∈ [0, 1]` (tilt limit 70→90°, motor
  penalty 0.6→0 in `full.yaml`), so one agent covers careful to fast racing.
- **Same network** as the league: LSTM(256) → MLP(512, 512) with FiLM (`append_film`), 64 inputs
  (49 ego, 8 opponent, 7 knob), checkpoint format v3.
- **Warm start** from two different solo knob LSTMs: same actor and normalizer, opponent inputs at
  zero, new critic trained alone for `critic_only_iterations`.
- **Simulation:** plain Crazyflow with downwash, no sim-to-real wrapper. A drone crashes if it has not
  taken off within 1 s or sinks below 10 cm, so it cannot avoid collisions by waiting on the ground.

## Training

```bash
export SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
tmux new -s ippo
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi_ippo.train \
  --config_file lsy_drone_racing/control/rl_race_multi_ippo/configs/full.yaml --run_name ippo_s1
```

One iteration collects `num_envs × unroll_length` steps per agent and makes
`num_minibatches × num_updates` updates. The default (4,096 worlds × 64 steps, 16 updates) takes
1.3 s on an RTX 5090 and peaks at 11 GiB. `--ppo`, `--reward` and `--aggressiveness` take a
dictionary that replaces the one in the YAML; unset fields keep the defaults of `PPOConfig`,
`RewardConfig` and `AggressivenessConfig`.

`RUN/metrics.jsonl` has training rates per finished episode, `RUN/evaluations.jsonl` deterministic
races for every pair of knob levels: completion, win rate (finished first), collisions, time and
the share of time closer than 0.5 m.

## Reward

Defaults are the sparse reward of Pasumarti et al. with a higher crash cost; `progress`, `ranking` and `proximity` add the
dense terms of [Geles et al.](https://arxiv.org/abs/2605.22748).

| Term | Default |
| --- | ---: |
| Gate / extra if passed first | 5 / 5 |
| Finish / extra if finished first | 10 / 50 |
| Crash / collision / timeout | −40 / −40 (−80 in `full.yaml`) / −20 |
| Time per step / body rate | −0.05 / −0.005 |
| Progress / ranking / proximity | 0 |

`aggressiveness.proximity_scale: [2, 0]` scales the proximity cost with the knob: careful agents
keep their distance, fast ones do not. `collision_scale` does the same for the cost of a collision.

## Into the league pool

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race_multi_ippo.export RUN --labels 000400,final
```

copies both agents to `rl_race_multi/league_pool/weights/lstm/ippo/`. Early and late checkpoints are
opponents of different strength. Multi training draws them with the share `ippo` of `--league_mix`.

[rl_race_boomer](rl_race_boomer/README.md) (legacy) trained an opponent that rams; it did not pay off.

`evaluation.py` races any two checkpoints: `python -m ...rl_race_multi_ippo.evaluation A.pkl B.pkl`.
Sweeps run through `sweep.py` like in the sibling packages.
