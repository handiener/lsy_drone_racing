# Boomer (legacy)

**Status: legacy, not used.** An opponent trained to ram did not make the Multi learner faster or
better against ordinary opponents. It only helps against a deliberate rammer. The league pool holds
no boomers. Leave `boomer` out of `--league_mix`. The code is kept for reference.

## Idea

A league opponent that rams, to make the learner more robust and perhaps faster. It learns with the
IPPO trainer of the [parent package](../README.md). Agent 0 is the boomer. Agent 1 is an ordinary
racer that learns to survive it.

| Situation of the boomer | Reward |
| --- | --- |
| Behind, both drones flying, after `hunt_after_s` | Hunting: closing in and contact pay, gates do not |
| In the lead | Ordinary race reward, collision cost included |
| Overtaken | Hunting again |

The knob `a` sets the tilt limit and motor penalty. It also blends the reward with `strength`, from
an ordinary racer (a = 0) to a pure hunter (a = 1). In the share `late_share` of the races the boomer
is held at its start for a time drawn from `delay_s`. The league repeats the late start recorded in
the checkpoint. With `always` it hunts from any position and never races.

| Term (`boomer` in the YAML) | Default |
| --- | ---: |
| `ram`: contact with the leader, replaces the collision cost | 200 |
| `chase`: per metre closed | 10 |
| `strength`: a = 0, a = 1 | 0, 1 |
| `hunt_after_s` | 2 |
| `delay_s` / `late_share` | 0–4 / 0.5 |
| `always` | false |

## What was tried

Unless stated otherwise, learners were trained with the same league recipe: 2,000 iterations, base
mix PD 0.15, solo 0.25, IPPO 0.25, history 0.35, with the boomer share taken from the others. They
were tested against opponents left out of training. Values are averaged over a = 0, 0.5 and 1.

1. **Reward versions.** v1 (ram 40) and v2 (ram 200) still raced: started level, they led and never
   had to hunt. A random late start of 0–4 s made the boomer dangerous: learner collisions rose to
   45–58 %, against 26–39 % for an ordinary solo opponent. It ambushed at gates instead of chasing.
   v3 and v5 went into the pool.
2. **Small share, sweep `dnjiit8w`.** 18 runs: base mix, 5 % boomer, and 5 % boomer + 30 % PD, each
   with two starting policies and three seeds. 5 % boomer had no effect: finish and win rate within
   ±1–3 points, same lap time. The PD variant gained against slow PD (+6) and lost against IPPO
   opponents (−5).
3. **Pure late rammer.** `always: true`, `strength: [1, 1]`, a 0.5–2 s late start in every race.
   Learner collisions rose to 48–67 %, but the rammers mostly blocked ahead rather than chasing.
   Two rammers trained in the league at shares of 15, 30 and 60 %, two seeds each. A third rammer was
   left out for testing.

| Rammer share | 0 % | 15 % | 30 % | 60 % |
| --- | ---: | ---: | ---: | ---: |
| Finish vs unseen rammer | 33 % | 40 % | 48 % | 43 % |
| … of which hit in the first second at the start | 19 % | 0 % | 1 % | 0 % |
| Finish vs unseen solo | 60 % | 60 % | 56 % | 49 % |
| Win vs unseen solo | 32 % | 31 % | 31 % | 28 % |
| Finish vs unseen IPPO | 60 % | 64 % | 56 % | 46 % |
| Finish vs slow PD | 21 % | 22 % | 22 % | 21 % |
| Clean lap time | 18.9 s | 19.4 s | 19.4 s | 19.1 s |

About half of the gain against the rammer comes from not being hit at the start. Without those races
the learner finishes about 41 % at a 0 % share and 49 % at 30 %.

## Conclusion

The gain is small: about +8 points of finish rate against a deliberate rammer at a 30 % share,
paid for with −4 points against ordinary opponents (−11 to −14 at 60 %). No share made the learner
faster or raised its win rate. Seeds varied by up to 10 points, so the small differences
are not certain, but no setting showed a gain worth keeping. Use a rammer share only if a real
opponent is expected to ram deliberately.
