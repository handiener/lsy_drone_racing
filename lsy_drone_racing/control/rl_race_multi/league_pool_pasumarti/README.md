# Pasumarti opponent pool

A second frozen opponent pool, parallel to [`league_pool`](../league_pool/README.md), whose IPPO
agents come from [`rl_race_multi_ippo_pasumarti`](../../rl_race_multi_ippo_pasumarti/README.md)
(sparse reward, crash −2) instead of `rl_race_multi_ippo` (crash −40, collision −80). It only holds
weights; loading, kinds and `--league_mix` work as described for `league_pool`.

```
weights/
  pd/          # copies of league_pool/weights/pd
  lstm/
    solo/      # copies of the four solo knob LSTMs of league_pool
    ippo/      # agents written by rl_race_multi_ippo_pasumarti.export
```

Train against it with `--league_weights=lsy_drone_racing/control/rl_race_multi/league_pool_pasumarti/weights`.
Weight files are ignored by Git, like in `league_pool`.
