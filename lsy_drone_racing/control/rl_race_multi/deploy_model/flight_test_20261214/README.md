# Deployment models: select a folder in the shared TOML

27 new actor bundles: 12 MLP, 9 Solo LSTM selected for the league, and all 6 final Multi LSTM policies. There are no per-policy TOMLs or ZIP bundles.

## Existing shared configuration files

- Single MLP: `config/level2.toml`.
- Single LSTM: `config/level2_LSTM_solo.toml`.
- Two drones: `config/multi_level2_RL.toml`, with one `[[controller]]` block per drone.

Continue using the same TOML while testing different policies. Set `controller.model_dir` to the chosen model folder. When switching between MLP and LSTM, change `controller.file` as well. Model paths are relative to the selected controller's `rl_race` or `rl_race_multi` package.

MLP selection:

```toml
[controller]
file = "rl_race_controller.py"
model_dir = "deploy_model/candidates/league_pool_residual_A/u3isjquo_s1_default"
```

Solo LSTM selection:

```toml
[controller]
file = "rl_race_multi_controller.py"
model_dir = "deploy_model/solo_candidates/league_pool_residual_A/foz8qdfb_s1_default"
```

Multi LSTM selection (edit the relevant existing controller block):

```toml
[[controller]]
file = "rl_race_multi_controller.py"
model_dir = "deploy_model/multi_candidates/residual_A_n8fqgd24/safe_progress_gate_default_lvu0v9d0_s22"
```

The examples show only controller selection; keep the rest of the shared TOML, including the other drone's controller, radio IDs/channels, start positions and track. Active TOML selections were not changed during this cleanup. No automatic policy selection or candidate scanning is used.

## Model folders

| Family | Parent folder within the corresponding package |
|---|---|
| MLP | `rl_race/deploy_model/candidates/league_pool_residual_A/` |
| Solo LSTM | `rl_race_multi/deploy_model/solo_candidates/league_pool_residual_A/` |
| Multi LSTM | `rl_race_multi/deploy_model/multi_candidates/residual_A_n8fqgd24/` |

Each model folder contains `config.json`, `policy.msgpack` and provenance in `export_info.json`. Keep the first two files together. No training checkpoints are required on the deployment machine. The residual dynamics network is used in simulation only; these exports contain the PPO policy actor and its observation normalizer.

## League-selected single policies

| Family | Profile | Base policies |
|---|---|---|
| MLP | conservative | `haspxo0s_s2`, `u3isjquo_s1`, `iizjabi3_s1`, `td4wlm3u_s1`, `b0ixjlyy_s2`, `is02b8lb_s1` |
| MLP | default | `haspxo0s_s2`, `u3isjquo_s1`, `iizjabi3_s1` |
| MLP | aggressive | `u3isjquo_s1`, `haspxo0s_s2`, `b0ixjlyy_s2` |
| Solo LSTM | conservative | `5ts22ayl_s2`, `8i8g46fq_s1`, `foz8qdfb_s1`, `nqrtdfwp_s1`, `ojybniv0_s1` |
| Solo LSTM | default | `foz8qdfb_s1`, `8i8g46fq_s1` |
| Solo LSTM | aggressive | `foz8qdfb_s1`, `5ts22ayl_s2` |

A model folder name is the base policy plus its profile, e.g. `foz8qdfb_s1_default`.

## All exported models

Simulation scores below come from the saved evaluations. Single policies used the saved mixed nominal/residual-A configuration; the final Multi league evaluation used 100% residual A. Newly exported versions do not yet have confirmed successful real flights.

| Family | Model folder | Completion | Successful time |
|---|---|---:|---:|
| mlp | `haspxo0s_s2_conservative` | 100.00% | 19.10 s |
| mlp | `u3isjquo_s1_conservative` | 99.67% | 19.07 s |
| mlp | `iizjabi3_s1_conservative` | 99.74% | 19.12 s |
| mlp | `td4wlm3u_s1_conservative` | 99.64% | 18.93 s |
| mlp | `b0ixjlyy_s2_conservative` | 99.64% | 19.32 s |
| mlp | `is02b8lb_s1_conservative` | 99.77% | 18.98 s |
| mlp | `haspxo0s_s2_default` | 99.90% | 17.44 s |
| mlp | `u3isjquo_s1_default` | 99.97% | 17.47 s |
| mlp | `iizjabi3_s1_default` | 99.54% | 17.26 s |
| mlp | `u3isjquo_s1_aggressive` | 99.87% | 16.46 s |
| mlp | `haspxo0s_s2_aggressive` | 99.97% | 16.88 s |
| mlp | `b0ixjlyy_s2_aggressive` | 99.84% | 16.94 s |
| solo_lstm | `5ts22ayl_s2_conservative` | 99.61% | 19.27 s |
| solo_lstm | `8i8g46fq_s1_conservative` | 99.87% | 19.01 s |
| solo_lstm | `foz8qdfb_s1_conservative` | 99.28% | 19.07 s |
| solo_lstm | `nqrtdfwp_s1_conservative` | 98.96% | 18.77 s |
| solo_lstm | `ojybniv0_s1_conservative` | 99.51% | 19.97 s |
| solo_lstm | `foz8qdfb_s1_default` | 99.67% | 16.71 s |
| solo_lstm | `8i8g46fq_s1_default` | 99.67% | 17.24 s |
| solo_lstm | `foz8qdfb_s1_aggressive` | 99.58% | 16.45 s |
| solo_lstm | `5ts22ayl_s2_aggressive` | 99.38% | 16.73 s |
| multi_lstm | `safe_progress_conservative_8ayvq6p8_s22` | 0.00% | — |
| multi_lstm | `safe_progress_default_fvuxkwr3_s22` | 0.00% | — |
| multi_lstm | `safe_progress_gate_aggressive_jalyqsr5_s22` | 44.62% | 19.04 s |
| multi_lstm | `safe_progress_gate_default_lvu0v9d0_s22` | 70.28% | 19.66 s |
| multi_lstm | `safe_progress_aggressive_mau51e9s_s22` | 64.16% | 22.22 s |
| multi_lstm | `safe_progress_gate_conservative_qr316caf_s22` | 14.62% | 23.87 s |

## Suggested first comparisons

- Single MLP balance: `u3isjquo_s1_default` (99.97% completion, 17.47 s).
- Single MLP stability: `haspxo0s_s2_conservative` (100.00%, 19.10 s).
- Single LSTM balance: `foz8qdfb_s1_default` (99.67%, 16.71 s), also the Multi starting policy.
- Single LSTM stability: `8i8g46fq_s1_conservative` (99.87%, 19.01 s).
- Multi first choice: `safe_progress_gate_default_lvu0v9d0_s22`: 70.28% league completion, 22.66% neural-only wins and 19.66 s successful laps. It also led the common-80-degree six-model tournament (46.09% balanced wins).
- Multi faster comparison: `safe_progress_gate_aggressive_jalyqsr5_s22`: 19.04 s successful laps, but 44.63% completion and 29.63% pair collision.

## Preserved earlier successful-flight models

The five MLP v4 models D1/D2/H1/H2/H3 remain under `rl_race/deploy_model/candidates/successful_rollouts_for_residual_model/`. The Solo LSTM `8i8g46fq_s1_real_v7` remains under `rl_race_multi/deploy_model/solo_candidates/successful_rollouts_for_residual_model/`. Root default copies are also preserved. These archived folders are not automatically sampled or selected. The shared TOMLs still retain their previous explicit defaults (`model_dir = "deploy_model"`) until you edit that field.

## Deployment and validation

Use the existing launch commands after selecting the desired folder:

```bash
pixi run -e default python scripts/deploy.py --config=level2.toml
pixi run -e default python scripts/deploy.py --config=level2_LSTM_solo.toml
pixi run -e default python scripts/multi_deploy.py --config=multi_level2_RL.toml
```

The actual `scripts/multi_deploy.py` fix is retained: RL controllers receive the full two-drone observation and select their own rank, so Multi policies can see their opponent. Legacy controllers continue receiving rank-local observations.

All 27 exports were checked for exact actor/normalizer roundtrip, inference agreement, both drone ranks, 50/100 Hz action holding, stateful calls and reset. The 25 deployment/export integration tests passed. Model hashes and source evaluations are in `manifest.json`; checks are recorded in `validation_report.json`. No real flight was started.
