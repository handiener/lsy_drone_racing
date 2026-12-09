# Selected residual A

The default `residual.npz` is sweep `us3tgsy9`, run `evg0kgo8`, epoch 96:
256 hidden units, two LSTM layers, horizon grows from 1 to 25 steps, learning rate 1e-4.
This is the best fixed-h50 validation checkpoint, not the last epoch.

The local copy is self-contained and identical in each independent policy stack.
Its learned mean is unchanged. PPO rollout warmup, gain randomization and start
coverage are configured in the wrapper, not baked into these weights.

Review: held-out h50-window position RMSE ~0.221 m versus ~0.474 m nominal.
This is not a guarantee of matching complete real flights: reproduction still
showed early collisions. Other sweep checkpoints are retained as experiment results.

SHA-256: `40a35f98f2ffd92d397b6b2c062ad8f537c99817384342aad26c021b4aed9d20`
