"""Compact GPU logging must preserve the bounded episode and optimizer metric history."""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.rl_race_multi.brax_ppo_train import (
    _compact_episode_metrics,
    _EpisodeMetricsLogger,
)
from lsy_drone_racing.control.rl_race_multi.optim import lr_at_step, lr_schedule


@pytest.mark.parametrize("freeze,warmup,decay", [(0, 0, 0), (3, 0, 0), (0, 4, 8), (3, 4, 8)])
def test_host_learning_rate_reporting_matches_optimizer_schedule(
    freeze: int, warmup: int, decay: int
):
    expected = lr_schedule(1e-4, freeze, warmup, decay, 0.5)
    for step in range(25):
        actual = lr_at_step(1e-4, step, freeze, warmup, decay, 0.5)
        assert isinstance(actual, float)
        assert actual == pytest.approx(float(expected(step)), rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("done_count", [0, 3, 100, 150])
def test_compact_logging_matches_last_100_completed_episodes(done_count: int):
    count = 256
    metrics = dict(
        length=jnp.arange(count, dtype=jnp.float32) + 1,
        sum_reward=jnp.arange(count, dtype=jnp.float32) * 2,
        cost_per_step=jnp.arange(count, dtype=jnp.float32) + 7,
    )
    done = jnp.arange(count) < done_count
    compact, selected = jax.jit(_compact_episode_metrics)(metrics, done)
    logger = _EpisodeMetricsLogger(steps_between_logging=10000)
    expected = {}
    for name in metrics:
        logger._ep_metrics_buffer[name].extend([-3.0, -2.0, -1.0])
        expected[name] = deque([-3.0, -2.0, -1.0], maxlen=100)
        values = np.asarray(metrics[name])[:done_count]
        if name.endswith("_per_step"):
            values = values / (np.asarray(metrics["length"])[:done_count] + 1e-8)
        expected[name].extend(values.tolist())
    logger.update_compact_metrics(
        jax.device_get(compact), np.asarray(selected), dict(loss=np.arange(16).reshape(4, 4)), count
    )
    assert logger._num_steps == count
    for name in metrics:
        np.testing.assert_allclose(list(logger._ep_metrics_buffer[name]), list(expected[name]))
        assert compact[name].shape == (100,)
    np.testing.assert_array_equal(logger._train_metrics_buffer["loss"], np.arange(16))
