"""Multi exploration initialization preserves the learned flight controller."""

import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training.acme import running_statistics, specs
from flax.core import FrozenDict, freeze

from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig, reset_policy_std, zeros
from lsy_drone_racing.control.rl_race_multi.train import train


@pytest.mark.parametrize("noise_scale", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("frozen", [False, True])
def test_reset_std_preserves_means_memory_and_other_parameters(
    noise_scale: float, frozen: bool
) -> None:
    config = NetworkConfig((16,), (16,), noise_scale=noise_scale, hidden_size=8)
    nets = config.factory()(57, 4)
    stats = running_statistics.init_state(specs.Array((57,), jnp.float32))
    actor = nets.policy_network.init(jax.random.PRNGKey(1))
    actor = freeze(actor) if frozen else actor
    critic = nets.value_network.init(jax.random.PRNGKey(2))
    before = jax.tree.map(lambda x: np.array(x, copy=True), actor)
    params = stats, actor, critic
    changed = reset_policy_std(params, 0.25, noise_scale)
    assert changed[0] is stats and changed[2] is critic
    assert isinstance(changed[1], FrozenDict) == frozen
    for a, b in zip(jax.tree.leaves(actor), jax.tree.leaves(before), strict=True):
        np.testing.assert_array_equal(a, b)
    obs = jax.random.normal(jax.random.PRNGKey(3), (4, 57))
    carry = jax.tree.map(lambda x: x + 0.2, zeros((4,), 8))
    memory, original_logits = nets.policy_network.apply(stats, actor, obs, carry)
    new_memory, logits = nets.policy_network.apply(stats, changed[1], obs, carry)
    np.testing.assert_array_equal(logits[..., :4], original_logits[..., :4])
    for a, b in zip(memory, new_memory, strict=True):
        np.testing.assert_array_equal(a, b)
    dist = nets.parametric_action_distribution
    np.testing.assert_allclose(dist.create_dist(logits).scale, 0.25, atol=1e-7)
    # An optimizer can immediately change std: it is not fixed or stopped-gradient.
    gradient = jax.grad(
        lambda policy: jnp.sum(
            dist.create_dist(nets.policy_network.apply(stats, policy, obs, carry)[1]).scale
        )
    )(changed[1])
    assert np.all(np.asarray(gradient["params"]["output"]["bias"])[4:] > 0)
    # A second configured reset is supported without altering the mean trajectory.
    larger = reset_policy_std(changed, 0.4, noise_scale)
    _, larger_logits = nets.policy_network.apply(stats, larger[1], obs, carry)
    np.testing.assert_allclose(dist.create_dist(larger_logits).scale, 0.4, atol=1e-7)
    np.testing.assert_array_equal(larger_logits[..., :4], original_logits[..., :4])


@pytest.mark.parametrize("value", [0, -0.1, 0.001, float("nan"), float("inf")])
def test_invalid_initial_std_rejected_before_output_creation(tmp_path: Path, value: float) -> None:
    with pytest.raises(ValueError, match="multi_initial_std"):
        train(multi_initial_std=value, output_root=str(tmp_path), run_name="invalid")
    assert list(tmp_path.iterdir()) == []


def test_multi_exploration_default_is_explicit_and_solo_recipe_unchanged() -> None:
    signature = inspect.signature(train)
    assert signature.parameters["multi_initial_std"].default == 0.25
    assert signature.parameters["noise_scale"].default == 1.0
