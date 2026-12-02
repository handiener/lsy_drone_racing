"""Contracts of the correlated AB hardware prior, independent of failure labels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import prior


def base(shape: tuple) -> dict:
    """Use a valid center as a stand-in for an existing episode's parameters."""
    sample = dict(enabled=jnp.ones(shape, bool))
    offset = 0
    for name, width in prior.FIELDS:
        value = jnp.asarray(prior.CENTERS[0][offset : offset + width], jnp.float32)
        offset += width
        if width == 1:
            value = value[0]
        sample[name] = jnp.broadcast_to(value, shape + (() if width == 1 else (width,)))
    return sample


@pytest.mark.parametrize("shape", [(4,), (2, 2)])
def test_nominal_worlds_and_disabled_prior_preserve_existing_physics(shape: tuple):
    sample = base(shape)
    enabled = np.array([False, True, False, True]).reshape(shape)
    sample["enabled"] = jnp.asarray(enabled)
    result = jax.jit(lambda s: prior.sample_parameters(s, jax.random.PRNGKey(3), 1.0))(sample)
    np.testing.assert_array_equal(result["ab_domain"], enabled)
    np.testing.assert_array_equal(result["ab_hardware_id"][~enabled], -1)
    for key, _ in prior.FIELDS:
        np.testing.assert_array_equal(result[key][~enabled], sample[key][~enabled])
        low, high = prior.BOUNDS[key]
        assert np.all(np.asarray(result[key][enabled]) >= low - 1e-7)
        assert np.all(np.asarray(result[key][enabled]) <= high + 1e-7)
    control = prior.sample_parameters(sample, jax.random.PRNGKey(3), 0.0)
    for key in sample:
        np.testing.assert_array_equal(control[key], sample[key])
    assert np.all(np.asarray(result["inertia"]) > 0)


@pytest.mark.parametrize("family", ["mlp", "lstm"])
def test_saved_prior_version_survives_evaluation_and_legacy_load(family: str):
    if family == "mlp":
        from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import SimToRealConfig
    else:
        from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import (
            SimToRealConfig,
        )
    old = SimToRealConfig.from_record(dict(preset="realistic_mix", nominal_prob=0.35))
    assert old.hardware_prior == "broad_v3"
    assert old.boundary_margin_xy is None
    current = SimToRealConfig("realistic_mix", 0.5, 18)
    assert current.hardware_prior == "ab_joint_v4"
    nominal = current.for_evaluation("none", 0)
    assert nominal.hardware_prior == "ab_joint_v4" and nominal.nominal_prob == 1
    assert nominal.inference_delay_ms == 18
    assert nominal.boundary_margin_xy == (0.0, 0.0)
