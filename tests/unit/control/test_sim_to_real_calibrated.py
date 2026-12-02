"""Measured capacity, episode uncertainty and independent-stack contracts."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_capacity_is_distinct_from_hover_gain_and_motor_torque(family: str):
    actuator = importlib.import_module(
        f"lsy_drone_racing.control.{family}.env_wrapper.sim_to_real_wrapper.actuator"
    )
    forces = jnp.array([[0.1075] * 4, [0.2] * 4, [0.20, 0.18, 0.16, 0.14]])
    result = jax.jit(actuator.limit_motor_forces)(forces, jnp.full((3, 1), 0.65), jnp.ones((3, 4)))
    np.testing.assert_allclose(result[0].sum(), 0.43, atol=1e-6)
    np.testing.assert_allclose(result[1].sum(), 0.65, atol=1e-6)
    assert float(result[2].sum()) < 0.65
    np.testing.assert_allclose(jnp.diff(result[2]), jnp.diff(forces[2]), atol=1e-6)
    assert np.all(np.asarray(result) >= 0)
    cap = actuator.available_thrust(0.65, jnp.array([3.5, 3.2, 3.0]), 0.2, 0, 0.0004)
    np.testing.assert_allclose(cap, [0.70, 0.65, 0.61], atol=1e-6)
    assert float(actuator.available_thrust(0.65, 3.2, 0.2, 20, 0.0004)) < 0.65


@pytest.mark.parametrize("shape", [(4096,), (2048, 2)])
def test_one_center_has_bounded_variation_and_nominal_episodes_are_untouched(shape: tuple):
    from lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper import prior
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import (
        prior as other,
    )

    enabled = jnp.arange(np.prod(shape)).reshape(shape) % 4 != 0
    sample = dict(enabled=enabled)
    for fields in prior.GROUPS.values():
        for name, (_, _, _, _, width) in fields.items():
            dims = shape if width == 1 else shape + (width,)
            sample[name] = jnp.full(dims, 0.8 if name == "force_limit" else 0.123)
    for name in prior.FIXED:
        sample[name] = jnp.full(shape, 0.123)
    result = jax.jit(prior.sample_parameters)(sample, jax.random.PRNGKey(22))
    duplicate = jax.jit(other.sample_parameters)(sample, jax.random.PRNGKey(22))
    for name in result:
        np.testing.assert_array_equal(result[name], duplicate[name])
        np.testing.assert_array_equal(result[name][~enabled], sample[name][~enabled])
    for fields in prior.GROUPS.values():
        for name, (center, std, low, high, _) in fields.items():
            data = np.asarray(result[name][enabled])
            assert data.min() >= low - 1e-7 and data.max() <= high + 1e-7
            assert abs(float(data.mean()) - center) < 0.08 * std
    assert np.max(np.asarray(result["force_limit"][enabled])) < 0.71
    np.testing.assert_array_equal(
        result["discharge"][enabled], np.float32(prior.FIXED["discharge"])
    )
