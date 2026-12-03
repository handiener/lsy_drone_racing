"""Measured capacity, episode uncertainty and independent-stack contracts."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("family", ["rl_race", "rl_race_multi"])
def test_compensated_pwm_preserves_hover_and_limits_full_command_by_voltage(family: str):
    actuator = importlib.import_module(
        f"lsy_drone_racing.control.{family}.env_wrapper.sim_to_real_wrapper.actuator"
    )
    requests = jnp.array([0.43 / 0.8, 1.0, 1.0])[:, None] * jnp.ones((3, 4)) * 65535
    result = jax.jit(actuator.raw_pwm_to_actual_forces)(requests, jnp.array([3.6, 2.8, 3.6]))
    force = result["motor_force"].sum(axis=1)
    np.testing.assert_allclose(force[jnp.array([0, 2])], [0.43, 0.8], atol=2e-6)
    assert 0.61 < float(force[1]) < 0.69
    assert np.asarray(result["saturated"]).tolist() == [False, True, False]

    unequal = jnp.array([[0.18, 0.16, 0.16, 0.14], [0.20, 0.175, 0.16, 0.155]])
    corrected = jax.jit(actuator.scale_to_collective_capacity)(unequal, 3.15, 0.66)
    np.testing.assert_array_equal(corrected[0], unequal[0])
    np.testing.assert_allclose(corrected[1], unequal[1] * (0.66 / 0.69), atol=1e-6)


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
            sample[name] = jnp.full(dims, 0.123)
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
    np.testing.assert_array_equal(
        result["discharge"][enabled], np.float32(prior.FIXED["discharge"])
    )
