"""Weighed-mass and thrust-gain randomizations from the 2026-12-14 sys-id."""

from pathlib import Path

import gymnasium
import jax
import numpy as np
import pytest
from ml_collections import ConfigDict

import lsy_drone_racing  # noqa: F401  (registers the gymnasium environments)
from lsy_drone_racing.envs.race_core import build_reset_fn, rng_spec2fn
from lsy_drone_racing.envs.randomize import normal_mixture
from lsy_drone_racing.utils import load_config

CONFIG_PATH = Path(__file__).parents[3] / "config"
N_WORLDS = 512


def test_normal_mixture_picks_each_mean():
    x = np.asarray(normal_mixture(jax.random.key(0), (20_000,), means=[1.0, 2.0], std=0.01))
    low, high = x[x < 1.5], x[x >= 1.5]
    assert abs(low.size / x.size - 0.5) < 0.02
    np.testing.assert_allclose([low.mean(), high.mean()], [1.0, 2.0], atol=1e-3)
    np.testing.assert_allclose([low.std(), high.std()], [0.01, 0.01], rtol=0.05)


def test_rng_spec_accepts_normal_mixture():
    fn = rng_spec2fn({"fn": "normal_mixture", "kwargs": {"means": [0.0, 1.0], "std": 0.0}})
    assert set(np.unique(np.asarray(fn(jax.random.key(1), shape=(100,))))) == {0.0, 1.0}


def test_mass_offset_and_total_are_exclusive():
    spec = {"fn": "uniform"}
    with pytest.raises(ValueError, match="drone_mass_total"):
        build_reset_fn({"drone_mass": rng_spec2fn(spec), "drone_mass_total": rng_spec2fn(spec)})


def test_real_track_draws_weighed_mass_and_thrust_gain():
    config = load_config(CONFIG_PATH / "real_track.toml")
    rnd = config.env.randomizations
    env = gymnasium.make_vec(
        "DroneRacing-v0",
        num_envs=N_WORLDS,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=rnd,
        seed=config.env.seed,
        control_mode="attitude",
    )
    env.reset()
    sim_data = env.unwrapped.data.sim_data  # the race env's batched state, not sim.data
    params, default = sim_data.params, env.unwrapped.sim.default_data.params
    controller = sim_data.controls.force_torque.params["rpm2thrust"]
    env.close()

    # Mass: one of the two weighed drones plus a pack, never anything in between.
    mass = np.asarray(params.mass).reshape(N_WORLDS)
    means, std = np.asarray(rnd.drone_mass_total.kwargs.means), rnd.drone_mass_total.kwargs.std
    nearest = np.abs(mass[:, None] - means[None]).argmin(axis=1)
    assert np.all(np.abs(mass - means[nearest]) < 6 * std)
    assert 0.4 < nearest.mean() < 0.6

    # Gain: the dynamics' curves are scaled, the controller's curve is not.
    gain = (
        np.asarray(params.rpm2thrust)[..., 2].reshape(N_WORLDS)
        / np.asarray(default.rpm2thrust)[..., 2].ravel()[0]
    )
    kw = rnd.thrust_gain.kwargs
    assert kw.minval <= gain.min() and gain.max() <= kw.maxval
    assert gain.max() - gain.min() > 0.5 * (kw.maxval - kw.minval)
    torque_gain = (
        np.asarray(params.rpm2torque)[..., 2].reshape(N_WORLDS)
        / np.asarray(default.rpm2torque)[..., 2].ravel()[0]
    )
    np.testing.assert_allclose(torque_gain, gain, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(controller).ravel()[-1], np.asarray(default.rpm2thrust).ravel()[-1], rtol=1e-6
    )


def test_config_spec_round_trips():
    spec = ConfigDict({"fn": "uniform", "kwargs": {"minval": 0.87, "maxval": 0.90}})
    x = np.asarray(rng_spec2fn(spec)(jax.random.key(2), shape=(1000,)))
    assert 0.87 <= x.min() and x.max() <= 0.90
