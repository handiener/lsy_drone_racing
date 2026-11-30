"""Pure functions of the multi-drone race: opponent features, multi rewards, per-drone packs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.rl_race.env_wrapper import rewards, thrust_curve
from lsy_drone_racing.control.rl_race.env_wrapper.observations import (
    ObsConfig,
    encode,
    opponent_features,
)

GATES_POS = jnp.array([[[1.0, 0.0, 1.0], [3.0, 0.0, 1.0]]])
GATES_QUAT = jnp.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]])


def _raw(pos: list[float], vel: list[float], yaw: float = 0.0, passed: int = 0) -> dict:
    return {
        "pos": jnp.array([pos]),
        "quat": jnp.array([R.from_euler("z", yaw).as_quat()]),
        "vel": jnp.array([vel]),
        "ang_vel": jnp.zeros((1, 3)),
        "n_gates_passed": jnp.array([passed]),
        "gate_sequence": jnp.array([[0, 1, 0, 1]]),
        "gate_sequence_direction": jnp.ones((1, 4)),
        "gates_pos": GATES_POS,
        "gates_quat": GATES_QUAT,
        "obstacles_pos": jnp.array([[[0.0, 3.0, 1.5]]]),
    }


@pytest.mark.unit
def test_opponent_features_body_frame_gate_lead_and_absence():
    me = _raw([0.0, 0.0, 1.0], [1.0, 0, 0], yaw=np.pi / 2, passed=1)
    other = _raw([1.0, 0.0, 1.0], [1.0, 1.0, 0], passed=3)
    present = opponent_features(me, other, jnp.array([True]))[0]
    # Yawed by +90 degrees: world +x appears as body -y.
    np.testing.assert_allclose(present[0:3], [0, -1.0, 0], atol=1e-6)
    np.testing.assert_allclose(present[3:6], [1.0, 0, 0], atol=1e-6)  # world +y is body +x
    np.testing.assert_allclose(present[6:8], [0.5, 1.0], atol=1e-6)  # 2 of 4 gates ahead
    absent = opponent_features(me, other, jnp.array([False]))[0]
    assert np.all(np.asarray(absent) == 0)


@pytest.mark.unit
def test_opponent_layout_appends_to_the_unchanged_solo_features():
    solo, multi = ObsConfig(n_obstacles=1), ObsConfig(n_obstacles=1, opponent=True)
    assert multi.size == solo.size + 8
    me, other = _raw([0.0, 0, 1.0], [1.0, 0, 0]), _raw([0.5, 0, 1.0], [0, 0, 0])
    prev = jnp.zeros((1, 4))
    a = encode(me, prev, solo)
    b = encode(me, prev, multi, opponent=other, presence=jnp.array([True]))
    np.testing.assert_array_equal(b[:, : solo.size], a)
    with pytest.raises(ValueError):
        encode(me, prev, multi)  # the layout needs the opponent
    with pytest.raises(ValueError):
        encode(me, prev, solo, opponent=other, presence=jnp.array([True]))


@pytest.mark.unit
def test_multi_reward_lead_win_tie_and_collision():
    n_seq = 4
    cfg = rewards.MultiRewardConfig(lead=5.0, win=50.0, collision=20.0)
    # Worlds: 0 first through gate 2; 1 opponent was there before; 2 same-step tie at gate 2;
    # 3 first through gate 2 but the opponent already crashed; 4 finish first; 5 finish tie;
    # 6 finish after the opponent; 7 crash by touching the opponent.
    before = jnp.array([1, 1, 1, 1, 3, 3, 3, 1])
    passed = jnp.array([2, 2, 2, 2, 4, 4, 4, 1])
    crashed = jnp.array([False] * 7 + [True])
    event = rewards.events(before, passed, crashed, n_seq)
    opp_before = jnp.array([1, 2, 1, 0, 3, 3, 4, 1])
    opp_after = jnp.array([1, 2, 2, 0, 3, 4, 4, 1])
    racing = jnp.array([True, True, True, False, True, True, False, True])
    contact = jnp.array([False] * 7 + [True])
    terms = rewards.multi_compute(cfg, event, passed, opp_before, opp_after, racing, contact, n_seq)
    np.testing.assert_allclose(terms["lead"], [5, 0, 2.5, 0, 5, 2.5, 0, 0])
    np.testing.assert_allclose(terms["win"], [0, 0, 0, 0, 50, 25, 0, 0])
    np.testing.assert_allclose(terms["collision"], [0] * 7 + [-20])
    with pytest.raises(ValueError):
        rewards.MultiRewardConfig(win=-1.0)


@pytest.mark.unit
def test_thrust_curve_samples_one_pack_per_drone_and_resamples_whole_worlds():
    cfg = thrust_curve.ThrustCurveConfig(enabled=True)
    old = thrust_curve.sample(jax.random.PRNGKey(0), 3, cfg, n_drones=2)
    new = thrust_curve.sample(jax.random.PRNGKey(1), 3, cfg, n_drones=2)
    assert old["tc_gain"].shape == (3, 2)
    assert not np.allclose(old["tc_gain"][:, 0], old["tc_gain"][:, 1])
    mixed = thrust_curve.resample(old, new, jnp.array([True, False, True]))
    np.testing.assert_array_equal(mixed["tc_gain"][1], old["tc_gain"][1])
    np.testing.assert_array_equal(mixed["tc_gain"][0], new["tc_gain"][0])


@pytest.mark.unit
def test_widened_params_keep_the_solo_policy_and_value():
    from brax.training.acme import running_statistics

    from lsy_drone_racing.control.rl_race.controller import policy_mean_action
    from lsy_drone_racing.control.rl_race.export import policy_arrays
    from lsy_drone_racing.control.rl_race.network import NetworkConfig
    from lsy_drone_racing.control.rl_race.train_multi import widen_params

    solo_size, extra = 49, 8
    nets = NetworkConfig((32, 32), (32, 32), "swish").factory()(solo_size, 4)
    key_p, key_v, key_x = jax.random.split(jax.random.PRNGKey(0), 3)
    normalizer = running_statistics.init_state(jnp.zeros(solo_size))
    observations = jax.random.normal(key_x, (64, solo_size)) * 2 + 1
    normalizer = running_statistics.update(normalizer, observations)
    params = (normalizer, nets.policy_network.init(key_p), nets.value_network.init(key_v))
    mean, std = np.full(extra, 0.3), np.full(extra, 2.0)
    wide = widen_params(params, mean, std)
    np.testing.assert_allclose(wide[0].mean[solo_size:], mean)
    np.testing.assert_allclose(wide[0].std[solo_size:], std)
    opponent = jax.random.normal(key_x, (64, extra)) * 5  # any opponent features
    full = jnp.concatenate([observations, opponent], axis=1)
    a = policy_mean_action(jax.tree.map(jnp.asarray, policy_arrays(params)), observations, "swish")
    b = policy_mean_action(jax.tree.map(jnp.asarray, policy_arrays(wide)), full, "swish")
    np.testing.assert_allclose(a, b, atol=1e-5)
    wide_nets = NetworkConfig((32, 32), (32, 32), "swish").factory()(solo_size + extra, 4)
    v_solo = nets.value_network.apply(params[0], params[2], observations)
    v_wide = wide_nets.value_network.apply(wide[0], wide[2], full)
    np.testing.assert_allclose(v_solo, v_wide, atol=1e-4)
    # Training keeps updating the widened normalizer (weighted by the solo sample count).
    updated = running_statistics.update(wide[0], full)
    assert updated.std.shape == (solo_size + extra,)
    assert np.all((updated.std[solo_size:] > 2.0) & (updated.std[solo_size:] < 5.0))
