"""Aggressiveness knob in Multi: league opponents with a knob, PD routes and the two-drone race."""

import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("brax")
from brax.training.acme import running_statistics, specs

from lsy_drone_racing.control.rl_race.controller import policy_mean_action
from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi import league_pool as opponents
from lsy_drone_racing.control.rl_race_multi.env_wrapper import rewards
from lsy_drone_racing.control.rl_race_multi.env_wrapper.actions import ActionConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.aggressiveness import AggressivenessConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.observations import ObsConfig, knob_features
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import SimToRealConfig
from lsy_drone_racing.control.rl_race_multi.league import League
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).parents[3]
TRACK = load_config(ROOT / "config/multi_level2_RL.toml").env.track
# Exact simulator limits, as stored by every training run.
ACTION = ActionConfig(80, 80, 70, thrust_min=0.08545052260160446, thrust_max=0.800000011920929)


def knob_lstm(path: Path, stage: str = "race") -> dict:
    """Random recurrent knob policy."""
    config = NetworkConfig((16,), (16,), hidden_size=8, knob="append_film", knob_frequencies=2)
    nets = config.factory()(config.observation_dim, 4)
    params = (
        running_statistics.init_state(specs.Array((config.observation_dim,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    env = asdict(EnvConfig(hidden_size=8, action=ACTION))
    return checkpoint.save(
        params, path, network=config.metadata(), env=env, stage=stage, steps=1, metadata={}
    )


def pd_files(folder: Path) -> None:
    """The three controllers of the repository."""
    source = Path(opponents.__file__).parent / "weights/pd"
    folder.mkdir(parents=True)
    for file in source.glob("*.pd.json"):
        (folder / file.name).write_text(file.read_text())


@pytest.mark.unit
def test_film_mlp_opponent_matches_its_solo_controller(tmp_path: Path) -> None:
    """A knob MLP keeps its own knob encoding and FiLM layers in the pool."""
    rng, knob = np.random.default_rng(3), ObsConfig(knob_frequencies=1)

    def dense(a: int, b: int) -> dict:
        return dict(
            kernel=rng.normal(0, 0.1, (a, b)).astype(np.float32),
            bias=rng.normal(0, 0.1, b).astype(np.float32),
        )

    actor = dict(params=dict(hidden_0=dense(52, 7), film_0=dense(3, 14), hidden_1=dense(7, 8)))
    stats = running_statistics.init_state(specs.Array((52,), jnp.float32)).replace(
        std=jnp.linspace(0.5, 2, 52)
    )
    (tmp_path / "m.pkl").write_bytes(pickle.dumps(jax.device_get((stats, actor, {}))))
    document = dict(
        env=dict(obs=dict(n_gates=2, n_obstacles=4, knob_frequencies=1), action=asdict(ACTION)),
        network=dict(
            policy_layers=[7],
            value_layers=[7],
            activation="tanh",
            distribution="tanh_normal",
            noise_scale=1.0,
            film=True,
        ),
        freq=50,
        stage="race",
        thrust_min=ACTION.thrust_min,
        thrust_max=ACTION.thrust_max,
    )
    (tmp_path / "m.json").write_text(json.dumps(document))
    model = opponents.load(tmp_path / "m.pkl")
    bank = dict(
        mean=stats.mean[None], std=stats.std[None], actor=jax.tree.map(lambda x: x[None], actor)
    )
    a, obs = jnp.array([0.0, 0.3, 1.0]), jax.random.normal(jax.random.PRNGKey(0), (3, 57))
    carry = (jnp.zeros((3, 8)), jnp.zeros((3, 8)))
    _, action = opponents.predict_bank(
        model, bank, jnp.zeros(3, jnp.int32), obs, carry, jax.random.PRNGKey(0), True, a
    )
    layers = [actor["params"][f"hidden_{i}"] for i in (0, 1)]
    expected = policy_mean_action(
        dict(mean=stats.mean, std=stats.std, layers=layers, film=[actor["params"]["film_0"]]),
        jnp.concatenate([obs[:, :49], knob_features(a, knob)], axis=1),
        "tanh",
        3,
    )
    np.testing.assert_allclose(action, expected, atol=2e-6)


@pytest.mark.unit
def test_mix_gives_every_kind_its_share(tmp_path: Path) -> None:
    """Shares belong to kinds, not files; kinds without members leave theirs to the others."""
    model = knob_lstm(tmp_path / "solo.pkl")
    pd_files(tmp_path / "weights/pd")
    knob_lstm(tmp_path / "weights/ippo.pkl", stage="multi")
    mix = dict(pd=0.3, solo=0.2, ippo=0.1, history=0.4)
    pool = League(
        str(tmp_path / "solo.pkl"),
        model["network"],
        model["env"]["action"],
        tmp_path / "league",
        8,
        weights_dir=tmp_path / "weights",
        mix=mix,
    )
    kinds = [entry["kind"] for entry in pool.entries]
    assert sorted(kinds) == ["ippo", "pd", "pd", "pd", "solo"]

    def shares() -> dict:
        p = np.asarray(pool.probabilities(pool.packed()))
        return {k: p[[i for i, e in enumerate(pool.entries) if e["kind"] == k]].sum() for k in mix}

    before = shares()
    assert before["history"] == 0
    np.testing.assert_allclose(
        [before[k] for k in ("pd", "solo", "ippo")], [1 / 2, 1 / 3, 1 / 6], rtol=1e-5
    )
    knob_lstm(tmp_path / "snapshot.pkl", stage="multi")
    pool.add(str(tmp_path / "snapshot.pkl"))
    after = shares()
    np.testing.assert_allclose([after[k] for k in mix], list(mix.values()), rtol=1e-5)
    with pytest.raises(ValueError, match="mix"):
        League(
            str(tmp_path / "solo.pkl"),
            model["network"],
            model["env"]["action"],
            tmp_path / "bad",
            8,
            weights_dir=tmp_path / "weights",
            mix=dict(mlp=1.0),
        )


@pytest.mark.unit
@pytest.mark.parametrize("route", opponents.pd.ROUTES)
def test_pd_routes_keep_clear_of_poles_and_follow_the_knob(route: str) -> None:
    """Every route crosses the 23 gate centres and stays away from the nominal poles."""
    points = opponents.pd.plan_route(TRACK, route)
    gates = np.array([g["pos"] for g in TRACK.gates])[np.abs(TRACK.gate_order) - 1]
    nodes = points[np.arange(1, len(gates) + 1) * opponents.pd.NODES]
    np.testing.assert_allclose(nodes, gates, atol=0.02)
    poles = np.array([o["pos"] for o in TRACK.obstacles])[:, None, :2]
    assert np.linalg.norm(points[None, :, :2] - poles, axis=-1).min() > 0.25


@pytest.mark.unit
def test_race_gives_both_drones_their_own_knob(tmp_path: Path) -> None:
    """64D learner, opponent a from its range and constant in a race, no waiting on the ground."""
    model = knob_lstm(tmp_path / "solo.pkl")
    pd_files(tmp_path / "weights/pd")
    network = NetworkConfig((16,), (16,), hidden_size=8, knob="append_film")
    pool = League(
        str(tmp_path / "solo.pkl"),
        model["network"],
        model["env"]["action"],
        tmp_path / "league",
        6,
        weights_dir=tmp_path / "weights",
        mix=dict(pd=1.0),
    )
    cfg = EnvConfig(
        hidden_size=8,
        action=ActionConfig(80, 80, 70),
        obs=ObsConfig(knob_frequencies=3),
        multi_reward=rewards.multi_preset("competitive_sparse"),
        aggressiveness=AggressivenessConfig(redraw_prob=1.0, opponent_range=(0.2, 0.4)),
    )
    with pytest.raises(ValueError, match="knob"):
        MultiRaceEnv(2, replace(cfg, sim_to_real=SimToRealConfig("residual")), pool, None)
    nets = network.factory()(network.observation_dim, 4)
    env = MultiRaceEnv(4, cfg, pool, nets, device="cpu")
    try:
        state = env.reset(jax.random.split(jax.random.PRNGKey(0), 4))
        assert state.obs.shape == (4, 64)
        first = state.info["aggressiveness"]
        assert ((first[:, 1] >= 0.2) & (first[:, 1] <= 0.4)).all()
        np.testing.assert_allclose(state.obs[:, 57], first[:, 0])
        step = jax.jit(env.step)
        hover = jnp.zeros((4, 4))
        for _ in range(5):
            state = step(state, hover)
        assert not state.done.any()
        second = state.info["aggressiveness"]
        np.testing.assert_array_equal(second[:, 1], first[:, 1])
        assert (second[:, 0] != first[:, 0]).any()
        assert float(state.metrics["active_steps"].sum()) == 4
        state, idle = env.reset(jax.random.split(jax.random.PRNGKey(0), 4)), hover.at[:, 3].set(-1)
        for _ in range(49):
            state = step(state, idle)
        assert not state.done.any()
        state = step(state, idle)
        assert state.metrics["takeoff_failure"].all() and state.done.all()
        assert (state.reward < -19).all()
    finally:
        env.close()
