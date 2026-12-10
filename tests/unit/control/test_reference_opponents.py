"""Independent controller sampling, portable restoration and live batched dispatch."""

import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from brax.training.acme import running_statistics, specs

from lsy_drone_racing.control.rl_race_multi import checkpoint
from lsy_drone_racing.control.rl_race_multi.env_wrapper.actions import ActionConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
from lsy_drone_racing.control.rl_race_multi.env_wrapper.multi import MultiRaceEnv
from lsy_drone_racing.control.rl_race_multi.env_wrapper.sim_to_real_wrapper import SimToRealConfig
from lsy_drone_racing.control.rl_race_multi.league import League
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig
from lsy_drone_racing.control.rl_race_multi.train import train


@pytest.fixture
def pool(tmp_path: Path) -> Any:
    net = NetworkConfig((16,), (16,), hidden_size=8)
    nets = net.factory()(57, 4)
    params = (
        running_statistics.init_state(specs.Array((57,), jnp.float32)),
        nets.policy_network.init(jax.random.PRNGKey(1)),
        nets.value_network.init(jax.random.PRNGKey(2)),
    )
    cfg = EnvConfig(
        hidden_size=8,
        action=ActionConfig(
            80, 80, 70, thrust_min=0.08545052260160446, thrust_max=0.800000011920929
        ),
        sim_to_real=SimToRealConfig("none"),
    )
    primary = tmp_path / "solo.pkl"
    checkpoint.save(params, primary, network=net.metadata(), env=asdict(cfg), stage="race", steps=0)
    weights = tmp_path / "weights"
    weights.mkdir()
    for ref in ["hermite", "polyline"]:
        (weights / (ref + ".pd.json")).write_text(
            json.dumps(dict(reference=ref, speed=0.55, lookahead=0.18, kp=8.0, kd=4.0))
        )
    league = League(
        str(primary),
        net.metadata(),
        asdict(cfg.action),
        tmp_path / "league",
        capacity=8,
        weights_dir=weights,
    )
    return league, cfg, nets, params, tmp_path


def test_controller_share_stays_25_percent_when_history_is_added_and_restored(pool: Any):
    league, cfg, nets, params, tmp_path = pool
    packed = league.packed()
    prob = np.asarray(league.probabilities(packed))
    np.testing.assert_allclose(prob[:3], [0.75, 0.125, 0.125])
    history = tmp_path / "history.pkl"
    checkpoint.save(
        params, history, network=league.network, env=asdict(cfg), stage="multi", steps=100
    )
    assert league.add(history, solo=False)
    packed = league.packed()
    prob = np.asarray(league.probabilities(packed))
    np.testing.assert_allclose(prob[:4], [0.1875, 0.125, 0.125, 0.5625])
    sampled = np.asarray(league.sample(jax.random.PRNGKey(7), 20000))
    assert abs(np.isin(sampled, [1, 2]).mean() - 0.25) < 0.015
    restored = League(
        str(tmp_path / "solo.pkl"),
        league.network,
        league.action,
        tmp_path / "restored",
        capacity=8,
        manifest=str(league.directory / "manifest.json"),
    )
    np.testing.assert_allclose(restored.probabilities(restored.packed()), prob)
    assert [s["kind"] for s in restored.specs].count("pd") == 2


def test_live_controller_dispatch_is_jittable_and_tracks_cursor_per_world(pool: Any):
    league, cfg, nets, _, _ = pool
    env = MultiRaceEnv(2, cfg, league, nets, device="cpu")
    try:
        state = jax.jit(lambda k: env.reset(k, fixed_opponent=1))(
            jax.random.split(jax.random.PRNGKey(2), 2)
        )
        step = jax.jit(env.step)
        state = step(state, jnp.zeros((2, 4)))
        assert np.isfinite(np.asarray(state.obs)).all()
        memory = state.info["opponent_carry"][1]
        np.testing.assert_array_equal(memory[:, 2], 1)
        assert (np.asarray(memory[:, 5]) > 0).all()
        np.testing.assert_array_equal(state.info["opponent_index"], 1)
        # Independent reset clears the reference cursor as well as recurrent memory.
        from lsy_drone_racing.control.rl_race_multi.network import reset_carry

        reset = reset_carry(state.info["opponent_carry"], jnp.array([True, False]))
        np.testing.assert_array_equal(reset[1][0], 0)
        np.testing.assert_array_equal(reset[1][1], memory[1])
    finally:
        env.close()


def test_six_trial_grid_uses_valid_current_start_and_two_safe_reward_recipes():
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.rewards import multi_preset

    root = Path(__file__).resolve().parents[3]
    module = root / "lsy_drone_racing/control/rl_race_multi"
    sweep = yaml.safe_load((module / "sweeps/multi_residual_league.yaml").read_text())
    base = yaml.safe_load((root / sweep["parameters"]["config_file"]["value"]).read_text())
    experiments = sweep["parameters"]["experiment"]["values"]
    assert len(experiments) == sweep["run_cap"] == 6
    assert base["controller_opponent_fraction"] == 0.25
    assert base["multi_sim_to_real_nominal_prob"] == 0.2
    assert base["start_stage"] == base["end_stage"] == "multi"
    seen = set()
    for e in experiments:
        opts = {**base, **e}
        opts.pop("name")
        inspect.signature(train).bind(**opts)
        reward = multi_preset(opts["multi_reward"], **opts["multi_reward_overrides"])
        seen.add((reward.gate, opts["sim_to_real_max_tilt_deg"]))
        assert reward.time > reward.ranking / 2
        assert opts["batch_size"] * opts["num_minibatches"] % opts["num_envs"] == 0
    assert seen == {(gate, tilt) for gate in [0.0, 2.0] for tilt in [70.0, 80.0, 90.0]}
