"""Exported rl_race policies reproduce Brax's deterministic action and run in the controller."""

import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from lsy_drone_racing.control.rl_race.controller import load_policy, policy_mean_action
from lsy_drone_racing.control.rl_race.export import policy_arrays
from lsy_drone_racing.control.rl_race.network import NetworkConfig
from lsy_drone_racing.control.rl_race.optim import separate_lr

OBS, ACT, KNOB = 56, 4, 7


def _random_params(seed: int = 0) -> tuple:
    """FiLM PPO parameters with a non-trivial normalizer and nonzero FiLM, as saved by train.py."""
    network = NetworkConfig((32, 32), (32,), "swish", film=True).factory(KNOB)(
        OBS, ACT, preprocess_observations_fn=running_statistics.normalize
    )
    key = jax.random.PRNGKey(seed)
    normalizer = running_statistics.init_state(jax.ShapeDtypeStruct((OBS,), jnp.float32))
    batch = jax.random.normal(key, (256, OBS)) * 3 + 1
    normalizer = running_statistics.update(normalizer, batch)
    policy = network.policy_network.init(key)
    # Trained FiLM layers are nonzero; the zero initialization would hide forward mismatches.
    leaves, tree = jax.tree.flatten(policy)
    keys = jax.random.split(key, len(leaves))
    policy = jax.tree.unflatten(
        tree, [x + 0.3 * jax.random.normal(k, x.shape) for x, k in zip(leaves, keys, strict=True)]
    )
    value = network.value_network.init(key)
    return network, (normalizer, policy, value)


@pytest.mark.integration
def test_controller_forward_matches_brax_deterministic_policy(tmp_path: Path):
    network, params = _random_params()
    inference = ppo_networks.make_inference_fn(network)(params, deterministic=True)
    obs = jax.random.normal(jax.random.PRNGKey(7), (16, OBS)) * 2
    expected, _ = inference(obs, jax.random.PRNGKey(0))
    from flax import serialization

    (tmp_path / "policy.msgpack").write_bytes(
        serialization.msgpack_serialize(policy_arrays(params))
    )
    (tmp_path / "config.json").write_text(
        '{"format_version": 3, "action_order": ["roll", "pitch", "yaw", "thrust"], '
        '"action_dim": 4, "observation_dim": 56}'
    )
    _, arrays = load_policy(tmp_path)
    assert len(arrays["film"]) == 2
    ours = policy_mean_action(jax.tree.map(jnp.asarray, arrays), obs, "swish", KNOB)
    np.testing.assert_allclose(np.asarray(ours), np.asarray(expected), atol=1e-5)


@pytest.mark.integration
def test_saved_params_roundtrip_through_pickle(tmp_path: Path):
    _, params = _random_params(1)
    path = tmp_path / "p.pkl"
    path.write_bytes(pickle.dumps(jax.device_get(params)))
    loaded = pickle.loads(path.read_bytes())
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(loaded), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert separate_lr(1e-4, 1e-4) is not None


def test_controller_never_ends_episode_early():
    """The base Controller.step_callback returns True (finish after one step); ours must not."""
    from lsy_drone_racing.control.rl_race.controller import RaceController

    assert RaceController.step_callback(None, None, {}, 0.0, False, False, {}) is False


def test_old_export_rejected_explicitly(tmp_path: Path):
    (tmp_path / "config.json").write_text('{"action_dim": 3}')
    with pytest.raises(ValueError, match="Incompatible export"):
        load_policy(tmp_path)


@pytest.mark.parametrize("parent", [False, True])
def test_export_cannot_delete_source_run(tmp_path: Path, parent: bool):
    from lsy_drone_racing.control.rl_race.export import export

    run = tmp_path / "run"
    run.mkdir()
    checkpoint = run / "important.pkl"
    checkpoint.write_bytes(b"keep")
    with pytest.raises(ValueError, match="source run"):
        export(str(run), destination=str(tmp_path if parent else run), overwrite=True)
    assert checkpoint.read_bytes() == b"keep"


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("frequency", [50, 100])
def test_exported_mlp_selects_own_rank_model_and_holds_50hz_actions(tmp_path, rank, frequency):
    from flax import serialization
    from ml_collections import ConfigDict

    from lsy_drone_racing.control.rl_race.controller import RaceController
    from lsy_drone_racing.control.rl_race.env_wrapper.actions import ActionConfig, to_command
    from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, encode

    action = dict(
        roll_limit_deg=80, pitch_limit_deg=80, yaw_limit_deg=70, thrust_min=0.085, thrust_max=0.8
    )
    directories = []
    for seed in [4, 9]:
        _, params = _random_params(seed)
        directory = tmp_path / str(seed)
        directory.mkdir()
        (directory / "policy.msgpack").write_bytes(
            serialization.msgpack_serialize(policy_arrays(params))
        )
        (directory / "config.json").write_text(
            json.dumps(
                dict(
                    format_version=3,
                    action_order=["roll", "pitch", "yaw", "thrust"],
                    action_dim=4,
                    observation_dim=56,
                    obs=dict(n_gates=2, n_obstacles=4),
                    action=action,
                    network=dict(activation="swish"),
                    freq=50,
                )
            )
        )
        directories.append(directory)
    raw = dict(
        pos=np.array([[0.4, -1.0, 0.1], [0.6, -0.8, 0.2]], np.float32),
        quat=np.tile(np.array([0, 0, 0, 1], np.float32), (2, 1)),
        vel=np.array([[1, 0, 0], [0, 1, 0]], np.float32),
        ang_vel=np.zeros((2, 3), np.float32),
        n_gates_passed=np.array([0, 1], np.int32),
        gate_sequence=np.tile(np.array([0, 1]), (2, 1)),
        gate_sequence_direction=np.ones((2, 2), np.float32),
        gates_pos=np.tile(np.array([[1, 0, 1], [2, 1, 1]], np.float32), (2, 1, 1)),
        gates_quat=np.tile(np.array([0, 0, 0, 1], np.float32), (2, 2, 1)),
        obstacles_pos=np.ones((2, 4, 3), np.float32),
    )
    config = ConfigDict(
        dict(
            controller=[dict(model_dir=str(d), aggressiveness=0.7) for d in directories],
            env=dict(kwargs=[dict(freq=frequency, control_mode="attitude")] * 2),
        )
    )
    controller = RaceController(raw, dict(rank=rank), config)
    ego = {key: jnp.asarray(value[rank])[None] for key, value in raw.items()}
    _, arrays = load_policy(directories[rank])
    features = encode(ego, jnp.zeros((1, 4)), jnp.array([0.7]), ObsConfig())
    expected_action = policy_mean_action(jax.tree.map(jnp.asarray, arrays), features, "swish", KNOB)
    expected = to_command(expected_action, ActionConfig(**action))[0]
    command = controller.compute_control(raw)
    np.testing.assert_allclose(command, expected, atol=1e-6)
    if frequency == 100:
        changed = dict(raw, pos=raw["pos"] + 0.2)
        previous = np.asarray(controller._previous)
        np.testing.assert_array_equal(controller.compute_control(changed), command)
        np.testing.assert_array_equal(controller._previous, previous)
    controller.reset()
    np.testing.assert_allclose(controller.compute_control(raw), command, atol=1e-6)
    # The same export retains its original single-drone inference behavior.
    single = {key: value[rank] for key, value in raw.items()}
    solo_config = ConfigDict(
        dict(
            controller=dict(model_dir=str(directories[rank]), aggressiveness=0.7),
            env=dict(freq=50, control_mode="attitude"),
        )
    )
    solo = RaceController(single, {}, solo_config)
    np.testing.assert_allclose(solo.compute_control(single), expected, atol=1e-6)
    # The knob can change between control steps; the controller then follows the new level.
    solo.reset()
    solo.aggressiveness = 0.0
    assert not np.allclose(solo.compute_control(single), expected, atol=1e-4)


@pytest.mark.parametrize("kind", ["mlp", "lstm"])
def test_replacing_active_export_preserves_candidate_archives(tmp_path, kind):
    from dataclasses import asdict

    from lsy_drone_racing.control.rl_race import export as mlp_export
    from lsy_drone_racing.control.rl_race_multi import checkpoint
    from lsy_drone_racing.control.rl_race_multi import export as lstm_export
    from lsy_drone_racing.control.rl_race_multi.env_wrapper.env import EnvConfig
    from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    if kind == "mlp":
        _, params = _random_params()
        (run / "checkpoints/race_final.pkl").write_bytes(pickle.dumps(jax.device_get(params)))
        (run / "race_config.json").write_text(
            json.dumps(
                dict(
                    env=dict(
                        obs=dict(n_gates=2, n_obstacles=4),
                        action=dict(roll_limit_deg=80, pitch_limit_deg=80, yaw_limit_deg=70),
                    ),
                    thrust_min=0.085,
                    thrust_max=0.8,
                    freq=50,
                    network=dict(activation="swish"),
                )
            )
        )
        exporting = mlp_export.export
    else:
        config = NetworkConfig((16,), (16,), hidden_size=8)
        nets = config.factory()(57, 4)
        params = (
            running_statistics.init_state(jax.ShapeDtypeStruct((57,), jnp.float32)),
            nets.policy_network.init(jax.random.PRNGKey(1)),
            nets.value_network.init(jax.random.PRNGKey(2)),
        )
        checkpoint.save(
            params,
            run / "checkpoints/race_final.pkl",
            network=config.metadata(),
            env=asdict(EnvConfig(hidden_size=8)),
            stage="race",
            steps=4,
        )
        exporting = lstm_export.export
    target = tmp_path / "deploy_model"
    archived = target / "candidates/keep/policy.msgpack"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"preserved candidate")
    with pytest.raises(FileExistsError):
        exporting(str(run), stage="race", destination=str(target))
    exporting(str(run), stage="race", destination=str(target), overwrite=True)
    assert archived.read_bytes() == b"preserved candidate"
    assert (target / "config.json").is_file() and (target / "policy.msgpack").is_file()
