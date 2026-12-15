"""Standalone recurrent deployment agrees with training across stateful control calls."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization
from ml_collections import ConfigDict

from lsy_drone_racing.control.rl_race_multi.controller import RaceController
from lsy_drone_racing.control.rl_race_multi.env_wrapper.actions import ActionConfig, to_command
from lsy_drone_racing.control.rl_race_multi.env_wrapper.observations import ObsConfig, encode
from lsy_drone_racing.control.rl_race_multi.network import NetworkConfig, zeros


def observations():
    return dict(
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


@pytest.fixture
def bundle(tmp_path):
    def create(solo=True, hidden=8):
        architecture = NetworkConfig((16, 12), (16,), hidden_size=hidden)
        networks = architecture.factory()(57, 4)
        actor = networks.policy_network.init(jax.random.PRNGKey(5))
        stats = SimpleNamespace(mean=jnp.linspace(-1, 1, 57), std=jnp.linspace(0.1, 2, 57))
        action = ActionConfig(
            roll_limit_deg=80, pitch_limit_deg=80, thrust_min=0.085, thrust_max=0.8
        )
        (tmp_path / "policy.msgpack").write_bytes(
            serialization.msgpack_serialize(
                jax.device_get(dict(actor=actor, mean=stats.mean, std=stats.std))
            )
        )
        (tmp_path / "config.json").write_text(
            json.dumps(
                dict(
                    format_version=3,
                    network=architecture.metadata(),
                    solo=solo,
                    freq=50,
                    obs=dict(n_gates=2, n_obstacles=4),
                    action=vars(action),
                )
            )
        )
        return tmp_path, networks, actor, stats, action

    return create


@pytest.mark.parametrize("solo", [True, False])
@pytest.mark.parametrize("multi", [True, False])
@pytest.mark.parametrize("rank,frequency,hidden", [(0, 50, 8), (1, 100, 12)])
def test_recurrent_deploy_matches_training_over_time_and_reset(
    bundle, solo, multi, rank, frequency, hidden
):
    path, networks, actor, stats, action_cfg = bundle(solo, hidden)
    raw = observations()
    initial = raw if multi else {key: value[rank] for key, value in raw.items()}
    if multi:
        config = ConfigDict(
            dict(
                controller=[dict(model_dir=str(path))] * 2,
                env=dict(kwargs=[dict(freq=frequency, control_mode="attitude")] * 2),
            )
        )
    else:
        config = ConfigDict(
            dict(
                controller=dict(model_dir=str(path)),
                env=dict(freq=frequency, control_mode="attitude"),
            )
        )
    controller = RaceController(initial, dict(rank=rank), config)
    expected_carry, previous = zeros((1,), hidden), jnp.zeros((1, 4))
    first = None
    for step in range(8):
        current = {key: value.copy() for key, value in raw.items()}
        current["pos"][rank, 0] += 0.05 * step
        if step >= 2:
            current["pos"][1 - rank, 2] = -1  # Opponent is disabled mid-flight.
        observation = current if multi else {key: value[rank] for key, value in current.items()}
        if step % (frequency // 50) == 0:
            ego = {key: jnp.asarray(value[rank])[None] for key, value in current.items()}
            opponent, presence = None, None
            if multi and not solo:
                opponent = {
                    key: jnp.asarray(value[1 - rank])[None] for key, value in current.items()
                }
                presence = jnp.array([current["pos"][1 - rank, 2] >= 0])
            features = encode(ego, previous, ObsConfig(), opponent, presence)
            expected_carry, logits = networks.policy_network.apply(
                stats, actor, features, expected_carry
            )
            previous = jnp.tanh(logits[..., :4])
            expected = np.asarray(to_command(previous, action_cfg)[0])
        command = controller.compute_control(observation)
        np.testing.assert_allclose(command, expected, atol=2e-6)
        np.testing.assert_allclose(controller._previous, previous, atol=2e-6)
        for actual, wanted in zip(controller._carry, expected_carry, strict=True):
            np.testing.assert_allclose(actual, wanted, atol=2e-6)
        if first is None:
            first = command.copy()
    controller.reset()
    np.testing.assert_allclose(controller.compute_control(initial), first, atol=2e-6)
    assert controller.step_callback() is False


def test_deployed_recurrent_controller_runs_when_brax_import_is_blocked(bundle):
    path, *_ = bundle()
    code = """
import importlib.abc
import json
import sys
class NoBrax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "brax" or fullname.startswith("brax."):
            raise ImportError("Brax is unavailable in deployment")
sys.meta_path.insert(0, NoBrax())
from ml_collections import ConfigDict
from lsy_drone_racing.control.rl_race_multi.controller import RaceController
import numpy as np
raw = {k: np.asarray(v) for k, v in json.loads(sys.argv[2]).items()}
config = ConfigDict(dict(controller=dict(model_dir=sys.argv[1]), env=dict(freq=50, control_mode="attitude")))
controller = RaceController(raw, {}, config)
for _ in range(3):
    assert np.isfinite(controller.compute_control(raw)).all()
assert not any(k == "brax" or k.startswith("brax.") for k in sys.modules)
"""
    raw = {key: value[0].tolist() for key, value in observations().items()}
    subprocess.run(
        [sys.executable, "-c", code, str(path), json.dumps(raw)],
        env=dict(os.environ, JAX_PLATFORMS="cpu"),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("legacy", [False, True])
def test_real_multi_loop_preserves_rl_opponent_observations(
    bundle: Callable[..., tuple], monkeypatch: pytest.MonkeyPatch, rank: int, legacy: bool
) -> None:
    """Exercise the real launcher loop with fake ROS/radio and a real recurrent actor."""
    import importlib.util
    from pathlib import Path

    raw = observations()
    path, networks, actor, stats, action_cfg = bundle(solo=False)
    received = []

    class CheckedRaceController(RaceController):
        def __init__(self, obs: dict, info: dict, config: ConfigDict) -> None:
            super().__init__(obs, info, config)
            assert self.rank == rank

        def compute_control(self, obs: dict, info: dict) -> np.ndarray:
            assert info == {"rank": rank}
            return super().compute_control(obs, info)

    class LegacyController:
        def __init__(self, obs: dict, info: dict, config: ConfigDict) -> None:
            assert info == {"rank": rank}

        def compute_control(self, obs: dict, info: dict) -> np.ndarray:
            assert info == {"rank": rank}
            np.testing.assert_array_equal(obs["pos"], raw["pos"][rank])
            return np.zeros(4, np.float32)

        def step_callback(self, *args: object) -> None:
            pass

    class FakeEnv:
        unwrapped = property(lambda self: self)

        def reset(self, **kwargs: object) -> tuple[dict, dict]:
            return raw, {}

        def obs(self) -> dict:
            return raw

        def info(self) -> dict:
            return {}

        def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
            assert action.shape == (4,) and np.isfinite(action).all()
            received.append(action)
            return raw, 0.0, True, False, {}

        def close(self) -> None:
            pass

    node = SimpleNamespace(destroy_node=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "rclpy",
        SimpleNamespace(
            init=lambda: None, create_node=lambda _: node, ok=lambda: True, shutdown=lambda: None
        ),
    )
    script = Path(__file__).resolve().parents[2] / "scripts/multi_deploy.py"
    spec = importlib.util.spec_from_file_location("multi_deploy_offline_test", script)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher.gymnasium, "make", lambda *a, **kw: FakeEnv())
    monkeypatch.setattr(
        launcher, "load_controller", lambda _: LegacyController if legacy else CheckedRaceController
    )
    config = ConfigDict(
        dict(
            controller=[dict(file="rl_race_multi_controller.py", model_dir=str(path))] * 2,
            deploy=dict(
                connection="radio",
                drones=[{}, {}],
                check_drone_start_pos=False,
                check_race_track=True,
                real_track_objects=True,
            ),
            env=dict(
                kwargs=[dict(freq=50, sensor_range=0.7, control_mode="attitude")] * 2,
                track={},
                randomizations={},
            ),
            sim=dict(dynamics="first_principles"),
        )
    )
    launcher.control_loop(rank, config, SimpleNamespace(wait=lambda **kw: None))
    assert len(received) == 1
    if not legacy:
        ego = {key: jnp.asarray(value[rank])[None] for key, value in raw.items()}
        opponent = {key: jnp.asarray(value[1 - rank])[None] for key, value in raw.items()}
        features = encode(ego, jnp.zeros((1, 4)), ObsConfig(), opponent, jnp.array([True]))
        _, logits = networks.policy_network.apply(
            stats, actor, features, zeros((1,), networks.hidden_size)
        )
        expected = to_command(jnp.tanh(logits[..., :4]), action_cfg)[0]
        np.testing.assert_allclose(received[0], expected, atol=2e-6)
