"""Multi deployment recording keeps per-drone streams and full opponent observations."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fire
import numpy as np
import pytest

from lsy_drone_racing.utils import load_config
from lsy_drone_racing.utils.onboard_log import OnboardLog, load_onboard_log
from tests.unit.utils.test_deploy_recorder import read_events


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch):
    """Use the real launcher with synchronous fake processes and no ROS/radio."""
    closed, calls, failure, legacy = [], [], [None], [False]
    node = SimpleNamespace(destroy_node=lambda: None)
    ros = SimpleNamespace(
        init=lambda: None, create_node=lambda _: node, ok=lambda: True, shutdown=lambda: None
    )
    monkeypatch.setitem(sys.modules, "rclpy", ros)
    from scripts import multi_deploy

    monkeypatch.setattr(multi_deploy, "rclpy", ros)

    class FakeEnv:
        gates = SimpleNamespace(pos=np.zeros((4, 3)), quat=np.zeros((4, 4)))
        obstacles = SimpleNamespace(pos=np.zeros((4, 3)))
        drone_parameters = {"thrust_max": 0.1}

        def __init__(self, rank: int):
            self.unwrapped = self
            self.rank = rank
            self.drone_name = f"cf{10 + rank * 10}"
            self.raw = {
                "pos": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),
                "quat": np.tile(np.array([0, 0, 0, 1], np.float32), (2, 1)),
                "n_gates_passed": np.zeros(2, np.int32),
                "gate_sequence": np.zeros((2, 23), np.int32),
            }
            self.onboard = None
            self.drone = SimpleNamespace(
                _ros_connector=SimpleNamespace(
                    tf_pos={self.drone_name: self.raw["pos"][rank].copy()},
                    tf_quat={self.drone_name: self.raw["quat"][rank].copy()},
                ),
                start_onboard_log=self.start_onboard_log,
            )

        def start_onboard_log(self, path: Path):
            self.onboard = OnboardLog(path, period_ms=10)
            self.onboard.open()

        def reset(self, **kwargs: Any) -> tuple:
            return self.raw, {}

        def obs(self) -> dict:
            return self.raw

        def info(self) -> dict:
            return {}

        def emit(self, kind: str, **payload: Any) -> None:
            callback = getattr(self.drone, "record_event", None)
            if callback:
                callback(kind, **payload)

        def step(self, action: np.ndarray) -> tuple:
            self.emit("attitude_command_sent", collective_pwm=12345)
            if self.onboard:
                self.onboard.append(10, 0, {"gyro.x": float(self.rank)})
            if failure[0]:
                raise failure[0]("interrupted flight")
            self.raw["n_gates_passed"][self.rank] = 23
            return self.raw, 0.0, True, False, {}

        def close(self):
            closed.append((self.rank, type(sys.exception())))
            self.emit("emergency_stop_sent")
            if self.onboard:
                self.onboard.close()

    class FakeController:
        def __init__(self, obs: dict, info: dict, config: Any):
            self.multi = not legacy[0]
            self.rank = info["rank"]

        def enable_deployment_recording(self, obs: dict) -> dict:
            return dict(actor="fake-test-actor")

        def deployment_diagnostics(self) -> dict:
            return dict(normalized_action=[0, 0, 0, 0])

        def compute_control(self, obs: dict, info: dict) -> np.ndarray:
            assert info == {"rank": self.rank}
            assert obs["pos"].shape == ((3,) if legacy[0] else (2, 3))
            calls.append(info["rank"])
            # The recorder must copy the full input before a controller can mutate it.
            obs["pos"][:] = 99
            return np.array([0, 0, 0, 0.3], np.float32)

        def step_callback(self, *args: Any) -> bool:
            return False

    class FakeProcess:
        def __init__(self, target: Any, args: tuple):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

        def is_alive(self) -> bool:
            return False

    context = SimpleNamespace(
        Barrier=lambda _: SimpleNamespace(wait=lambda **kw: None), Process=FakeProcess
    )
    monkeypatch.setattr(multi_deploy.mp, "get_context", lambda _: context)
    monkeypatch.setattr(multi_deploy.gymnasium, "make", lambda *a, **kw: FakeEnv(kw["rank"]))
    monkeypatch.setattr(multi_deploy, "load_controller", lambda _: FakeController)
    return multi_deploy, closed, calls, failure, legacy


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("failure", [None, KeyboardInterrupt, RuntimeError])
def test_multi_logs_and_cleanup(
    deployment, tmp_path: Path, rank: int, legacy: bool, failure: type[BaseException] | None
):
    launcher, closed, calls, failures, legacy_mode = deployment
    failures[0], legacy_mode[0] = failure, legacy
    config_path = Path(__file__).resolve().parents[3] / "config/multi_level2_RL.toml"
    config = load_config(config_path)
    barrier = SimpleNamespace(wait=lambda **kw: None)
    arguments = dict(
        record=True, onboard_log=True, output_dir=str(tmp_path), config_path=str(config_path)
    )
    if failure:
        with pytest.raises(failure, match="interrupted flight"):
            launcher.control_loop(rank, config, barrier, **arguments)
    else:
        launcher.control_loop(rank, config, barrier, **arguments)
    folder = tmp_path / f"drone_{rank}"
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["rank"] == rank and metadata["onboard_log"]
    events = read_events(folder)
    observation = next(e for e in events if e["kind"] == "observation")
    for event in events:
        if event["kind"] in {"reset", "observation", "transition"}:
            assert event["info"] == {}
    np.testing.assert_allclose(observation["full_obs"]["pos"], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    assert np.shape(observation["obs"]["pos"]) == ((3,) if legacy else (2, 3))
    for kind in ["attitude_command_sent", "emergency_stop_sent", "policy_metadata", "policy"]:
        assert any(e["kind"] == kind for e in events)
    assert any(e["kind"] == "exception" for e in events) == bool(failure)
    assert events[-1]["kind"] == "cleanup_end"
    assert closed == [(rank, failure or type(None))] and calls == [rank]
    assert json.loads((folder / "summary.json").read_text())["complete"]
    metadata, samples = load_onboard_log(folder / "onboard.jsonl")
    assert metadata["complete"] and samples["gyro.x"]["value"].tolist() == [rank]


@pytest.mark.parametrize("flag", ["--log", "-log"])
def test_cli_log_enables_both_streams_per_drone(deployment, tmp_path: Path, flag: str):
    launcher, closed, calls, *_ = deployment
    output = tmp_path / "race"
    fire.Fire(
        launcher.main, command=["--config=multi_level2_RL.toml", flag, f"--output_dir={output}"]
    )
    assert calls == [0, 1] and len(closed) == 2
    for rank in [0, 1]:
        folder = output / f"drone_{rank}"
        assert (folder / "onboard.jsonl").is_file()
        assert (folder / "events.jsonl").is_file()
        assert json.loads((folder / "summary.json").read_text())["complete"]


def test_existing_output_refused_before_hardware(deployment, tmp_path: Path):
    launcher, closed, calls, *_ = deployment
    with pytest.raises(FileExistsError):
        launcher.main(config="multi_level2_RL.toml", log=True, output_dir=str(tmp_path))
    assert calls == closed == []


def test_logging_disabled_creates_no_files(
    deployment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    launcher, closed, calls, *_ = deployment
    monkeypatch.chdir(tmp_path)
    launcher.main(config="multi_level2_RL.toml")
    assert len(closed) == 2 and calls == [0, 1]
    assert not list(tmp_path.iterdir())


def test_host_recording_only(deployment, tmp_path: Path):
    launcher, *_ = deployment
    output = tmp_path / "race"
    launcher.main(config="multi_level2_RL.toml", record=True, output_dir=str(output))
    for rank in [0, 1]:
        assert (output / f"drone_{rank}/events.jsonl").is_file()
        assert not (output / f"drone_{rank}/onboard.jsonl").exists()
