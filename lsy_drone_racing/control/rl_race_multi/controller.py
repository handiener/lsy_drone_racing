"""Brax-free recurrent controller with a compiled observation-to-command path at 50 Hz.

Knob policies read ``controller.aggressiveness`` (default 0, most conservative);
``self.aggressiveness`` may also be changed between control steps.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from lsy_drone_racing.control.controller import Controller

from .env_wrapper.actions import ActionConfig, to_command
from .env_wrapper.observations import ObsConfig, encode
from .network import network_from_metadata, normalize, zeros


def load_policy(model_dir: Path) -> tuple:
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("format_version") != 3:
        raise ValueError("Expected recurrent export v3")
    dim = network_from_metadata(config["network"]).observation_dim
    arrays = serialization.msgpack_restore((model_dir / "policy.msgpack").read_bytes())
    if arrays["mean"].shape != (dim,) or arrays["std"].shape != (dim,):
        raise ValueError("Invalid recurrent normalizer dimensions")
    return config, arrays


class RaceController(Controller):
    def __init__(self, obs: dict, info: dict, config: object) -> None:
        super().__init__(obs, info, config)
        self.rank = int(info.get("rank", 0))
        entries = config.controller
        entry = entries[self.rank] if isinstance(entries, (list, tuple)) else entries
        path = Path(entry.get("model_dir", "deploy_model")).expanduser()
        if not path.is_absolute():
            path = Path(__file__).parent / path
        bundle, arrays = load_policy(path)
        self.solo = bundle["solo"]
        self.multi = np.asarray(obs["pos"]).ndim == 2
        mode = config.env.get("control_mode", None)
        if mode is None:
            mode = config.env.kwargs[self.rank]["control_mode"]
        if mode != "attitude":
            raise ValueError("Recurrent controller requires attitude mode")
        frequency = config.env.get("freq")
        if frequency is None:
            frequency = config.env.kwargs[self.rank]["freq"]
        frequency = int(frequency)
        if frequency < bundle["freq"] or frequency % bundle["freq"]:
            raise ValueError("Controller frequency must be an integer multiple of trained 50 Hz")
        self.period = frequency // bundle["freq"]
        architecture = network_from_metadata(bundle["network"])
        model = architecture.module(architecture.policy_layers, 8)
        stats = SimpleNamespace(mean=jnp.asarray(arrays["mean"]), std=jnp.asarray(arrays["std"]))
        actor = jax.tree.map(jnp.asarray, arrays["actor"])
        self.obs_cfg = ObsConfig(**bundle["obs"])
        action_cfg = ActionConfig(**bundle["action"])
        self.aggressiveness = float(entry.get("aggressiveness", 0.0))
        if not 0 <= self.aggressiveness <= 1:
            raise ValueError("controller.aggressiveness must lie in [0, 1]")

        def predict(observation, previous, carry, a):
            if self.multi:
                ego = {k: jnp.asarray(v)[self.rank][None] for k, v in observation.items()}
            else:
                ego = {k: jnp.asarray(v)[None] for k, v in observation.items()}
            opponent, presence = None, None
            if self.multi and not self.solo:
                opponent = {k: jnp.asarray(v)[1 - self.rank][None] for k, v in observation.items()}
                # Official environments warp disabled drones below ground.
                presence = (jnp.asarray(observation["pos"])[1 - self.rank, 2] >= 0)[None]
            features = encode(ego, previous, self.obs_cfg, opponent, presence, a[None])
            carry, logits = model.apply(actor, normalize(features, stats), carry)
            action = jnp.tanh(logits[..., :4])
            return carry, action, to_command(action, action_cfg)[0]

        self._predict = jax.jit(predict)
        self.hidden_size = architecture.hidden_size
        self.episode_reset()
        knob = jnp.float32(self.aggressiveness)
        self._predict(obs, self._previous, self._carry, knob)[2].block_until_ready()

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        if self._calls % self.period == 0:
            self._carry, self._previous, command = self._predict(
                obs, self._previous, self._carry, jnp.float32(self.aggressiveness)
            )
            self._command = np.asarray(command, np.float32)
        self._calls += 1
        return self._command.copy()

    def episode_reset(self) -> None:
        self._carry = zeros((1,), self.hidden_size)
        self._previous = jnp.zeros((1, 4))
        self._command = np.zeros(4, np.float32)
        self._calls = 0

    def step_callback(self, *args, **kwargs) -> bool:
        return False

    def reset(self) -> None:
        self.episode_reset()
