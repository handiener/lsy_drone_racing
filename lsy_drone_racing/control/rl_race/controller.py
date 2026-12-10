"""Competition controller for exported ``rl_race`` policies (four-action absolute attitude).

Loads ``deploy_model/`` next to this file (or ``controller.model_dir`` from the level config),
encodes the official observation exactly as in training, and applies the deterministic action.
The aggressiveness knob comes from ``controller.aggressiveness`` (default 0, most conservative);
``self.aggressiveness`` may also be changed between control steps. Requires only jax/flax.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from lsy_drone_racing.control.controller import Controller
from lsy_drone_racing.control.rl_race.env_wrapper.actions import (
    ACTION_ORDER,
    ACTION_SIZE,
    ActionConfig,
    to_command,
)
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, encode

ACTIVATIONS = {"swish": jax.nn.swish, "elu": jax.nn.elu, "relu": jax.nn.relu, "tanh": jnp.tanh}


def policy_mean_action(
    policy: dict[str, Any], features: jax.Array, activation: str, knob_size: int
) -> jax.Array:
    """Brax ``tanh_normal`` mode: normalize, MLP with optional FiLM, tanh of the mean half."""
    act = ACTIVATIONS[activation]
    x = (features - policy["mean"]) / policy["std"]
    knob = x[..., -knob_size:]
    layers, film = policy["layers"], policy["film"]
    for index, layer in enumerate(layers):
        x = x @ layer["kernel"] + layer["bias"]
        if index < len(layers) - 1:
            if film:
                gamma, beta = jnp.split(knob @ film[index]["kernel"] + film[index]["bias"], 2, -1)
                x = x * (1.0 + gamma) + beta
            x = act(x)
    loc, _ = jnp.split(x, 2, axis=-1)
    return jnp.tanh(loc)


def load_policy(model_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the export's config and its arrays (layers as a list of dicts)."""
    config = json.loads((model_dir / "config.json").read_text())
    if (
        config.get("format_version") != 3
        or config.get("action_order") != list(ACTION_ORDER)
        or config.get("action_dim") != 4
    ):
        raise ValueError("Incompatible export: retrain and export the aggressiveness format v3")
    arrays = serialization.msgpack_restore((model_dir / "policy.msgpack").read_bytes())
    for name in ("layers", "film"):
        stack = arrays.get(name) or []
        if isinstance(stack, dict):  # msgpack stores lists as {"0": ..., "1": ...}
            stack = [stack[key] for key in sorted(stack, key=int)]
        arrays[name] = list(stack)
    if arrays["mean"].shape != (config["observation_dim"],) or arrays["layers"][-1][
        "bias"
    ].shape != (8,):
        raise ValueError("Export observation or action dimensions do not match format v3")
    return config, arrays


class RaceController(Controller):
    """Deterministic exported policy behind the official controller interface."""

    def __init__(self, obs: dict, info: dict, config: Any) -> None:
        """Load the export and compile the policy before the timed control loop."""
        super().__init__(obs, info, config)
        self.rank = int(info.get("rank", 0))
        self.multi = np.asarray(obs["pos"]).ndim == 2
        entries = config.controller
        entry = entries[self.rank] if isinstance(entries, (list, tuple)) else entries
        mode = config.env.get("control_mode")
        if mode is None:
            mode = config.env.kwargs[self.rank]["control_mode"]
        if mode != "attitude":
            raise ValueError("RaceController requires attitude control")
        model_dir = Path(entry.get("model_dir", "deploy_model")).expanduser()
        if not model_dir.is_absolute():
            model_dir = Path(__file__).resolve().parent / model_dir
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"No export at {model_dir}; run python -m lsy_drone_racing.control.rl_race.export"
            )
        bundle, arrays = load_policy(model_dir)
        frequency = config.env.get("freq")
        if frequency is None:
            frequency = config.env.kwargs[self.rank]["freq"]
        frequency, trained_frequency = int(frequency), int(bundle["freq"])
        if frequency < trained_frequency or frequency % trained_frequency:
            raise ValueError("Control frequency must be an integer multiple of trained 50 Hz")
        self.period = frequency // trained_frequency
        obs_cfg = ObsConfig(**bundle["obs"])
        action_cfg = ActionConfig(**bundle["action"])
        activation = bundle["network"]["activation"]
        policy = jax.tree.map(jnp.asarray, arrays)
        self.aggressiveness = float(entry.get("aggressiveness", 0.0))
        if not 0 <= self.aggressiveness <= 1:
            raise ValueError("controller.aggressiveness must lie in [0, 1]")

        def predict(
            observation: dict, previous: jax.Array, a: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            batch = {key: jnp.asarray(value)[None] for key, value in observation.items()}
            features = encode(batch, previous[None], a[None], obs_cfg)
            action = policy_mean_action(policy, features, activation, obs_cfg.knob_size)
            return action[0], to_command(action, action_cfg)[0]

        self._predict = jax.jit(predict)
        self.episode_reset()
        ego = {key: value[self.rank] for key, value in obs.items()} if self.multi else obs
        knob = jnp.float32(self.aggressiveness)
        self._predict(ego, self._previous, knob)[1].block_until_ready()  # compile outside the loop

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Return [roll, pitch, yaw, thrust]; the policy action is kept for the next features."""
        if self._calls % self.period == 0:
            ego = {key: value[self.rank] for key, value in obs.items()} if self.multi else obs
            action, command = self._predict(ego, self._previous, jnp.float32(self.aggressiveness))
            self._previous = action
            self._command = np.asarray(command, dtype=np.float32)
        self._calls += 1
        return self._command.copy()

    def step_callback(
        self,
        action: np.ndarray,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Never end the episode early; the base class returns True (finish after one step)."""
        return False

    def episode_reset(self) -> None:
        """Clear the previous action between episodes."""
        self._previous = jnp.zeros(ACTION_SIZE, jnp.float32)
        self._command = np.zeros(ACTION_SIZE, np.float32)
        self._calls = 0

    def reset(self) -> None:
        """Alias used by some runners."""
        self.episode_reset()
