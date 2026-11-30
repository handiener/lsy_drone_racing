"""Competition controller for exported ``rl_race`` policies (four-action absolute attitude).

Loads ``deploy_model/`` next to this file (or ``controller.model_dir`` from the level config),
encodes the official observation exactly as in training, and applies the deterministic action.
Requires only jax/flax, not Brax.

Policies trained with the battery observation need the battery voltage at rest: the real env
reports it as ``info["battery_rest_v"]`` (read before arming). In simulation there is none, so
``controller.battery_rest_v`` in the config must be set explicitly. Without either, the
controller refuses to start.

Multi-drone races: the observation then holds every drone (arrays with a leading drone axis) and
``info["rank"]`` says which drone this controller flies (``scripts/multi_sim.py`` provides it).
The controller reads its own ``[[controller]]`` entry, encodes its own drone and, for policies
trained with opponent features, the other drone. A crashed opponent is detected as in the
simulator, which parks disabled drones below the floor. Single-drone observations work as before.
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
from lsy_drone_racing.control.rl_race.env_wrapper.thrust_curve import battery_feature

ACTIVATIONS = {"swish": jax.nn.swish, "elu": jax.nn.elu, "relu": jax.nn.relu, "tanh": jnp.tanh}


def policy_mean_action(policy: dict[str, Any], features: jax.Array, activation: str) -> jax.Array:
    """Brax ``tanh_normal`` mode: normalize, MLP (no final activation), tanh of the mean half."""
    act = ACTIVATIONS[activation]
    x = (features - policy["mean"]) / policy["std"]
    layers = policy["layers"]
    for index, layer in enumerate(layers):
        x = x @ layer["kernel"] + layer["bias"]
        if index < len(layers) - 1:
            x = act(x)
    loc, _ = jnp.split(x, 2, axis=-1)
    return jnp.tanh(loc)


def load_policy(model_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the export's config and its arrays (layers as a list of dicts)."""
    config = json.loads((model_dir / "config.json").read_text())
    if (
        config.get("format_version") != 2
        or config.get("action_order") != list(ACTION_ORDER)
        or config.get("action_dim") != 4
    ):
        raise ValueError("Incompatible export: retrain and export the four-action format v2")
    arrays = serialization.msgpack_restore((model_dir / "policy.msgpack").read_bytes())
    layers = arrays["layers"]
    if isinstance(layers, dict):  # some serializers store lists as {"0": ..., "1": ...}
        layers = [layers[key] for key in sorted(layers, key=int)]
    arrays["layers"] = list(layers)
    if arrays["mean"].shape != (config["observation_dim"],) or layers[-1]["bias"].shape != (8,):
        raise ValueError("Export observation or action dimensions do not match format v2")
    return config, arrays


def controller_settings(config: Any, rank: int | None) -> Any:
    """This controller's settings: ``[controller]``, or the rank's ``[[controller]]`` entry."""
    entries = config.controller
    if hasattr(entries, "get"):
        return entries
    if rank is None:
        if len(entries) == 1:
            return entries[0]
        raise RuntimeError("Several [[controller]] entries but no info['rank'] to choose one")
    return entries[rank]


def env_setting(config: Any, rank: int | None, key: str) -> Any:
    """An env setting from ``[env]``, or from the rank's ``[[env.kwargs]]`` of multi configs."""
    if key in config.env:
        return config.env[key]
    return config.env.kwargs[0 if rank is None else rank][key]


def battery_rest_voltage(info: dict, settings: Any) -> float:
    """Battery voltage at rest for policies with the battery observation; refuse without one."""
    volt = info.get("battery_rest_v") if info else None
    source = "info (read before arming)"
    if volt is None:
        volt = settings.get("battery_rest_v")
        source = "config controller.battery_rest_v"
    if volt is None:
        raise RuntimeError(
            "This policy observes the battery voltage at rest, but none is available: the drone "
            "did not report it (info['battery_rest_v']) and controller.battery_rest_v is not set."
        )
    volt = float(volt)
    if not 3.0 <= volt <= 4.4:
        raise RuntimeError(f"Implausible battery voltage at rest {volt:.2f} V from {source}")
    print(f"[RaceController] battery observation: {volt:.2f} V at rest, from {source}")
    return volt


class RaceController(Controller):
    """Deterministic exported policy behind the official controller interface."""

    def __init__(self, obs: dict, info: dict, config: Any) -> None:
        """Load the export and compile the policy before the timed control loop."""
        super().__init__(obs, info, config)
        self.rank = info.get("rank") if info else None
        multi = np.ndim(obs["pos"]) == 2
        if multi and self.rank is None:
            raise RuntimeError(
                "Multi-drone observation without info['rank']: cannot tell which drone to fly"
            )
        settings = controller_settings(config, self.rank)
        if env_setting(config, self.rank, "control_mode") != "attitude":
            raise ValueError("RaceController requires env.control_mode = 'attitude'")
        model_dir = Path(settings.get("model_dir", "deploy_model")).expanduser()
        if not model_dir.is_absolute():
            model_dir = Path(__file__).resolve().parent / model_dir
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"No export at {model_dir}; run python -m lsy_drone_racing.control.rl_race.export"
            )
        bundle, arrays = load_policy(model_dir)
        if int(env_setting(config, self.rank, "freq")) != int(bundle["freq"]):
            raise ValueError("Control frequency differs from training")
        obs_cfg = ObsConfig(**bundle["obs"])
        action_cfg = ActionConfig(**bundle["action"])
        activation = bundle["network"]["activation"]
        policy = jax.tree.map(jnp.asarray, arrays)
        self.battery_rest_v = battery_rest_voltage(info, settings) if obs_cfg.battery else None
        battery = (
            battery_feature({"v_measured": jnp.array([self.battery_rest_v], jnp.float32)})
            if obs_cfg.battery
            else None
        )

        n_drones = np.shape(obs["pos"])[0] if multi else 1
        if obs_cfg.opponent and n_drones != 2:
            raise ValueError("This policy observes an opponent and needs a two-drone race")
        rank = self.rank

        def drone(observation: dict, index: int) -> dict:
            if not multi:
                return {key: jnp.asarray(value)[None] for key, value in observation.items()}
            return {key: jnp.asarray(value)[index][None] for key, value in observation.items()}

        def predict(observation: dict, previous: jax.Array) -> tuple[jax.Array, jax.Array]:
            batch = drone(observation, rank)
            other, present = None, None
            if obs_cfg.opponent:
                other = drone(observation, 1 - rank)
                n_seq = other["gate_sequence"].shape[-1]
                # Disabled drones are parked below the floor (z = -1) by the simulator.
                present = (other["n_gates_passed"] < n_seq) & (other["pos"][:, 2] > -0.5)
            features = encode(batch, previous[None], obs_cfg, battery, other, present)
            action = policy_mean_action(policy, features, activation)
            return action[0], to_command(action, action_cfg)[0]

        self._predict = jax.jit(predict)
        self._previous = jnp.zeros(ACTION_SIZE, jnp.float32)
        self._predict(obs, self._previous)[1].block_until_ready()  # compile outside the loop

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Return [roll, pitch, yaw, thrust]; the policy action is kept for the next features."""
        action, command = self._predict(obs, self._previous)
        self._previous = action
        return np.asarray(command, dtype=np.float32)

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

    def reset(self) -> None:
        """Alias used by some runners."""
        self.episode_reset()
