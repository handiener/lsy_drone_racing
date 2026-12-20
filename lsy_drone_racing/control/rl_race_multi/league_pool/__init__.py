"""Frozen inference contracts: recurrent checkpoints, single-racer MLP weights, PD controllers.

Knob policies keep their own knob encoding; the environment hands every opponent its value ``a``.
"""

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .. import checkpoint
from ..env_wrapper.actions import ActionConfig
from ..env_wrapper.observations import ObsConfig, knob_features
from ..network import network_from_metadata
from . import brax_mlp, pd

KINDS = ("pd", "solo", "ippo", "boomer", "history")  # Sampling categories of the pool.


def load(path: str | Path, network: dict | None = None, action: dict | None = None) -> dict:
    """Load trusted local weights, requiring metadata for a bare single-racer pickle."""
    path = Path(path).expanduser().resolve()
    if path.name.endswith(".pd.json"):
        return pd.load(json.loads(path.read_text()))
    payload = pickle.loads(path.read_bytes())
    if isinstance(payload, dict) and payload.get("kind") == "pd":
        return pd.load(payload["network"])
    if isinstance(payload, dict) and payload.get("format_version") == 3:
        model = checkpoint.validate(payload, network, action)
        ActionConfig(**model["env"]["action"])
        return dict(model, kind="lstm", freq=50)
    if network is not None:
        raise ValueError("Expected recurrent checkpoint v3; legacy MLP weights are incompatible")
    return brax_mlp.load(path, payload)


def signature(model: dict) -> str:
    """Identify an inference bank; action scaling and normalizers remain per opponent."""
    return json.dumps([model["kind"], model["network"]], sort_keys=True)


def knob_frequencies(model: dict) -> int | None:
    """Knob encoding of a policy; None for policies without a knob (PD reads ``a`` itself)."""
    if model["kind"] == "lstm" and model["network"].get("knob", "none") == "none":
        return None
    return model["network"].get("knob_frequencies")


def has_knob(model: dict) -> bool:
    """Whether the opponent's speed follows ``a``."""
    return model["kind"] == "pd" or knob_frequencies(model) is not None


def with_knob(features: Any, a: Any, frequencies: int | None) -> Any:
    """Append the policy's own knob features, exactly as in its training."""
    if frequencies is None:
        return features
    knob = knob_features(a, ObsConfig(knob_frequencies=frequencies))
    return jnp.concatenate([features, knob], axis=-1)


def command_affine(action: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return per-model normalized-action scale and offset in physical units."""
    cfg = ActionConfig(**action)
    half = 0.5 * (cfg.thrust_max - cfg.thrust_min)
    scale = np.array(
        [*np.deg2rad([cfg.roll_limit_deg, cfg.pitch_limit_deg, cfg.yaw_limit_deg]), half],
        np.float32,
    )
    return scale, np.array([0, 0, 0, cfg.thrust_min + half], np.float32)


def predict_bank(
    model: dict, bank: dict, index: Any, obs: Any, carry: Any, key: Any, deterministic: bool, a: Any
) -> tuple:
    """Evaluate a static-shape bank using each selected policy's original inference rules.

    ``obs`` holds the 57 league features; ``a`` (n,) is the knob of each opponent.
    """
    frequencies = knob_frequencies(model)
    if model["kind"] == "lstm":
        actor = jax.tree.map(lambda x: x[index], bank["actor"])
        mean, std = bank["mean"][index], bank["std"][index]
        architecture = network_from_metadata(model["network"])
        nets = architecture.factory()(architecture.observation_dim, 4)
        obs = with_knob(obs, a, frequencies)
        hidden = model["network"]["hidden_size"]
        local_carry = jax.tree.map(lambda x: x[..., :hidden], carry)

        def forward(
            params: Any, mu: Any, sigma: Any, observation: Any, memory: Any, rng: Any
        ) -> tuple:
            memory, logits = nets.policy_network.apply(
                SimpleNamespace(mean=mu, std=sigma), params, observation, memory
            )
            raw = (
                logits[..., :4]
                if deterministic
                else nets.parametric_action_distribution.sample_no_postprocessing(logits, rng)
            )
            return memory, jnp.tanh(raw)

        memory, action = jax.vmap(forward)(
            actor, mean, std, obs, local_carry, jax.random.split(key, obs.shape[0])
        )
        memory = jax.tree.map(
            lambda x: jnp.pad(x, [(0, 0), (0, carry[0].shape[-1] - hidden)]), memory
        )
        return memory, action
    action = brax_mlp.predict(
        model, bank, index, with_knob(obs[..., :49], a, frequencies), key, deterministic
    )
    return jax.tree.map(jnp.zeros_like, carry), action
