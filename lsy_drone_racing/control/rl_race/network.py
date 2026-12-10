"""Brax Actor/Critic construction; action physics live in env_wrapper.actions."""

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen
from flax.core import FrozenDict, freeze, unfreeze
from jax.nn import initializers


def reset_policy_std(params: Any, std: float, noise_scale: float = 1.0) -> Any:
    """Initialize the Brax actor's std outputs while preserving its learned means."""
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("noise_scale must be positive and finite")
    target = std / noise_scale - 0.001  # Brax uses (softplus(logit) + 0.001) * noise_scale.
    if not math.isfinite(std) or target <= 0:
        raise ValueError("Initial std must be finite and exceed 0.001 * noise_scale")
    original = params[1]
    actor = unfreeze(original)
    layers = actor["params"]
    hidden = [name for name in layers if name.startswith("hidden_")]
    output = layers[max(hidden, key=lambda name: int(name.rsplit("_", 1)[-1]))]
    if (
        output["kernel"].ndim != 2
        or output["kernel"].shape[-1] != 8
        or output["bias"].shape != (8,)
    ):
        raise ValueError("Expected a four-action mean/std MLP head")
    logit = target + math.log(-math.expm1(-target))
    output["kernel"] = jnp.asarray(output["kernel"]).at[:, 4:].set(0)
    output["bias"] = jnp.asarray(output["bias"]).at[4:].set(logit)
    return params[0], freeze(actor) if isinstance(original, FrozenDict) else actor, params[2]


class KnobMLP(linen.Module):
    """Brax's MLP (same ``hidden_i`` parameters) with optional FiLM from the knob features.

    With ``film``, every hidden pre-activation h becomes ``h * (1 + gamma) + beta``, where
    ``(gamma, beta) = film_i(knob)`` and ``knob`` is the last ``knob_size`` normalized inputs.
    ``film_i`` starts at zero, so training starts from the plain MLP; afterwards the knob can
    rescale every layer, not only add one input column.
    """

    layer_sizes: Sequence[int]
    activation: Callable
    knob_size: int
    film: bool

    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Map normalized observations (knob features last) to the output layer."""
        knob = x[..., -self.knob_size :]
        for i, width in enumerate(self.layer_sizes):
            x = linen.Dense(width, name=f"hidden_{i}", kernel_init=initializers.lecun_uniform())(x)
            if i == len(self.layer_sizes) - 1:
                break
            if self.film:
                scale = linen.Dense(2 * width, name=f"film_{i}", kernel_init=initializers.zeros)
                gamma, beta = jnp.split(scale(knob), 2, axis=-1)
                x = x * (1.0 + gamma) + beta
            x = self.activation(x)
        return x


def make_networks(
    observation_size: int | tuple[int, ...],
    action_size: int,
    preprocess_observations_fn: Any,
    *,
    config: "NetworkConfig",
    knob_size: int,
) -> Any:
    """Brax PPO networks; exploration std is multiplied by ``noise_scale`` (deploy uses the mean).

    ``noise_scale`` scales the sampling distribution only, consistently for actions,
    log-probabilities and entropy; the learned std parameters are unchanged.
    """
    from brax.training import distribution, networks
    from brax.training.agents.ppo import networks as ppo_networks

    act = getattr(jax.nn, config.activation)
    dist = distribution.NormalTanhDistribution(event_size=action_size, var_scale=config.noise_scale)
    size = observation_size[-1] if isinstance(observation_size, tuple) else observation_size
    dummy = jnp.zeros((1, size))

    def network(layers: tuple[int, ...], squeeze: bool) -> Any:
        module = KnobMLP(tuple(layers), act, knob_size, config.film)

        def apply(processor_params: Any, params: Any, obs: jax.Array) -> jax.Array:
            out = module.apply(params, preprocess_observations_fn(obs, processor_params))
            return jnp.squeeze(out, axis=-1) if squeeze else out

        return networks.FeedForwardNetwork(init=lambda key: module.init(key, dummy), apply=apply)

    return ppo_networks.PPONetworks(
        policy_network=network((*config.policy_layers, dist.param_size), False),
        value_network=network((*config.value_layers, 1), True),
        parametric_action_distribution=dist,
    )


@dataclass(frozen=True)
class NetworkConfig:
    """Actor/Critic architecture and distribution, independent of environment physics."""

    policy_layers: tuple[int, ...] = (256, 256, 256)
    value_layers: tuple[int, ...] = (256, 256, 256, 256)
    activation: str = "swish"
    noise_scale: float = 1.0
    film: bool = True

    def __post_init__(self) -> None:
        """Reject invalid network shapes before allocating the simulator."""
        if not self.policy_layers or not self.value_layers:
            raise ValueError("Actor and Critic need nonempty hidden layers")
        if any(w < 1 for w in (*self.policy_layers, *self.value_layers)):
            raise ValueError("Hidden layer widths must be positive")
        if self.activation not in ("swish", "elu", "relu", "tanh"):
            raise ValueError("Unsupported network activation")
        if not math.isfinite(self.noise_scale) or self.noise_scale <= 0:
            raise ValueError("noise_scale must be positive and finite")

    def metadata(self) -> dict[str, Any]:
        """Return the architecture contract used by checkpoints and exports."""
        return dict(
            policy_layers=list(self.policy_layers),
            value_layers=list(self.value_layers),
            activation=self.activation,
            film=self.film,
            distribution="tanh_normal",
        )

    def factory(self, knob_size: int) -> Any:
        """Build the Brax network factory; the knob is the last ``knob_size`` observations."""
        return functools.partial(make_networks, config=self, knob_size=knob_size)
