"""Independent actor/critic LSTMs and a single shared inference contract.

Knob policies (``knob`` other than ``none``) read the aggressiveness features stored after the
57 league features in one of three ways:

    append       the knob is an ordinary LSTM input, so the memory itself depends on it
    film         the LSTM sees only the 57 features (knob-free memory); the knob rescales every
                 hidden layer of the head after the LSTM: h * (1 + gamma) + beta
    append_film  both (the rl_race MLP default)

FiLM layers start at zero, so training starts from the plain head. FiLM never touches the LSTM
cell or carry: turning the knob changes how the memory is read, not the memory.
"""

import math
from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.core import FrozenDict, freeze, unfreeze

KNOB_MODES = ("none", "append", "film", "append_film")


def zeros(batch: tuple[int, ...], hidden: int) -> tuple[jax.Array, jax.Array]:
    """LSTM carry is (cell, hidden), never trainable optimizer state."""
    return (jnp.zeros((*batch, hidden)), jnp.zeros((*batch, hidden)))


def reset_carry(carry: Any, done: jax.Array) -> Any:
    """Clear the memory where an episode ended."""
    return jax.tree.map(lambda x: jnp.where(done[..., None], 0.0, x), carry)


def reset_policy_std(params: Any, std: float, noise_scale: float = 1.0) -> Any:
    """Set initial pre-tanh std without changing means, recurrence, critic or normalizer.

    Only the actor's std output columns are reset. They remain trainable, so this
    sets an initialization rather than a persistent exploration floor.
    """
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("noise_scale must be positive and finite")
    target = std / noise_scale - 0.001  # Brax: (softplus(logit) + 0.001) * noise_scale.
    if not math.isfinite(std) or target <= 0:
        raise ValueError("Initial std must be finite and exceed 0.001 * noise_scale")
    original = params[1]
    actor = unfreeze(original)
    output = actor["params"]["output"]
    if (
        output["kernel"].ndim != 2
        or output["kernel"].shape[-1] != 8
        or output["bias"].shape != (8,)
    ):
        raise ValueError("Expected a four-action mean/std recurrent actor head")
    # Stable inverse softplus, including large configured std values.
    logit = target + math.log(-math.expm1(-target))
    output["kernel"] = jnp.asarray(output["kernel"]).at[..., 4:].set(0)
    output["bias"] = jnp.asarray(output["bias"]).at[4:].set(logit)
    actor = freeze(actor) if isinstance(original, FrozenDict) else actor
    return params[0], actor, params[2]


def normalize(obs: jax.Array, stats: Any) -> jax.Array:
    """Opponent dimensions use a unit std floor; absence always means exactly zero.

    Feature 56 is the opponent presence flag; knob features (57 onward) are normalized as usual.
    """
    std = jnp.maximum(stats.std, 1e-3)
    std = std.at[..., 49:57].set(jnp.maximum(std[..., 49:57], 1.0))
    result = jnp.clip((obs - stats.mean) / std, -10.0, 10.0)
    return result.at[..., 49:57].set(jnp.where(obs[..., 56:57] > 0, result[..., 49:57], 0.0))


def zero_opponent_inputs(params: Any) -> Any:
    """Solo warm start: the LSTM input rows of the opponent features start at zero.

    The policy then flies exactly as before and learns on its own what to do with the opponent.
    """

    def zero(path: tuple, value: Any) -> Any:
        keys = tuple(getattr(key, "key", None) for key in path)
        if keys[-3:] in [("lstm", gate, "kernel") for gate in ("ii", "if", "ig", "io")]:
            return jnp.asarray(value).at[49:57].set(0.0)
        return value

    return params[0], jax.tree_util.tree_map_with_path(zero, params[1]), params[2]


class LSTMHead(nn.Module):
    """LSTM followed by dense layers, optionally rescaled by the knob."""

    hidden_size: int
    layers: tuple[int, ...]
    output_size: int
    activation: str
    knob: str = "none"

    @nn.compact
    def __call__(self, obs: jax.Array, carry: Any) -> tuple[Any, jax.Array]:
        """One time step."""
        knob = obs[..., 57:]
        memory_input = obs[..., :57] if self.knob == "film" else obs
        carry, x = nn.LSTMCell(self.hidden_size, name="lstm")(carry, memory_input)
        activation = getattr(nn, self.activation)
        for index, width in enumerate(self.layers):
            x = nn.Dense(width, name=f"hidden_{index}")(x)
            if self.knob in ("film", "append_film"):
                film = nn.Dense(2 * width, name=f"film_{index}", kernel_init=nn.initializers.zeros)
                gamma, beta = jnp.split(film(knob), 2, axis=-1)
                x = x * (1.0 + gamma) + beta
            x = activation(x)
        x = nn.Dense(self.output_size, name="output")(x)
        return carry, x


@dataclass(frozen=True)
class RecurrentNetworks:
    """Actor, critic and action distribution."""

    policy_network: Any
    value_network: Any
    parametric_action_distribution: Any
    hidden_size: int


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture, stored in every checkpoint."""

    policy_layers: tuple[int, ...] = (512, 512)
    value_layers: tuple[int, ...] = (512, 512)
    activation: str = "leaky_relu"
    noise_scale: float = 1.0
    hidden_size: int = 256
    knob: str = "none"
    knob_frequencies: int = 3

    def __post_init__(self) -> None:
        """Reject unusable architectures."""
        if self.hidden_size < 1 or not self.policy_layers or not self.value_layers:
            raise ValueError("Network layers and hidden size must be positive")
        if self.knob not in KNOB_MODES or self.knob_frequencies < 0:
            raise ValueError(f"knob must be one of {KNOB_MODES}; knob_frequencies nonnegative")
        if min((*self.policy_layers, *self.value_layers)) < 1 or self.noise_scale <= 0:
            raise ValueError("Invalid network widths/noise scale")
        if self.activation not in {"leaky_relu", "relu", "swish", "elu", "tanh"}:
            raise ValueError("Unsupported activation")

    @property
    def observation_dim(self) -> int:
        """57 league features, then 1 + 2 * knob_frequencies knob features for knob policies."""
        return 57 if self.knob == "none" else 58 + 2 * self.knob_frequencies

    def metadata(self) -> dict:
        """JSON description, shared with the rl_race_multi league."""
        knob = (
            {}
            if self.knob == "none"
            else dict(knob=self.knob, knob_frequencies=self.knob_frequencies)
        )
        return dict(
            type="independent_lstm",
            hidden_size=self.hidden_size,
            policy_layers=list(self.policy_layers),
            value_layers=list(self.value_layers),
            activation=self.activation,
            noise_scale=self.noise_scale,
            distribution="tanh_normal",
            observation_dim=self.observation_dim,
            action_dim=4,
            **knob,
        )

    def module(self, layers: tuple[int, ...], width: int) -> LSTMHead:
        """One LSTM network (actor or critic) of this architecture."""
        return LSTMHead(self.hidden_size, layers, width, self.activation, self.knob)

    def factory(self) -> Any:
        """Network constructor with the Brax factory signature."""

        def build(observation_size: Any, action_size: int, **kwargs: Any) -> RecurrentNetworks:
            # Training interfaces are optional for the standalone deployed actor.
            from brax.training import distribution
            from brax.training.networks import FeedForwardNetwork

            dim = self.observation_dim
            if observation_size not in (dim, (dim,)) or action_size != 4:
                raise ValueError(f"Recurrent policy requires {dim} observations and four actions")

            def network(layers: tuple[int, ...], width: int) -> FeedForwardNetwork:
                model = self.module(layers, width)

                def init(key: jax.Array) -> Any:
                    return model.init(key, jnp.zeros((1, dim)), zeros((1,), self.hidden_size))

                def apply(stats: Any, params: Any, obs: jax.Array, carry: Any) -> Any:
                    carry, result = model.apply(params, normalize(obs, stats), carry)
                    return carry, result[..., 0] if width == 1 else result

                return FeedForwardNetwork(init=init, apply=apply)

            return RecurrentNetworks(
                network(self.policy_layers, 8),
                network(self.value_layers, 1),
                distribution.NormalTanhDistribution(event_size=4, var_scale=self.noise_scale),
                self.hidden_size,
            )

        return build


def network_from_metadata(metadata: dict) -> NetworkConfig:
    """Restore the shared architecture contract for training, opponents and deployment."""
    if metadata.get("type") != "independent_lstm" or metadata.get("action_dim") != 4:
        raise ValueError("Expected independent recurrent four-action architecture")
    config = NetworkConfig(
        tuple(metadata["policy_layers"]),
        tuple(metadata["value_layers"]),
        metadata["activation"],
        metadata["noise_scale"],
        metadata["hidden_size"],
        metadata.get("knob", "none"),
        metadata.get("knob_frequencies", 3),
    )
    if metadata.get("observation_dim") != config.observation_dim:
        raise ValueError("Recurrent observation dimension does not match its knob layout")
    return config
