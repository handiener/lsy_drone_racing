"""Recurrent rollout and sequence forward adapter for the vendored Brax PPO.

Brax still owns minibatch shuffling, clipping, optimizer epochs, pmap and logging.
No physics derivatives are taken. Carries are sampled constants at each TBPTT boundary.
"""

from typing import Any

import jax
import jax.numpy as jnp
from brax.training import types
from brax.training.agents.ppo import losses as brax_losses

from .network import reset_carry, scale_opponent_inputs


def generate_unroll(
    env: Any, state: Any, policy: Any, key: Any, unroll_length: int, extra_fields: tuple = ()
) -> tuple:
    """Collect transitions with pre-action memory and reset recurrent carry on episode end."""

    def step(carry: Any, _: Any) -> tuple:
        state, key = carry
        key, action_key = jax.random.split(key)
        hidden = state.info["recurrent"]
        next_hidden, action, extras = policy(state.obs, hidden, action_key)
        extras = dict(
            extras,
            actor_c=hidden[0][0],
            actor_h=hidden[0][1],
            critic_c=hidden[1][0],
            critic_h=hidden[1][1],
        )
        next_state = env.step(state, action)
        info = dict(next_state.info)
        info["recurrent"] = reset_carry(
            next_hidden, next_state.info.get("learner_reset", next_state.done) > 0
        )
        next_state = next_state.replace(info=info)
        selected = {name: next_state.info[name] for name in extra_fields}
        selected["terminal_obs"] = next_state.info["terminal_obs"]
        transition = types.Transition(
            state.obs,
            action,
            next_state.reward,
            1 - next_state.done,
            next_state.obs,
            {"policy_extras": extras, "state_extras": selected},
        )
        return (next_state, key), transition

    (state, _), data = jax.lax.scan(step, (state, key), None, length=unroll_length)
    return state, jax.tree.map(jax.lax.stop_gradient, data)


def sequence_apply(
    network: Any, stats: Any, params: Any, observations: Any, carry: Any, done: Any
) -> tuple:
    """Time-major sequence; resets happen after consuming the terminal step."""

    def forward(carry: Any, item: Any) -> tuple:
        obs, ended = item
        next_carry, output = network.apply(stats, params, obs, carry)
        return reset_carry(next_carry, ended), (output, next_carry)

    return jax.lax.scan(forward, jax.tree.map(jax.lax.stop_gradient, carry), (observations, done))


def compute_ppo_loss(
    params: Any, normalizer_params: Any, data: Any, rng: Any, ppo_network: Any, **kwargs: Any
) -> tuple:
    """Recompute continuous LSTM sequences, then delegate PPO math to Brax's loss.

    Timeout transitions retain the un-reset terminal observation and recurrent carry;
    reward bootstraps there, and GAE never crosses a reset boundary.
    """
    time = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), data)
    extra = time.extras["policy_extras"]
    # Every minibatch belongs to one PPO iteration, with a single fixed gain.
    # Recompute through that same gate, including critic and terminal bootstrap.
    if "opponent_input_gain" in extra:
        _, actor, critic = scale_opponent_inputs(
            (normalizer_params, params.policy, params.value), extra["opponent_input_gain"][0, 0]
        )
        params = params.replace(policy=actor, value=critic)
    actor0 = (extra["actor_c"][0], extra["actor_h"][0])
    critic0 = (extra["critic_c"][0], extra["critic_h"][0])
    done = time.discount == 0
    _, (logits, _) = sequence_apply(
        ppo_network.policy_network, normalizer_params, params.policy, time.observation, actor0, done
    )
    critic_final, (values, critic_after) = sequence_apply(
        ppo_network.value_network, normalizer_params, params.value, time.observation, critic0, done
    )
    # Evaluate each physical terminal observation with its pre-reset carry.
    _, terminal_values = ppo_network.value_network.apply(
        normalizer_params, params.value, time.extras["state_extras"]["terminal_obs"], critic_after
    )
    _, bootstrap = ppo_network.value_network.apply(
        normalizer_params, params.value, time.next_observation[-1], critic_final
    )
    truncation = time.extras["state_extras"]["truncation"]
    gamma = kwargs.get("discounting", 0.9)
    scale = kwargs.get("reward_scaling", 1.0)
    adjusted_reward = time.reward * scale + gamma * truncation * jax.lax.stop_gradient(
        terminal_values
    )
    kwargs["reward_scaling"] = 1.0
    # Brax's GAE treats termination as the trajectory boundary. Timeouts are
    # bootstrapped above and then terminate GAE, rather than using reset-state V.
    state_extras = dict(data.extras["state_extras"], truncation=jnp.zeros_like(data.reward))
    adapted = data._replace(
        reward=jnp.swapaxes(adjusted_reward, 0, 1),
        extras=dict(data.extras, state_extras=state_extras),
    )
    from brax.training.agents.ppo.networks import PPONetworks
    from brax.training.networks import FeedForwardNetwork

    # Brax calls apply on [T,B,57] and then [B,57]. Captured outputs remain
    # differentiable wrt new params; recurrent initial carries are stop_gradient.
    policy_net = FeedForwardNetwork(init=ppo_network.policy_network.init, apply=lambda *a: logits)
    value_net = FeedForwardNetwork(
        init=ppo_network.value_network.init,
        apply=lambda *a: values if a[-1].ndim == 3 else bootstrap,
    )
    compatible = PPONetworks(policy_net, value_net, ppo_network.parametric_action_distribution)
    return brax_losses.compute_ppo_loss(
        params, normalizer_params, adapted, rng, ppo_network=compatible, **kwargs
    )


def episode_batch(
    env: Any,
    policy: Any,
    params: Any,
    key: Any,
    count: int,
    length: int,
    fixed_opponent: Any = None,
) -> dict:
    """Collect each world's first episode with shared training/final-evaluation carry rules."""
    keys = jax.random.split(key, count)
    state = env.reset(keys) if fixed_opponent is None else env.reset(keys, fixed_opponent)
    profile = state.info.get("sim_to_real")
    profile_metrics = (
        {}
        if profile is None
        else {
            f"profile_{name}_{role}": profile[name][:, drone]
            for name in ("rate", "voltage", "resistance", "inference_ticks", "tau")
            if name in profile
            for drone, role in enumerate(("ego", "opponent")[: profile["enabled"].shape[1]])
        }
    )
    totals = {k: jnp.zeros(count) for k in state.metrics}
    totals.update(reward=jnp.zeros(count), duration=jnp.zeros(count))

    def step(carry: Any, _: Any) -> tuple:
        state, seen, totals, key = carry
        key, subkey = jax.random.split(key)
        hidden, action, _ = policy(state.obs, state.info["recurrent"], subkey)
        next_state = env.step(state, action)
        next_state = next_state.replace(
            info=dict(
                next_state.info,
                recurrent=reset_carry(
                    hidden, next_state.info.get("learner_reset", next_state.done) > 0
                ),
            )
        )
        metrics = dict(next_state.metrics, reward=next_state.reward, duration=jnp.ones(count) / 50)
        totals = {k: totals[k] + jnp.where(~seen, metrics[k], 0.0) for k in totals}
        return (next_state, seen | (next_state.done > 0), totals, key), None

    (_, seen, totals, _), _ = jax.lax.scan(
        step, (state, jnp.zeros(count, bool), totals, key), None, length=length
    )
    return dict(totals, seen=seen, **profile_metrics)


class Evaluator:
    """Fixed-seed first-episode evaluation with exactly the rollout carry semantics."""

    def __init__(
        self,
        eval_env: Any,
        eval_policy_fn: Any,
        num_eval_envs: int,
        episode_length: int,
        action_repeat: int,
        key: Any,
    ):
        """Prepare a fixed-seed evaluator using the rollout's recurrent-state rules."""
        if action_repeat != 1:
            raise ValueError("Recurrent racing requires action_repeat=1")
        self.env, self.policy_fn = eval_env, eval_policy_fn
        self.count, self.length, self.key = num_eval_envs, episode_length, key
        self._run = jax.jit(self._evaluate)

    def _evaluate(self, params: Any, key: Any, opponent_input_gain: Any) -> dict:
        result = episode_batch(
            self.env,
            self.policy_fn(params, opponent_input_gain=opponent_input_gain),
            params,
            key,
            self.count,
            self.length,
        )
        return {
            **{
                f"eval/episode_{k}": jnp.mean(v)
                for k, v in result.items()
                if k not in {"seen", "duration"}
            },
            "eval/all_finished": jnp.all(result["seen"]).astype(jnp.float32),
        }

    def run_evaluation(self, params: Any, training_metrics: dict, **kwargs: Any) -> dict:
        """Combine training metrics with reproducible first-episode evaluation metrics."""
        # Re-use fixed episode seeds across calls to make thresholds comparable.
        values = self._run(params, self.key, kwargs.get("opponent_input_gain", 1.0))
        if not bool(values["eval/all_finished"]):
            raise RuntimeError("Evaluation horizon did not finish every first episode")
        return {**training_metrics, **{k: float(v) for k, v in values.items()}}
