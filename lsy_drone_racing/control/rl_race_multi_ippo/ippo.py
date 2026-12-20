"""Independent PPO (de Witt et al., arXiv:2011.09533) for two recurrent racers, in plain JAX.

Every agent has its own actor, critic, normalizer and optimizers and learns only from its own
transitions, returns and advantages; the other drone is part of its environment. All learner arrays
carry the agent first, (2, time, worlds, ...), and the update of one agent is vmapped over both.

A drone that already ended waits for the other one. Its waiting steps have weight zero in the
normalizer, the advantages and both losses, and its LSTM memory restarts with the next race.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import optax
from brax.training.acme import running_statistics, specs
from flax import struct

from .network import NetworkConfig, reset_carry, zeros

if TYPE_CHECKING:
    from .env_wrapper.env import IPPORaceEnv

N_AGENTS = 2


@dataclass(frozen=True)
class PPOConfig:
    """PPO settings of each agent; sizes count worlds, so transitions per agent."""

    unroll_length: int = 64
    num_minibatches: int = 4
    num_updates: int = 4
    policy_lr: float = 1e-4
    value_lr: float = 3e-4
    final_lr_factor: float = 0.3
    critic_only_iterations: int = 20
    discounting: float = 0.995
    gae_lambda: float = 0.95
    clipping: float = 0.2
    entropy_cost: float = 1e-3
    reward_scale: float = 0.1
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        """Reject empty batches and invalid rates."""
        if min(self.unroll_length, self.num_minibatches, self.num_updates) < 1:
            raise ValueError("PPO sizes must be positive")
        if not (0 < self.discounting <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clipping < 1):
            raise ValueError("Invalid discounting, gae_lambda or clipping")
        if self.critic_only_iterations < 0 or not 0 < self.final_lr_factor <= 1:
            raise ValueError("Invalid learning-rate schedule")


@struct.dataclass
class Learner:
    """Everything that is trained; every leaf has the agent axis first."""

    policy: Any
    value: Any
    stats: Any
    policy_opt: Any
    value_opt: Any


@struct.dataclass
class Rollout:
    """One unroll, (agents, time, worlds, ...); ``done`` restarts the memory after the step."""

    obs: jax.Array
    raw_action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    active: jax.Array
    ended: jax.Array
    done: jax.Array


def optimizers(cfg: PPOConfig, iterations: int) -> tuple:
    """Adam of actor and critic; the actor waits ``critic_only_iterations``, both rates decay."""
    updates = cfg.num_minibatches * cfg.num_updates
    wait = cfg.critic_only_iterations * updates
    length = max(iterations * updates - wait, 1)

    def build(lr: float, frozen: int) -> optax.GradientTransformation:
        decay = optax.linear_schedule(lr, lr * cfg.final_lr_factor, length)
        rate = optax.join_schedules([optax.constant_schedule(0.0 if frozen else lr), decay], [wait])
        return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(rate))

    return build(cfg.policy_lr, wait), build(cfg.value_lr, 0)


def init_learner(nets: Any, obs_dim: int, opts: tuple, key: Any, starts: list | None) -> Learner:
    """Fresh agents, or the actors and normalizers of two checkpoints with new critics.

    A start given as (params, True) also keeps its critic: continuing an IPPO run.
    """
    agents = []
    for i, agent_key in enumerate(jax.random.split(key, N_AGENTS)):
        policy_key, value_key = jax.random.split(agent_key)
        stats = running_statistics.init_state(specs.Array((obs_dim,), jnp.float32))
        policy, value = nets.policy_network.init(policy_key), nets.value_network.init(value_key)
        if starts is not None:
            (stats, policy, old_value), keep_critic = starts[i]
            value = old_value if keep_critic else value
        agents.append(Learner(policy, value, stats, opts[0].init(policy), opts[1].init(value)))
    return jax.tree.map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *agents)


def agent_params(learner: Learner, agent: int) -> tuple:
    """(normalizer, actor, critic) of one agent, as stored in checkpoints."""
    return jax.tree.map(lambda x: x[agent], (learner.stats, learner.policy, learner.value))


def init_memory(hidden: int, worlds: int) -> tuple:
    """Actor and critic LSTM memory of both agents."""
    return zeros((N_AGENTS, worlds), hidden), zeros((N_AGENTS, worlds), hidden)


def act(nets: Any, learner: Learner, obs: Any, memory: Any, key: Any, deterministic: bool) -> tuple:
    """Both policies on their own (n, 2, d) observations; also the raw actions and log-probs."""
    dist = nets.parametric_action_distribution

    def one(stats: Any, policy: Any, obs: Any, memory: Any, key: Any) -> tuple:
        memory, logits = nets.policy_network.apply(stats, policy, obs, memory)
        raw = logits[..., :4] if deterministic else dist.sample_no_postprocessing(logits, key)
        return memory, raw, dist.log_prob(logits, raw)

    keys = jax.random.split(key, N_AGENTS)
    memory, raw, log_prob = jax.vmap(one)(
        learner.stats, learner.policy, jnp.swapaxes(obs, 0, 1), memory, keys
    )
    return memory, jnp.swapaxes(dist.postprocess(raw), 0, 1), raw, log_prob


def advantages(cfg: PPOConfig, data: Rollout, last_value: Any) -> tuple:
    """GAE of both agents; an ended drone (crash, finish, deadline) has no future value."""
    time_first = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), data)

    def step(carry: tuple, item: Rollout) -> tuple:
        following, next_value = carry
        alive = 1.0 - item.ended
        delta = item.reward * cfg.reward_scale + cfg.discounting * alive * next_value - item.value
        advantage = delta + cfg.discounting * cfg.gae_lambda * alive * following
        return (advantage, item.value), advantage

    _, advantage = jax.lax.scan(
        step, (jnp.zeros_like(last_value), last_value), time_first, reverse=True
    )
    advantage = jnp.swapaxes(advantage, 0, 1)
    return advantage, advantage + data.value


def build_iteration(
    env: IPPORaceEnv, network: NetworkConfig, cfg: PPOConfig, iterations: int
) -> tuple:
    """Return (nets, optimizers, jitted training iteration)."""
    if env.n_envs % cfg.num_minibatches:
        raise ValueError("num_envs must be divisible by num_minibatches")
    nets = network.factory()(network.observation_dim, 4)
    dist = nets.parametric_action_distribution
    policy_opt, value_opt = opts = optimizers(cfg, iterations)

    def values(learner: Learner, obs: Any, memory: Any) -> tuple:
        return jax.vmap(nets.value_network.apply)(learner.stats, learner.value, obs, memory)

    def rollout(learner: Learner, state: Any, memory: Any, key: Any) -> tuple:
        def step(carry: tuple, step_key: Any) -> tuple:
            state, (actor, critic) = carry
            obs = jnp.swapaxes(state.obs, 0, 1)
            actor, action, raw, log_prob = act(nets, learner, state.obs, actor, step_key, False)
            critic, value = values(learner, obs, critic)
            state, result = env.step(state, action)
            done = (result.ended | result.reset[:, None]).T
            memory = reset_carry((actor, critic), done)
            data = Rollout(
                obs=obs,
                raw_action=raw,
                log_prob=log_prob,
                value=value,
                reward=result.reward.T,
                active=result.active.T.astype(jnp.float32),
                ended=result.ended.T.astype(jnp.float32),
                done=done,
            )
            return (state, memory), (data, {k: v.sum(0) for k, v in result.metrics.items()})

        (state, memory), (data, metrics) = jax.lax.scan(
            step, (state, memory), jax.random.split(key, cfg.unroll_length)
        )
        data = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), data)
        return state, memory, data, {k: v.sum(0) for k, v in metrics.items()}

    def sequence(apply: Any, obs: Any, memory: Any, done: Any) -> Any:
        def step(memory: Any, item: tuple) -> tuple:
            memory, output = apply(item[0], memory)
            return reset_carry(memory, item[1]), output

        return jax.lax.scan(step, memory, (obs, done))[1]

    def update(agent: Learner, batch: tuple, key: Any) -> tuple:
        """One minibatch of one agent; every mean runs over its flying steps only."""
        data, advantage, target, (actor0, critic0) = batch
        total = jnp.maximum(data.active.sum(), 1.0)

        def mean(x: Any) -> Any:
            return (x * data.active).sum() / total

        centered = advantage - mean(advantage)
        advantage = centered / (jnp.sqrt(mean(centered**2)) + 1e-8)

        def policy_loss(policy: Any) -> tuple:
            logits = sequence(
                lambda o, m: nets.policy_network.apply(agent.stats, policy, o, m),
                data.obs,
                actor0,
                data.done,
            )
            log_ratio = dist.log_prob(logits, data.raw_action) - data.log_prob
            ratio = jnp.exp(log_ratio)
            clipped = jnp.clip(ratio, 1 - cfg.clipping, 1 + cfg.clipping)
            surrogate = mean(jnp.minimum(ratio * advantage, clipped * advantage))
            entropy = mean(dist.entropy(logits, key))
            std = jax.nn.softplus(logits[..., 4:]).mean(-1)
            logs = dict(
                kl=mean(ratio - 1 - log_ratio),
                clip_fraction=mean(jnp.abs(ratio - 1) > cfg.clipping),
                entropy=entropy,
                std=mean(std),
            )
            return -surrogate - cfg.entropy_cost * entropy, logs

        def value_loss(value: Any) -> Any:
            prediction = sequence(
                lambda o, m: nets.value_network.apply(agent.stats, value, o, m),
                data.obs,
                critic0,
                data.done,
            )
            return 0.5 * mean((prediction - target) ** 2)

        (_, logs), policy_grad = jax.value_and_grad(policy_loss, has_aux=True)(agent.policy)
        error, value_grad = jax.value_and_grad(value_loss)(agent.value)
        step, policy_state = policy_opt.update(policy_grad, agent.policy_opt)
        policy = optax.apply_updates(agent.policy, step)
        step, value_state = value_opt.update(value_grad, agent.value_opt)
        value = optax.apply_updates(agent.value, step)
        spread = mean((target - mean(target)) ** 2)
        logs.update(value_loss=error, explained_variance=1 - 2 * error / (spread + 1e-8))
        agent = agent.replace(
            policy=policy, value=value, policy_opt=policy_state, value_opt=value_state
        )
        return agent, logs

    def iteration(learner: Learner, state: Any, memory: Any, key: Any) -> tuple:
        rollout_key, shuffle_key = jax.random.split(key)
        start = memory
        state, memory, data, metrics = rollout(learner, state, memory, rollout_key)
        _, last_value = values(learner, jnp.swapaxes(state.obs, 0, 1), memory[1])
        advantage, target = advantages(cfg, data, last_value)

        def minibatch(learner: Learner, item: tuple) -> tuple:
            worlds, key = item
            # Worlds are axis 2 of the (agents, time, worlds) data and axis 1 of the memory.
            batch = jax.tree.map(lambda x: x[:, :, worlds], (data, advantage, target))
            carry = jax.tree.map(lambda x: x[:, worlds], start)
            return jax.vmap(update)(learner, (*batch, carry), jax.random.split(key, N_AGENTS))

        def epoch(learner: Learner, key: Any) -> tuple:
            order_key, key = jax.random.split(key)
            order = jax.random.permutation(order_key, env.n_envs)
            groups = order.reshape(cfg.num_minibatches, -1)
            return jax.lax.scan(
                minibatch, learner, (groups, jax.random.split(key, cfg.num_minibatches))
            )

        learner, logs = jax.lax.scan(epoch, learner, jax.random.split(shuffle_key, cfg.num_updates))
        # As in the sibling trainer, new statistics first act on the next rollout.
        stats = jax.vmap(lambda s, x, w: running_statistics.update(s, x, weights=w))(
            learner.stats, data.obs, data.active
        )
        learner = learner.replace(stats=stats)
        return learner, state, memory, metrics, jax.tree.map(lambda x: x.mean((0, 1)), logs)

    return nets, opts, jax.jit(iteration, donate_argnums=(0, 1, 2))
