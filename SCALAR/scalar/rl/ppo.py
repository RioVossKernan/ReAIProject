"""PPO (GAE, clipped objective) over the skill-chain executor. PureJaxRL style:
one jitted `update` = rollout of num_steps × num_envs + update_epochs × num_minibatches SGD steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct

from scalar.rl import networks
from scalar.rl.executor import EnvCarry, Executor, NUM_ACTIONS


def make_optimizer(cfg_ppo) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(cfg_ppo.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=cfg_ppo.lr, eps=1e-5),
    )


def set_lr(opt_state, lr):
    clip_state, adam_state = opt_state
    hp = dict(adam_state.hyperparams)
    hp["learning_rate"] = jnp.asarray(lr, jnp.float32)
    return (clip_state, adam_state._replace(hyperparams=hp))


def reset_head_opt_state(opt_state, skill_id: int):
    """Zero the Adam moments of one head (used when a skill's spec is revised)."""
    def f(path, x):
        keys = [getattr(p, "key", None) for p in path]
        if "heads" in keys and hasattr(x, "ndim") and x.ndim >= 1:
            return x.at[skill_id].set(0)
        return x
    return jax.tree_util.tree_map_with_path(f, opt_state)


@struct.dataclass
class RunnerState:
    params: Any
    opt_state: Any
    carry: EnvCarry
    obs: jnp.ndarray
    rng: jnp.ndarray
    frames: jnp.ndarray  # frames consumed in this stage (for LR annealing)


@struct.dataclass
class Transition:
    obs: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    slot: jnp.ndarray


@dataclass
class PPOStage:
    executor: Executor
    slot_ids: jnp.ndarray  # (S,) skill id per slot
    cfg_ppo: Any
    budget_frames: int

    def __post_init__(self):
        self.tx = make_optimizer(self.cfg_ppo)
        c = self.cfg_ppo
        self.num_envs = int(c.num_envs)
        self.num_steps = int(c.num_steps)
        self.frames_per_update = self.num_envs * self.num_steps
        self.update = jax.jit(self._update)

    def init_runner(self, key, params, opt_state=None) -> RunnerState:
        k_env, k_run = jax.random.split(key)
        carry, obs = self.executor.init(k_env, self.num_envs)
        if opt_state is None:
            opt_state = self.tx.init(params)
        return RunnerState(params=params, opt_state=opt_state, carry=carry, obs=obs,
                           rng=k_run, frames=jnp.zeros((), jnp.int32))

    # ----------------------------------------------------------------------
    def _policy(self, params, obs, slot):
        return networks.apply(params, obs, slot, self.slot_ids)

    def _update(self, rs: RunnerState):
        c = self.cfg_ppo
        ex = self.executor

        def env_step(state, _):
            rs = state
            rng, k_act, k_env = jax.random.split(rs.rng, 3)
            slot = ex.slot_of(rs.carry)
            logits, value = self._policy(rs.params, rs.obs, slot)
            action = jax.random.categorical(k_act, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(action.shape[0]), action]
            carry, obs, info = ex.step(rs.carry, action, k_env)
            tr = Transition(obs=rs.obs, action=action, logp=logp, value=value,
                            reward=info.reward, done=info.seg_done, slot=slot)
            return rs.replace(carry=carry, obs=obs, rng=rng), (tr, info)

        rs, (traj, infos) = jax.lax.scan(env_step, rs, None, self.num_steps)
        _, last_val = self._policy(rs.params, rs.obs, ex.slot_of(rs.carry))

        # GAE
        def gae_step(carry, tr):
            gae, next_val = carry
            delta = tr.reward + c.gamma * next_val * (1 - tr.done) - tr.value
            gae = delta + c.gamma * c.gae_lambda * (1 - tr.done) * gae
            return (gae, tr.value), gae

        _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True)
        targets = adv + traj.value

        # LR annealing over this stage's budget
        frac = jnp.clip(rs.frames.astype(jnp.float32) / self.budget_frames, 0.0, 1.0)
        lr = c.lr * (1.0 - frac) if c.anneal_lr else c.lr
        lr = jnp.maximum(lr, c.lr * 0.05)
        opt_state = set_lr(rs.opt_state, lr)

        def loss_fn(params, mb):
            tr, a, tgt = mb
            logits, value = self._policy(params, tr.obs, tr.slot)
            logp_all = jax.nn.log_softmax(logits)
            logp = logp_all[jnp.arange(tr.action.shape[0]), tr.action]
            v_clip = tr.value + jnp.clip(value - tr.value, -c.clip_eps, c.clip_eps)
            v_loss = 0.5 * jnp.maximum((value - tgt) ** 2, (v_clip - tgt) ** 2).mean()
            ratio = jnp.exp(logp - tr.logp)
            an = (a - a.mean()) / (a.std() + 1e-8)
            pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - c.clip_eps, 1 + c.clip_eps) * an).mean()
            ent = -(jnp.exp(logp_all) * logp_all).sum(-1).mean()
            total = pg + c.vf_coef * v_loss - c.ent_coef * ent
            return total, (pg, v_loss, ent, (jnp.abs(ratio - 1) > c.clip_eps).mean())

        batch = (traj, adv, targets)
        batch = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), batch)
        B = self.frames_per_update
        mbs = B // c.num_minibatches

        def epoch(carry, _):
            params, opt_state, rng = carry
            rng, k = jax.random.split(rng)
            perm = jax.random.permutation(k, B)
            shuffled = jax.tree_util.tree_map(lambda x: x[perm].reshape((c.num_minibatches, mbs) + x.shape[1:]), batch)

            def mb_step(carry, mb):
                params, opt_state = carry
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
                updates, opt_state = self.tx.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), (loss, *aux)

            (params, opt_state), stats = jax.lax.scan(mb_step, (params, opt_state), shuffled)
            return (params, opt_state, rng), stats

        rng, k = jax.random.split(rs.rng)
        (params, opt_state, _), stats = jax.lax.scan(epoch, (rs.params, opt_state, k), None, c.update_epochs)

        metrics = {
            "loss": stats[0].mean(), "pg_loss": stats[1].mean(), "v_loss": stats[2].mean(),
            "entropy": stats[3].mean(), "clip_frac": stats[4].mean(), "lr": lr,
            "successes": infos.success.sum(), "attempts": infos.attempt_end.sum(),
            "attempts_fresh": (infos.attempt_end & ~infos.from_frontier).sum(),
            "successes_fresh": (infos.success & ~infos.from_frontier).sum(),
            "episodes_fresh": (infos.ep_end & ~infos.from_frontier).sum(),
            "episodes": infos.ep_end.sum(), "deaths": infos.game_over.sum(),
            "timeouts": infos.timeout.sum(), "advances": infos.advanced.sum(),
            "target_frame_frac": infos.on_target.mean(),
            "target_reward": (infos.reward * infos.on_target).sum() / jnp.maximum(infos.on_target.sum(), 1),
            "mean_pos": infos.pos.mean(),
            "max_pos": infos.pos.max(),
            "interrupts": infos.interrupt.sum(), "surv_done": infos.surv_done.sum(),
            "surv_frame_frac": infos.surv.mean(),
        }
        rs = rs.replace(params=params, opt_state=opt_state, rng=rng, frames=rs.frames + B)
        return rs, metrics
