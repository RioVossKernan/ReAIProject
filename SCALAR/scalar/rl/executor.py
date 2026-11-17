"""Vectorized skill-chain executor with frontier checkpointing (SCALAR §4.3–4.5).

Each env follows the current plan prefix  [s_0, s_1, ..., s_target]:
  - the active skill's policy head acts; its LLM-generated reward is the reward
  - when the active skill's `task_is_done` fires, the env advances to the next
    skill (the abstract state at that moment becomes the new skill's `start`)
  - when the target skill is done → success, the episode ends
  - death / lava / time limit / per-skill timeout also end the episode
Frontier checkpointing: when an env first reaches the target skill (all
prerequisites done), its full EnvState is saved. On episode end the env is
restored to that state with probability `restore_prob`, otherwise reset to a
fresh world.
Resets are "optimistic" (as in SCALAR/Craftax baselines): each step only
num_envs // reset_ratio fresh worlds are generated and shared among the envs
that end on that step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import struct

from craftax.craftax_classic.envs.craftax_state import EnvState
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

from scalar.env.abstract_state import AbstractState, abstract_state, policy_features

NUM_ACTIONS = 17


@struct.dataclass
class EnvCarry:
    state: EnvState
    z: AbstractState  # abstract state of `state`
    z_start: AbstractState  # abstract state when the active skill began
    pos: jnp.ndarray  # index of the active skill in the plan prefix
    skill_t: jnp.ndarray  # steps since the active skill began
    from_frontier: jnp.ndarray  # this episode was restored from a frontier checkpoint
    fr_state: EnvState
    fr_z: AbstractState
    fr_valid: jnp.ndarray


@struct.dataclass
class StepInfo:
    reward: jnp.ndarray
    seg_done: jnp.ndarray  # the active skill's segment ended (GAE cut)
    success: jnp.ndarray  # target skill completed
    attempt_end: jnp.ndarray  # an attempt at the target skill ended (success or not)
    on_target: jnp.ndarray  # this step was taken by the target skill
    game_over: jnp.ndarray
    timeout: jnp.ndarray
    advanced: jnp.ndarray  # a prerequisite skill completed
    ep_end: jnp.ndarray
    from_frontier: jnp.ndarray
    pos: jnp.ndarray


def _select(c, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(jnp.reshape(c, c.shape + (1,) * (x.ndim - c.ndim)), x, y), a, b)


@dataclass
class Executor:
    """Static description of one training stage (recompiled when the plan changes)."""

    step_slot: Sequence[int]  # slot index of each plan step
    step_n: Sequence[int]  # repetition count n of each plan step
    reward_fns: Sequence[Callable]  # one per slot
    done_fns: Sequence[Callable]  # one per slot
    skill_timeout: int = 1000
    frontier_enabled: bool = True
    restore_prob: float = 0.9
    reset_ratio: int = 16
    sense_radius: int | None = None
    max_timesteps: int = 10000

    def __post_init__(self):
        self.env = CraftaxClassicSymbolicEnvNoAutoReset()
        self.env_params = self.env.default_params.replace(max_timesteps=self.max_timesteps)
        self._slot = jnp.asarray(self.step_slot, jnp.int32)
        self._n = jnp.asarray(self.step_n, jnp.int32)
        self.target_pos = len(self.step_slot) - 1
        assert len(self.reward_fns) == len(self.done_fns) == max(self.step_slot) + 1

    # ------------------------------------------------------------------ obs
    @property
    def obs_dim(self) -> int:
        from scalar.env.abstract_state import POLICY_FEATURE_DIM
        return int(self.env.observation_space(self.env_params).shape[0]) + POLICY_FEATURE_DIM

    def _obs(self, state, z):
        return jnp.concatenate([self.env.get_obs(state).reshape(-1), policy_features(z)])

    def slot_of(self, carry: EnvCarry):
        return self._slot[carry.pos]

    # ---------------------------------------------------------------- reset
    def _fresh(self, key):
        _, s = self.env.reset_env(key, self.env_params)
        return s, abstract_state(s, self.sense_radius)

    def init(self, key, num_envs: int):
        states, zs = jax.vmap(self._fresh)(jax.random.split(key, num_envs))
        zeros = jnp.zeros((num_envs,), jnp.int32)
        carry = EnvCarry(
            state=states, z=zs, z_start=zs, pos=zeros, skill_t=zeros,
            from_frontier=jnp.zeros((num_envs,), bool),
            fr_state=states, fr_z=zs, fr_valid=jnp.zeros((num_envs,), bool),
        )
        return carry, jax.vmap(self._obs)(states, zs)

    # ----------------------------------------------------------------- step
    def _transition(self, carry: EnvCarry, action, key):
        """Per-env transition without reset. Returns (continuing carry, info, z2)."""
        s2_obs, s2, _, game_over, _ = self.env.step_env(key, carry.state, action, self.env_params)
        z2 = abstract_state(s2, self.sense_radius)
        slot = self._slot[carry.pos]
        n = self._n[carry.pos]
        args = (carry.z, z2, carry.z_start, n)
        r = jax.lax.switch(slot, [lambda *a, f=f: jnp.asarray(f(*a), jnp.float32) for f in self.reward_fns], *args)
        d = jax.lax.switch(slot, [lambda *a, f=f: jnp.asarray(f(*a)).astype(bool) for f in self.done_fns], *args)
        t1 = carry.skill_t + 1
        timeout = (t1 >= self.skill_timeout) & ~d
        is_target = carry.pos == self.target_pos
        success = d & is_target
        advance = d & ~is_target
        seg_done = d | game_over | timeout
        ep_end = success | game_over | timeout

        new_pos = jnp.where(advance, carry.pos + 1, carry.pos)
        save = advance & (new_pos == self.target_pos) & ~game_over & ~carry.from_frontier
        cont = carry.replace(
            state=s2, z=z2,
            z_start=_select(advance, z2, carry.z_start),
            pos=new_pos,
            skill_t=jnp.where(advance, 0, t1),
            fr_state=_select(save, s2, carry.fr_state),
            fr_z=_select(save, z2, carry.fr_z),
            fr_valid=carry.fr_valid | save,
        )
        info = StepInfo(
            reward=r, seg_done=seg_done, success=success,
            attempt_end=ep_end & is_target, on_target=is_target,
            game_over=game_over, timeout=timeout, advanced=advance, ep_end=ep_end,
            from_frontier=carry.from_frontier, pos=carry.pos,
        )
        return cont, info

    def step(self, carry: EnvCarry, actions, key):
        """Batched step with optimistic resets. Returns (carry, obs, info)."""
        new, obs, info, _ = self.step_with_post(carry, actions, key)
        return new, obs, info

    def step_with_post(self, carry: EnvCarry, actions, key):
        """Like step, but also returns the post-transition carry *before* resets
        (used by trajectory analysis to see the final state of ended episodes)."""
        num_envs = actions.shape[0]
        k_step, k_reset, k_pick, k_fr = jax.random.split(key, 4)
        cont, info = jax.vmap(self._transition)(carry, actions, jax.random.split(k_step, num_envs))

        n_fresh = max(1, num_envs // self.reset_ratio)
        fresh_s, fresh_z = jax.vmap(self._fresh)(jax.random.split(k_reset, n_fresh))
        pick = jax.random.randint(k_pick, (num_envs,), 0, n_fresh)
        fresh_s = jax.tree_util.tree_map(lambda x: x[pick], fresh_s)
        fresh_z = jax.tree_util.tree_map(lambda x: x[pick], fresh_z)

        use_fr = cont.fr_valid & (jax.random.uniform(k_fr, (num_envs,)) < self.restore_prob)
        if not self.frontier_enabled or self.target_pos == 0:
            use_fr = jnp.zeros_like(use_fr)
        reset_s = _select(use_fr, cont.fr_state, fresh_s)
        reset_z = _select(use_fr, cont.fr_z, fresh_z)
        reset = cont.replace(
            state=reset_s, z=reset_z, z_start=reset_z,
            pos=jnp.where(use_fr, self.target_pos, 0).astype(jnp.int32),
            skill_t=jnp.zeros_like(cont.skill_t),
            from_frontier=use_fr,
        )
        new = _select(info.ep_end, reset, cont)
        obs = jax.vmap(self._obs)(new.state, new.z)
        return new, obs, info, cont
