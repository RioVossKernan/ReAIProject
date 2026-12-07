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
Survival interrupts: if an intrinsic (food / drink / energy) drops to `surv_low`
while a skill runs, the skill is paused and the survival skill that restores it
(from the library's intrinsic gains) runs until the level is refilled to
`surv_refill_to` (or `surv_timeout` steps pass). Then the paused skill resumes
where it left off (its `start` state is kept). The paused skill's GAE segment is
cut at the interrupt, and each skill's own head learns from its own steps.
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


INTRINSIC_FIELDS_ENV = ("player_health", "player_food", "player_drink", "player_energy")
INTRINSIC_INDEX = {"health": 0, "food": 1, "drink": 2, "energy": 3}


def intrinsics(z: AbstractState):
    return jnp.stack([z.health, z.food, z.drink, z.energy])


@struct.dataclass
class EnvCarry:
    state: EnvState
    z: AbstractState  # abstract state of `state`
    z_start: AbstractState  # abstract state when the active (plan) skill began
    pos: jnp.ndarray  # index of the active skill in the plan prefix
    cur_n: jnp.ndarray  # n of the active plan skill (fixed when it starts)
    skill_t: jnp.ndarray  # steps the active plan skill has run (paused during interrupts)
    from_frontier: jnp.ndarray  # this episode was restored from a frontier checkpoint
    fr_state: EnvState
    fr_z: AbstractState
    fr_valid: jnp.ndarray
    surv_active: jnp.ndarray  # a survival interrupt is running
    surv_idx: jnp.ndarray  # which survival entry
    surv_n: jnp.ndarray
    surv_start: AbstractState
    surv_t: jnp.ndarray
    surv_cool: jnp.ndarray  # steps until another interrupt may start


@struct.dataclass
class StepInfo:
    reward: jnp.ndarray
    seg_done: jnp.ndarray  # the acting skill's segment ended (GAE cut)
    success: jnp.ndarray  # target skill completed
    attempt_end: jnp.ndarray  # an attempt at the target skill ended (success or not)
    on_target: jnp.ndarray  # this step was taken by the target skill
    game_over: jnp.ndarray
    timeout: jnp.ndarray
    advanced: jnp.ndarray  # a prerequisite skill completed
    ep_end: jnp.ndarray
    from_frontier: jnp.ndarray
    pos: jnp.ndarray
    surv: jnp.ndarray  # this step was taken by a survival skill
    interrupt: jnp.ndarray  # a survival interrupt started after this step
    surv_done: jnp.ndarray  # a survival interrupt completed (level refilled)


def _select(c, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(jnp.reshape(c, c.shape + (1,) * (x.ndim - c.ndim)), x, y), a, b)


def n_table(gain_fn, max_deficit: int = 9, max_n: int = 9) -> list[int]:
    """table[d] = smallest n whose gain covers a deficit of d (at least 1)."""
    out = []
    for d in range(max_deficit + 1):
        n = 1
        while n < max_n and gain_fn(n) < d:
            n += 1
        out.append(n)
    return out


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
    # survival interrupts (empty = off)
    surv_slots: Sequence[int] = ()  # slot of each survival skill
    surv_keys: Sequence[int] = ()  # intrinsic index it restores (INTRINSIC_INDEX)
    surv_n_tables: Sequence[Sequence[int]] = ()  # n per deficit, per survival skill
    surv_low: int = 3
    surv_refill_to: int = 8
    surv_timeout: int = 300
    surv_cooldown: int = 50
    # survival *training* stage: the plan step's n depends on the deficit at its start,
    # and fresh worlds start with that intrinsic lowered
    step_refill_key: Sequence[int] | None = None  # per step: intrinsic index or -1
    step_n_tables: Sequence[Sequence[int]] | None = None  # per step: n per deficit
    reset_low_key: int = -1
    reset_low_max: int = 3

    def __post_init__(self):
        self.env = CraftaxClassicSymbolicEnvNoAutoReset()
        self.env_params = self.env.default_params.replace(max_timesteps=self.max_timesteps)
        L = len(self.step_slot)
        self._slot = jnp.asarray(self.step_slot, jnp.int32)
        refill = list(self.step_refill_key) if self.step_refill_key is not None else [-1] * L
        tables = [list(t) for t in self.step_n_tables] if self.step_n_tables is not None else [[n] * 10 for n in self.step_n]
        assert len(refill) == len(tables) == L
        self._refill = jnp.asarray(refill, jnp.int32)
        self._ntab = jnp.asarray(tables, jnp.int32)  # (L, 10)
        self.target_pos = L - 1
        self.K = len(self.surv_slots)
        assert len(self.surv_keys) == len(self.surv_n_tables) == self.K
        if self.K:
            self._sslot = jnp.asarray(self.surv_slots, jnp.int32)
            self._skey = jnp.asarray(self.surv_keys, jnp.int32)
            self._stab = jnp.asarray([list(t) for t in self.surv_n_tables], jnp.int32)  # (K, 10)
        assert len(self.reward_fns) == len(self.done_fns) == max(list(self.step_slot) + list(self.surv_slots)) + 1

    # ------------------------------------------------------------------ obs
    @property
    def obs_dim(self) -> int:
        from scalar.env.abstract_state import POLICY_FEATURE_DIM
        return int(self.env.observation_space(self.env_params).shape[0]) + POLICY_FEATURE_DIM

    def _obs(self, state, z):
        return jnp.concatenate([self.env.get_obs(state).reshape(-1), policy_features(z)])

    def slot_of(self, carry: EnvCarry):
        main = self._slot[carry.pos]
        if not self.K:
            return main
        return jnp.where(carry.surv_active, self._sslot[carry.surv_idx], main)

    def _deficit(self, z, key):
        level = intrinsics(z)[jnp.maximum(key, 0)]
        return jnp.clip(self.surv_refill_to - level, 0, 9)

    def _n_for(self, pos, z_start):
        key = self._refill[pos]
        d = jnp.where(key >= 0, self._deficit(z_start, key), 0)
        return self._ntab[pos, d]

    # ---------------------------------------------------------------- reset
    def _fresh(self, key):
        k_reset, k_low = jax.random.split(key)
        _, s = self.env.reset_env(k_reset, self.env_params)
        if self.reset_low_key >= 0:
            field = INTRINSIC_FIELDS_ENV[self.reset_low_key]
            s = s.replace(**{field: jax.random.randint(k_low, (), 1, self.reset_low_max + 1)})
        return s, abstract_state(s, self.sense_radius)

    def init(self, key, num_envs: int):
        states, zs = jax.vmap(self._fresh)(jax.random.split(key, num_envs))
        zeros = jnp.zeros((num_envs,), jnp.int32)
        f = jnp.zeros((num_envs,), bool)
        carry = EnvCarry(
            state=states, z=zs, z_start=zs, pos=zeros,
            cur_n=jax.vmap(self._n_for)(zeros, zs), skill_t=zeros,
            from_frontier=f, fr_state=states, fr_z=zs, fr_valid=f,
            surv_active=f, surv_idx=zeros, surv_n=zeros + 1, surv_start=zs, surv_t=zeros, surv_cool=zeros,
        )
        return carry, jax.vmap(self._obs)(states, zs)

    def init_from_frontier(self, key, num_envs: int, fr_state, fr_z):
        """Like init, but every env starts at the target skill from one of the given frontier
        states (cycled), and keeps them for later restores. Used by trajectory collection so it
        sees the target skill even when fresh worlds rarely get through the whole prefix."""
        carry, _ = self.init(key, num_envs)
        k = jax.tree_util.tree_leaves(fr_z)[0].shape[0]
        idx = jnp.arange(num_envs) % k
        st = jax.tree_util.tree_map(lambda x: x[idx], fr_state)
        zs = jax.tree_util.tree_map(lambda x: x[idx], fr_z)
        pos = jnp.full((num_envs,), self.target_pos, jnp.int32)
        on = jnp.ones((num_envs,), bool)
        carry = carry.replace(state=st, z=zs, z_start=zs, pos=pos, cur_n=jax.vmap(self._n_for)(pos, zs),
                              from_frontier=on, fr_state=st, fr_z=zs, fr_valid=on)
        return carry, jax.vmap(self._obs)(st, zs)

    # ----------------------------------------------------------------- step
    def _transition(self, carry: EnvCarry, action, key):
        """Per-env transition without reset. Returns (continuing carry, info)."""
        _, s2, _, game_over, _ = self.env.step_env(key, carry.state, action, self.env_params)
        z2 = abstract_state(s2, self.sense_radius)
        surv = carry.surv_active if self.K else jnp.zeros((), bool)
        slot = self.slot_of(carry)
        n = jnp.where(surv, carry.surv_n, carry.cur_n)
        start = _select(surv, carry.surv_start, carry.z_start)
        args = (carry.z, z2, start, n)
        r = jax.lax.switch(slot, [lambda *a, f=f: jnp.asarray(f(*a), jnp.float32) for f in self.reward_fns], *args)
        d = jax.lax.switch(slot, [lambda *a, f=f: jnp.asarray(f(*a)).astype(bool) for f in self.done_fns], *args)

        # plan skill (only advances while no interrupt is running)
        main_d = d & ~surv
        t1 = carry.skill_t + (~surv).astype(jnp.int32)
        timeout = (t1 >= self.skill_timeout) & ~main_d & ~surv
        is_target = carry.pos == self.target_pos
        success = main_d & is_target
        advance = main_d & ~is_target
        ep_end = success | game_over | timeout

        new_pos = jnp.where(advance, carry.pos + 1, carry.pos)
        save = advance & (new_pos == self.target_pos) & ~game_over & ~carry.from_frontier
        cont = carry.replace(
            state=s2, z=z2,
            z_start=_select(advance, z2, carry.z_start),
            pos=new_pos,
            cur_n=jnp.where(advance, self._n_for(new_pos, z2), carry.cur_n),
            skill_t=jnp.where(advance, 0, t1),
            fr_state=_select(save, s2, carry.fr_state),
            fr_z=_select(save, z2, carry.fr_z),
            fr_valid=carry.fr_valid | save,
        )

        # survival interrupts
        surv_t1 = carry.surv_t + 1
        surv_to = surv & ~d & (surv_t1 >= self.surv_timeout)  # gave up: cooldown before the next
        surv_end = (surv & d) | surv_to
        start_int = jnp.zeros((), bool)
        if self.K:
            levels = intrinsics(z2)[self._skey]  # (K,)
            low = levels <= self.surv_low
            free = (~surv | (surv_end & ~surv_to)) & (carry.surv_cool <= 0) & ~ep_end
            start_int = free & low.any()
            idx = jnp.argmin(jnp.where(low, levels, 99))
            new_n = self._stab[idx, self._deficit(z2, self._skey[idx])]
            active = jnp.where(start_int, True, surv & ~surv_end)
            cool = jnp.where(surv_to, self.surv_cooldown, jnp.maximum(carry.surv_cool - 1, 0))
            cont = cont.replace(
                surv_active=active,
                surv_idx=jnp.where(start_int, idx, carry.surv_idx),
                surv_n=jnp.where(start_int, new_n, carry.surv_n),
                surv_start=_select(start_int, z2, carry.surv_start),
                surv_t=jnp.where(start_int, 0, surv_t1),
                surv_cool=cool,
            )
        seg_done = d | game_over | timeout | surv_end | (start_int & ~surv)
        info = StepInfo(
            reward=r, seg_done=seg_done, success=success,
            attempt_end=ep_end & is_target, on_target=is_target & ~surv,
            game_over=game_over, timeout=timeout, advanced=advance, ep_end=ep_end,
            from_frontier=carry.from_frontier, pos=carry.pos,
            surv=surv, interrupt=start_int, surv_done=surv & d,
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
        reset_pos = jnp.where(use_fr, self.target_pos, 0).astype(jnp.int32)
        zeros = jnp.zeros_like(cont.skill_t)
        reset = cont.replace(
            state=reset_s, z=reset_z, z_start=reset_z, pos=reset_pos,
            cur_n=jax.vmap(self._n_for)(reset_pos, reset_z),
            skill_t=zeros, from_frontier=use_fr,
            surv_active=jnp.zeros_like(cont.surv_active), surv_t=zeros, surv_cool=zeros,
        )
        new = _select(info.ep_end, reset, cont)
        obs = jax.vmap(self._obs)(new.state, new.z)
        return new, obs, info, cont
