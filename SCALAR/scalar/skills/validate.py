"""Validation gate for generated reward / termination code (plan Phase 2).

A skill's code must pass all checks before any RL time is spent on it:
  1. static checks + compile (codegen.py)
  2. traces under jit+vmap; outputs are scalars per env, done is boolean-like
  3. on random-rollout transitions: rewards finite and bounded; done is not
     trivially true at the skill's start, and not constantly true
  4. synthetic success: a state where the skill's declared gain has been
     obtained (and its consumption used up) must give done=True and a positive
     reward, and the unchanged state must give done=False.
  5. standstill: a step where nothing changed (prev == curr) gets no positive reward,
     in random states and in states where the skill's requirements hold
  6. repeat: a skill with a non-achievement gain must also be done when its
     achievements were already unlocked (the plan may run it again later).
Error messages are written to be fed back to the LLM.
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from scalar.env.abstract_state import BIG, BLOCK_NAMES, AbstractState, abstract_state

GRASS = BLOCK_NAMES.index("grass")
from scalar.skills.codegen import CodegenError, CompiledSkillFns, compile_skill_code
from scalar.skills.spec import Skill

REWARD_BOUND = 10.0
MAX_DONE_FRACTION = 0.5


@lru_cache(maxsize=2)
def sample_transitions(num_envs: int = 16, steps: int = 128, seed: int = 0):
    """(start, prev, curr) abstract states from random rollouts, flattened."""
    from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

    env = CraftaxClassicSymbolicEnvNoAutoReset()
    params = env.default_params

    def one_env(key):
        k0, k1 = jax.random.split(key)
        _, state = env.reset_env(k0, params)
        z0 = abstract_state(state)

        def step(s, k):
            ka, ks = jax.random.split(k)
            a = jax.random.randint(ka, (), 0, 17)
            _, s2, _, _, _ = env.step_env(ks, s, a, params)
            return s2, (abstract_state(s), abstract_state(s2))

        _, (prev, curr) = jax.lax.scan(step, state, jax.random.split(k1, steps))
        start = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (steps,) + x.shape), z0)
        return start, prev, curr

    out = jax.jit(jax.vmap(one_env))(jax.random.split(jax.random.PRNGKey(seed), num_envs))
    flat = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), out)
    return flat


def _first(z):
    return jax.tree_util.tree_map(lambda x: x[0], z)


def _synthetic_success(skill: Skill, base: AbstractState, n: int):
    """Return (start, success_state) or None if the gain can't be synthesized."""
    start = base
    succ = base
    made_any = False
    for key, g in skill.gain.items():
        amt = max(1, g.amount(n))
        if g.type == "inventory":
            start = start.replace(inventory=start.inventory.replace(**{key: jnp.int32(0)}))
            succ = succ.replace(inventory=succ.inventory.replace(**{key: jnp.int32(min(9, amt))}))
            made_any = True
        elif g.type == "achievement":
            from scalar.env.abstract_state import ACHIEVEMENT_NAMES
            i = ACHIEVEMENT_NAMES.index(key)
            start = start.replace(achievements=start.achievements.at[i].set(False))
            succ = succ.replace(achievements=succ.achievements.at[i].set(True))
            made_any = True
        elif g.type == "intrinsic":
            start = start.replace(**{key: jnp.int32(max(0, 9 - amt))})
            succ = succ.replace(**{key: jnp.int32(9)})
            made_any = True
        elif g.type == "placed":
            # the block appears in front of the player (and in the 8 surrounding cells); before, it
            # was nowhere around and the player faced grass (where every placeable can go)
            b = BLOCK_NAMES.index(key)
            start = start.replace(facing_block=jnp.int32(GRASS), near_block=start.near_block.at[b].set(False),
                                  block_dist=start.block_dist.at[b].set(BIG),
                                  block_offset=start.block_offset.at[b].set(jnp.zeros(2, jnp.int32)))
            succ = succ.replace(facing_block=jnp.int32(b), near_block=succ.near_block.at[b].set(True),
                                block_dist=succ.block_dist.at[b].set(1),
                                block_offset=succ.block_offset.at[b].set(jnp.array([0, 1], jnp.int32)))
            made_any = True
    if not made_any:
        return None
    # materials are used up on the same step (placing a table costs wood, crafting costs wood, ...)
    for key, amt in skill.consumed(n).items():
        if key in skill.gain or not hasattr(start.inventory, key):
            continue
        c = max(0, min(8, int(amt)))
        have = c + 1
        start = start.replace(inventory=start.inventory.replace(**{key: jnp.int32(have)}))
        succ = succ.replace(inventory=succ.inventory.replace(**{key: jnp.int32(have - c)}))
    # keep the rest of the state consistent between start and success
    return start, succ


def validate_compiled(skill: Skill, fns: CompiledSkillFns, n: int = 1) -> list[str]:
    errs: list[str] = []
    start, prev, curr = sample_transitions()
    N = prev.health.shape[0]
    nn = jnp.full((N,), n, jnp.int32)

    try:
        done = jax.jit(jax.vmap(fns.is_done))(prev, curr, start, nn)
        rew = jax.jit(jax.vmap(fns.reward))(prev, curr, start, nn)
    except Exception as e:
        msg = str(e).splitlines()[0][:300]
        return [f"code failed under jax.jit/vmap: {type(e).__name__}: {msg}"]

    if done.shape != (N,):
        errs.append(f"task_is_done must return a scalar per call; got shape {done.shape[1:]}")
    if rew.shape != (N,):
        errs.append(f"task_reward must return a scalar per call; got shape {rew.shape[1:]}")
    if errs:
        return errs
    if not (jnp.issubdtype(done.dtype, jnp.bool_) or jnp.issubdtype(done.dtype, jnp.integer)):
        errs.append(f"task_is_done must return a bool; got dtype {done.dtype}")
    rew = np.asarray(rew, np.float64)
    done = np.asarray(done).astype(bool)
    if not np.all(np.isfinite(rew)):
        errs.append("task_reward produced NaN or inf on ordinary game states")
    elif np.abs(rew).max() > REWARD_BOUND:
        errs.append(f"task_reward magnitude {np.abs(rew).max():.2f} exceeds bound {REWARD_BOUND}")
    if done.mean() > MAX_DONE_FRACTION:
        errs.append(f"task_is_done is True on {done.mean():.0%} of random transitions; it should only be True once the goal is achieved")

    errs += _standstill_check(skill, fns, start, curr, n)

    # trivially done at start?
    s0 = _first(start)
    try:
        d0 = bool(fns.is_done(s0, s0, s0, jnp.int32(n)))
        r0 = float(fns.reward(s0, s0, s0, jnp.int32(n)))
    except Exception as e:
        return errs + [f"code failed on a single state: {type(e).__name__}: {str(e)[:200]}"]
    if d0:
        errs.append("task_is_done is True when nothing has happened since the skill started (prev == curr == start)")

    syn = _synthetic_success(skill, s0, n)
    if syn is not None:
        st, succ = syn
        try:
            d_succ = bool(fns.is_done(st, succ, st, jnp.int32(n)))
            d_none = bool(fns.is_done(st, st, st, jnp.int32(n)))
            r_succ = float(fns.reward(st, succ, st, jnp.int32(n)))
            r_none = float(fns.reward(st, st, st, jnp.int32(n)))
        except Exception as e:
            return errs + [f"code failed on synthetic states: {type(e).__name__}: {str(e)[:200]}"]
        gains = ", ".join(f"{k} +{max(1, g.amount(n))}, from its gain expression `{g.expression}` at n={n}"
                          for k, g in skill.gain.items())
        if not d_succ:
            errs.append(f"task_is_done is False in a state where the declared gain was obtained ({gains}); it must be True")
        if d_none:
            errs.append("task_is_done is True although the declared gain was not obtained")
        if not r_succ > r_none:
            errs.append(f"task_reward is not higher on the step the gain is obtained ({gains}) than on a step with no progress (got {r_succ:.3f} vs {r_none:.3f})")
        errs += _repeat_check(skill, fns, st, succ, n)
        if d_succ:
            errs += _detour_check(skill, fns, st, succ, n)
    return errs


def _detour_check(skill: Skill, fns: CompiledSkillFns, st: AbstractState, succ: AbstractState, n: int) -> list[str]:
    """The agent may pick up more of a consumed material during the skill before using it
    (e.g. mine one more stone to clear a spot, then place the furnace). The gain is still
    obtained, so task_is_done must be True. A check on the net change since `start` misses
    it (OSCAR M6 run 3: every eval episode placed a furnace, but in 65% place_furnace never
    finished, and the agent stayed on that step until it died)."""
    keys = [k for k in skill.consumed(n)
            if k not in skill.gain and hasattr(st.inventory, k) and int(getattr(st.inventory, k)) <= 8]
    if not keys:
        return []
    plus1 = lambda z: z.replace(inventory=z.inventory.replace(**{k: getattr(z.inventory, k) + 1 for k in keys}))
    prev, curr = plus1(st), plus1(succ)  # collected one more, then used the material on the gain step
    try:
        d = bool(fns.is_done(prev, curr, st, jnp.int32(n)))
    except Exception as e:
        return [f"code failed on synthetic states: {type(e).__name__}: {str(e)[:200]}"]
    if d:
        return []
    mats = ", ".join(keys)
    return [(f"task_is_done is False when the agent collected one more {mats} during the skill and then obtained "
             f"the gain: {mats} at the end is not lower than at `start`, although it was used on the step the gain "
             "was obtained. Detect the result itself (the placed block in front of / next to the player, the crafted "
             f"item, the achievement) or the drop in {mats} from `prev` to `curr` on that step, not the net change "
             f"in {mats} since `start`.")]


STANDSTILL_EPS = 1e-6


def _ready_states(skill: Skill, z: AbstractState, n: int) -> AbstractState:
    """z (batched) with the skill's requirements met: the states the skill actually runs in."""
    from scalar.skills.spec import key_type
    inv = {}
    for key, amt in skill.required(n).items():
        t = key_type(key)
        if t == "inventory":
            inv[key] = jnp.maximum(getattr(z.inventory, key), min(9, int(amt)))
        elif t == "placed":
            b = BLOCK_NAMES.index(key)
            z = z.replace(near_block=z.near_block.at[:, b].set(True), block_dist=z.block_dist.at[:, b].set(1))
        elif t == "intrinsic":
            z = z.replace(**{key: jnp.maximum(getattr(z, key), min(9, int(amt)))})
    if inv:
        z = z.replace(inventory=z.inventory.replace(**inv))
    return z


def _standstill_check(skill: Skill, fns: CompiledSkillFns, start: AbstractState, curr: AbstractState, n: int) -> list[str]:
    """A step where nothing changed (prev == curr) must not be rewarded. Otherwise the agent
    is paid every step for staying near/facing something or holding an item, and learns to
    stay instead of finishing the skill (OSCAR M6 run 1: place_furnace paid for being near the
    table, collect_drink for being near water; 92% of deaths came during survival skills).
    Awake states only: see below."""
    N = curr.health.shape[0]
    nn = jnp.full((N,), n, jnp.int32)
    # A sleeping agent has no control (Craftax replaces its actions with NOOP), so a reward
    # for staying asleep can't be farmed; only awake states are tested.
    awake = lambda z: z.replace(is_sleeping=jnp.zeros_like(z.is_sleeping))
    raw, ready = awake(curr), awake(_ready_states(skill, curr, n))
    # everything visible close by (bonuses gated on seeing e.g. a diamond), and facing each block type
    # (and holding some of every item: bonuses for carrying stone, a pickaxe, ...)
    inv = ready.inventory
    rich = ready.replace(block_dist=jnp.minimum(ready.block_dist, 3), mob_dist=jnp.minimum(ready.mob_dist, 3),
                         inventory=inv.replace(**{f: jnp.maximum(getattr(inv, f), 2) for f in inv.__dataclass_fields__}))
    k = min(64, N)
    few = jax.tree_util.tree_map(lambda x: x[:k], rich)
    facing = jax.tree_util.tree_map(lambda x: jnp.concatenate([x] * len(BLOCK_NAMES)), few)
    facing = facing.replace(facing_block=jnp.repeat(jnp.arange(len(BLOCK_NAMES), dtype=jnp.int32), k))
    rf = jax.jit(jax.vmap(fns.reward))
    nf = jnp.full((k * len(BLOCK_NAMES),), n, jnp.int32)
    try:
        r = np.concatenate([np.asarray(rf(raw, raw, start, nn)), np.asarray(rf(ready, ready, ready, nn)),
                            np.asarray(rf(rich, rich, rich, nn)), np.asarray(rf(facing, facing, facing, nf))])
    except Exception as e:
        return [f"code failed under jax.jit/vmap: {type(e).__name__}: {str(e).splitlines()[0][:300]}"]
    bad = r > STANDSTILL_EPS
    if not bad.any():
        return []
    return [(f"task_reward is positive (up to {r.max():.4f}) on steps where nothing changed (prev == curr), in "
             f"{bad.mean():.0%} of tested states. The agent would be paid every step for standing still, and would "
             "learn to stay instead of finishing the skill. Every dense term must be a difference between `prev` and "
             "`curr` (e.g. prev.block_dist[B.X] - curr.block_dist[B.X]), never a bonus for being near/facing "
             "something or holding an item.")]


def _repeat_check(skill: Skill, fns: CompiledSkillFns, st: AbstractState, succ: AbstractState, n: int) -> list[str]:
    """A skill with an inventory/intrinsic gain can run again later in the same episode
    (e.g. collect_wood before and after placing a table). By then its achievements are
    already unlocked and stay unlocked, so task_is_done must not depend on unlocking them
    (OSCAR run 4 stalled for 260M frames on exactly that)."""
    if all(g.type == "achievement" for g in skill.gain.values()):
        return []
    ach_keys = [k for k, g in skill.gain.items() if g.type == "achievement"]
    st2 = st.replace(achievements=jnp.ones_like(st.achievements))
    succ2 = succ.replace(achievements=jnp.ones_like(succ.achievements))
    try:
        d = bool(fns.is_done(st2, succ2, st2, jnp.int32(n)))
    except Exception as e:
        return [f"code failed on synthetic states: {type(e).__name__}: {str(e)[:200]}"]
    if d:
        return []
    other = ", ".join(k for k, g in skill.gain.items() if g.type != "achievement")
    return [("task_is_done is False when the skill is executed a second time in an episode: the gain "
             f"({other}) was obtained, but achievements were already unlocked at `start`. Achievements unlock "
             "only once per episode, so task_is_done must not require "
             + (f"a newly unlocked achievement ({', '.join(ach_keys)})" if ach_keys else "a newly unlocked achievement")
             + "; check the inventory/stat gain instead.")]


def validate_skill(skill: Skill, n_values=(1, 2)) -> tuple[CompiledSkillFns | None, list[str]]:
    if not skill.reward_code:
        return None, [f"{skill.name}: no reward code"]
    try:
        fns = compile_skill_code(skill.reward_code)
    except CodegenError as e:
        return None, [str(e)]
    errs: list[str] = []
    for n in n_values:
        for e in validate_compiled(skill, fns, n):
            if e not in errs:
                errs.append(e if n == 1 else f"(n={n}) {e}")
    return (fns if not errs else None), errs
