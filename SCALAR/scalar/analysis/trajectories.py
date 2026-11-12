"""Collect target-skill executions with the current policy and summarize them for
the LLM (SCALAR §4.4 Trajectory Analysis).

Each segment is one attempt at the target skill: from the step the target skill
became active (after its prerequisites, or after a frontier restore) to the step
the attempt ended (success, death, or timeout). We keep the full sequence of
compact states, not just the endpoints, because endpoints alone can hide
requirements the policy compensated for (e.g. it collected extra iron mid-skill).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from craftax.craftax_classic.constants import Action, BlockType

from scalar.env.abstract_state import ACHIEVEMENT_NAMES, INTRINSIC_FIELDS, INVENTORY_FIELDS, inventory_vector
from scalar.rl import networks
from scalar.rl.ppo import PPOStage

ACTION_NAMES = [a.name.lower() for a in Action]
NEAR_TRACKED = (("crafting_table", BlockType.CRAFTING_TABLE.value), ("furnace", BlockType.FURNACE.value),
                ("water", BlockType.WATER.value))


def _compact(z):
    """int8 vector: inventory(12) | intrinsics(4) | achievements(22) | near(3)."""
    intr = jnp.stack([z.health, z.food, z.drink, z.energy])
    near = jnp.stack([z.near_block[b] for _, b in NEAR_TRACKED])
    return jnp.concatenate([inventory_vector(z), intr, z.achievements.astype(jnp.int32),
                            near.astype(jnp.int32)]).astype(jnp.int8)


NI, NT, NA = len(INVENTORY_FIELDS), len(INTRINSIC_FIELDS), len(ACHIEVEMENT_NAMES)


@dataclass
class Segment:
    outcome: str  # success | death | timeout
    start: np.ndarray
    end: np.ndarray
    steps: list = field(default_factory=list)  # (t, pre, post, action)
    from_frontier: bool = False

    @property
    def length(self):
        return len(self.steps)


def collect_segments(stage: PPOStage, params, key, num_envs: int, num_steps: int) -> list[Segment]:
    ex = stage.executor

    @jax.jit
    def run(params, key):
        k_init, k_run = jax.random.split(key)
        carry, obs = ex.init(k_init, num_envs)

        def step(state, k):
            carry, obs = state
            ka, ke = jax.random.split(k)
            slot = ex.slot_of(carry)
            logits, _ = networks.apply(params, obs, slot, stage.slot_ids)
            a = jax.random.categorical(ka, logits)
            pre = jax.vmap(_compact)(carry.z)
            on_target = carry.pos == ex.target_pos
            ff = carry.from_frontier
            cont, info = jax.vmap(ex._transition)(carry, a, jax.random.split(ke, num_envs))
            post = jax.vmap(_compact)(cont.z)
            carry2, obs2, _ = ex.step(carry, a, ke)  # same transition + resets
            rec = (pre, post, a.astype(jnp.int8), on_target, info.success, info.attempt_end,
                   info.game_over, info.timeout, ff)
            return (carry2, obs2), rec

        _, recs = jax.lax.scan(step, (carry, obs), jax.random.split(k_run, num_steps))
        return recs

    pre, post, act, on_t, succ, att_end, over, tout, ff = map(np.asarray, run(params, key))
    segs: list[Segment] = []
    for e in range(num_envs):
        cur = None
        for t in range(num_steps):
            if on_t[t, e]:
                if cur is None:
                    cur = Segment(outcome="", start=pre[t, e], end=pre[t, e], from_frontier=bool(ff[t, e]))
                cur.steps.append((len(cur.steps), pre[t, e], post[t, e], int(act[t, e])))
                if att_end[t, e]:
                    cur.end = post[t, e]
                    cur.outcome = "success" if succ[t, e] else ("death" if over[t, e] else "timeout")
                    segs.append(cur)
                    cur = None
            else:
                cur = None
    return segs


# ---------------------------------------------------------------- summaries
def _inv_str(v):
    items = [f"{INVENTORY_FIELDS[i]}={int(v[i])}" for i in range(NI) if v[i] > 0]
    return "{" + ", ".join(items) + "}" if items else "{}"


def _intr_str(v):
    return ", ".join(f"{INTRINSIC_FIELDS[i]}={int(v[NI + i])}" for i in range(NT))


def _near_str(v):
    base = NI + NT + NA
    near = [name for j, (name, _) in enumerate(NEAR_TRACKED) if v[base + j]]
    return ", ".join(near) if near else "nothing tracked"


def _events(seg: Segment, max_events: int = 40):
    ev = []
    for t, pre, post, a in seg.steps:
        ch = []
        for i in range(NI):
            d = int(post[i]) - int(pre[i])
            if d:
                ch.append(f"{INVENTORY_FIELDS[i]} {d:+d}")
        for i in range(NT):
            d = int(post[NI + i]) - int(pre[NI + i])
            if d and (INTRINSIC_FIELDS[i] == "health" or post[NI + i] <= 2):
                ch.append(f"{INTRINSIC_FIELDS[i]} {d:+d} (now {int(post[NI + i])})")
        for i in range(NA):
            if post[NI + NT + i] and not pre[NI + NT + i]:
                ch.append(f"achievement {ACHIEVEMENT_NAMES[i]}")
        base = NI + NT + NA
        for j, (name, _) in enumerate(NEAR_TRACKED[:2]):
            if post[base + j] != pre[base + j]:
                ch.append(f"{'now' if post[base + j] else 'no longer'} next to {name}")
        if ch:
            ev.append(f"t={t} [{ACTION_NAMES[a]}]: " + "; ".join(ch))
    if len(ev) > max_events:
        ev = ev[: max_events // 2] + [f"... ({len(ev) - max_events} more events) ..."] + ev[-max_events // 2:]
    return ev


def summarize(seg: Segment, idx: int) -> str:
    acts = collections.Counter(ACTION_NAMES[a] for _, _, _, a in seg.steps)
    top = ", ".join(f"{k} {v}" for k, v in acts.most_common(8))
    lines = [f"Execution {idx} ({seg.outcome}, {seg.length} steps{', restored from checkpoint' if seg.from_frontier else ''}):",
             f"  start: inventory {_inv_str(seg.start)}; {_intr_str(seg.start)}; next to: {_near_str(seg.start)}"]
    ev = _events(seg)
    lines.append("  events:" + ("" if ev else " none"))
    lines += ["    " + e for e in ev]
    lines.append(f"  end: inventory {_inv_str(seg.end)}; {_intr_str(seg.end)}")
    lines.append(f"  actions: {top}")
    return "\n".join(lines)


def summarize_many(segs: list[Segment], k: int) -> str:
    return "\n\n".join(summarize(s, i + 1) for i, s in enumerate(segs[:k]))
