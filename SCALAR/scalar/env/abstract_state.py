"""Abstract (symbolic) state z, computed from a Craftax-Classic EnvState.

This is the *only* view of the game that LLM-generated reward / termination code
gets. Every field is documented in `interface_spec.md`, and that file is what the
LLM sees. Keep the two in sync (tests/test_abstract_state.py checks the field list).

All functions are pure JAX and work on a single (unbatched) EnvState; vmap them
for vectorized envs.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
from flax import struct

from craftax.craftax_classic.constants import (
    Achievement,
    BlockType,
    CLOSE_BLOCKS,
    DIRECTIONS,
)
from craftax.craftax_classic.envs.craftax_state import EnvState, Inventory

BIG = 99  # sentinel distance when nothing of a kind is within sensing range

NUM_BLOCKS = len(BlockType)
NUM_ACHIEVEMENTS = len(Achievement)
MOB_NAMES = ("ZOMBIE", "COW", "SKELETON")
NUM_MOBS = len(MOB_NAMES)

INVENTORY_FIELDS = tuple(Inventory.__dataclass_fields__.keys())
TOOL_FIELDS = (
    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
)
INTRINSIC_FIELDS = ("health", "food", "drink", "energy")

# Namespaces exposed to generated code: B.TREE, A.COLLECT_WOOD, M.COW
B = SimpleNamespace(**{b.name: b.value for b in BlockType})
A = SimpleNamespace(**{a.name: a.value for a in Achievement})
M = SimpleNamespace(**{name: i for i, name in enumerate(MOB_NAMES)})

ACHIEVEMENT_NAMES = tuple(a.name.lower() for a in Achievement)
BLOCK_NAMES = tuple(b.name.lower() for b in BlockType)


@struct.dataclass
class AbstractState:
    inventory: Inventory
    health: jnp.ndarray
    food: jnp.ndarray
    drink: jnp.ndarray
    energy: jnp.ndarray
    is_sleeping: jnp.ndarray
    light_level: jnp.ndarray
    achievements: jnp.ndarray  # bool[NUM_ACHIEVEMENTS]
    block_dist: jnp.ndarray  # int32[NUM_BLOCKS]  Manhattan distance to nearest block of type
    block_offset: jnp.ndarray  # int32[NUM_BLOCKS, 2]  (d_row, d_col) to that block
    near_block: jnp.ndarray  # bool[NUM_BLOCKS]  block in one of the 8 surrounding cells
    facing_block: jnp.ndarray  # int32  block type directly in front of the player
    mob_dist: jnp.ndarray  # int32[NUM_MOBS]
    mob_offset: jnp.ndarray  # int32[NUM_MOBS, 2]


ABSTRACT_FIELDS = tuple(AbstractState.__dataclass_fields__.keys())


def _nearest_blocks(state: EnvState, sense_radius: int | None):
    grid = state.map
    h, w = grid.shape
    pos = state.player_position
    dr = jnp.arange(h)[:, None] - pos[0]
    dc = jnp.arange(w)[None, :] - pos[1]
    dist = jnp.abs(dr) + jnp.abs(dc)  # (h, w)
    if sense_radius is not None:
        in_range = jnp.maximum(jnp.abs(dr), jnp.abs(dc)) <= sense_radius
    else:
        in_range = jnp.ones((h, w), dtype=bool)

    types = jnp.arange(NUM_BLOCKS)[:, None, None]
    mask = (grid[None] == types) & in_range[None]  # (NB, h, w)
    masked = jnp.where(mask, dist[None], BIG).reshape(NUM_BLOCKS, -1)
    idx = jnp.argmin(masked, axis=1)
    best = jnp.take_along_axis(masked, idx[:, None], axis=1)[:, 0]
    found = best < BIG
    off = jnp.stack([idx // w - pos[0], idx % w - pos[1]], axis=-1)
    off = jnp.where(found[:, None], off, 0)
    best = jnp.where(found, jnp.minimum(best, BIG), BIG)
    return best.astype(jnp.int32), off.astype(jnp.int32)


def _near_blocks(state: EnvState):
    grid = state.map
    h, w = grid.shape
    cells = state.player_position[None, :] + CLOSE_BLOCKS  # (8, 2)
    inb = (cells[:, 0] >= 0) & (cells[:, 0] < h) & (cells[:, 1] >= 0) & (cells[:, 1] < w)
    cc = jnp.clip(cells, 0, jnp.array([h - 1, w - 1]))
    vals = grid[cc[:, 0], cc[:, 1]]
    vals = jnp.where(inb, vals, -1)
    return (vals[None, :] == jnp.arange(NUM_BLOCKS)[:, None]).any(axis=1)


def _facing_block(state: EnvState):
    grid = state.map
    h, w = grid.shape
    p = state.player_position + DIRECTIONS[state.player_direction]
    inb = (p[0] >= 0) & (p[0] < h) & (p[1] >= 0) & (p[1] < w)
    pc = jnp.clip(p, 0, jnp.array([h - 1, w - 1]))
    return jnp.where(inb, grid[pc[0], pc[1]], BlockType.OUT_OF_BOUNDS.value).astype(jnp.int32)


def _nearest_mob(state: EnvState, mobs, sense_radius: int | None):
    d = mobs.position - state.player_position[None, :]
    dist = jnp.abs(d).sum(-1)
    ok = mobs.mask
    if sense_radius is not None:
        ok = ok & (jnp.abs(d).max(-1) <= sense_radius)
    dist = jnp.where(ok, dist, BIG)
    i = jnp.argmin(dist)
    found = dist[i] < BIG
    return (
        jnp.where(found, jnp.minimum(dist[i], BIG), BIG).astype(jnp.int32),
        jnp.where(found, d[i], 0).astype(jnp.int32),
    )


def abstract_state(state: EnvState, sense_radius: int | None = None) -> AbstractState:
    """Compute z from one (unbatched) EnvState."""
    block_dist, block_offset = _nearest_blocks(state, sense_radius)
    mob_d, mob_o = zip(*[
        _nearest_mob(state, mobs, sense_radius)
        for mobs in (state.zombies, state.cows, state.skeletons)
    ])
    inv = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.int32), state.inventory)
    return AbstractState(
        inventory=inv,
        health=jnp.asarray(state.player_health, jnp.int32),
        food=jnp.asarray(state.player_food, jnp.int32),
        drink=jnp.asarray(state.player_drink, jnp.int32),
        energy=jnp.asarray(state.player_energy, jnp.int32),
        is_sleeping=jnp.asarray(state.is_sleeping, bool),
        light_level=jnp.asarray(state.light_level, jnp.float32),
        achievements=jnp.asarray(state.achievements, bool),
        block_dist=block_dist,
        block_offset=block_offset,
        near_block=_near_blocks(state),
        facing_block=_facing_block(state),
        mob_dist=jnp.stack(mob_d),
        mob_offset=jnp.stack(mob_o),
    )


def inventory_vector(z: AbstractState) -> jnp.ndarray:
    return jnp.stack([getattr(z.inventory, f) for f in INVENTORY_FIELDS]).astype(jnp.int32)


def policy_features(z: AbstractState) -> jnp.ndarray:
    """Extra dense features appended to the Craftax symbolic observation.

    Nearest-block / nearest-mob offsets (as in SCALAR's FC observation),
    scaled into roughly [-1, 1].
    """
    found_b = (z.block_dist < BIG).astype(jnp.float32)
    found_m = (z.mob_dist < BIG).astype(jnp.float32)
    scale = 16.0
    feats = [
        jnp.clip(z.block_offset.astype(jnp.float32) / scale, -1, 1).reshape(-1),
        found_b,
        jnp.clip(z.mob_offset.astype(jnp.float32) / scale, -1, 1).reshape(-1),
        found_m,
    ]
    return jnp.concatenate(feats)


POLICY_FEATURE_DIM = NUM_BLOCKS * 3 + NUM_MOBS * 3
