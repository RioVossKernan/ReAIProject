import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from craftax.craftax_classic.constants import BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
from craftax.craftax_classic.game_logic import is_near_block

from scalar.env import abstract_state as AS


@pytest.fixture(scope="module")
def rollout_states():
    """A few hundred states from a random rollout (with a biased action mix so we
    see crafting/placement too)."""
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    params = env.default_params
    rng = jax.random.PRNGKey(0)
    _, state = env.reset_env(rng, params)

    def step(carry, key):
        state = carry
        k1, k2 = jax.random.split(key)
        action = jax.random.randint(k1, (), 0, 17)
        _, state, _, _, _ = env.step_env(k2, state, action, params)
        return state, state

    keys = jax.random.split(jax.random.PRNGKey(1), 400)
    _, states = jax.lax.scan(step, state, keys)
    return states


def _unstack(states, i):
    return jax.tree_util.tree_map(lambda x: x[i], states)


def test_fields_match_interface_spec():
    spec = (pathlib.Path(AS.__file__).parent / "interface_spec.md").read_text()
    for f in AS.ABSTRACT_FIELDS:
        if f == "inventory":
            continue
        assert f"z.{f}" in spec, f"field {f} missing from interface_spec.md"
    for f in AS.INVENTORY_FIELDS:
        assert f in spec
    for name in vars(AS.A):
        assert name in spec
    for name in vars(AS.B):
        assert name in spec


def test_abstract_state_matches_raw(rollout_states):
    zs = jax.vmap(AS.abstract_state)(rollout_states)
    for i in range(0, 400, 7):
        s = _unstack(rollout_states, i)
        z = _unstack(zs, i)
        # inventory / intrinsics
        for f in AS.INVENTORY_FIELDS:
            assert int(getattr(z.inventory, f)) == int(getattr(s.inventory, f))
        assert int(z.health) == int(s.player_health)
        assert np.array_equal(np.asarray(z.achievements), np.asarray(s.achievements))
        # near_block agrees with the game's own crafting-proximity check
        for b in (BlockType.CRAFTING_TABLE, BlockType.FURNACE, BlockType.TREE, BlockType.WATER):
            assert bool(z.near_block[b.value]) == bool(is_near_block(s, b.value))
        # nearest block: brute force in numpy
        grid = np.asarray(s.map)
        pos = np.asarray(s.player_position)
        for b in (BlockType.TREE, BlockType.STONE, BlockType.DIAMOND, BlockType.WATER):
            cells = np.argwhere(grid == b.value)
            if len(cells) == 0:
                assert int(z.block_dist[b.value]) == AS.BIG
                continue
            d = np.abs(cells - pos).sum(1)
            assert int(z.block_dist[b.value]) == min(d.min(), AS.BIG)
            off = np.asarray(z.block_offset[b.value])
            assert np.abs(off).sum() == d.min()
            assert grid[pos[0] + off[0], pos[1] + off[1]] == b.value


def test_sense_radius_hides_far_blocks(rollout_states):
    s = _unstack(rollout_states, 0)
    z = AS.abstract_state(s, sense_radius=3)
    assert int(jnp.max(jnp.where(z.block_dist < AS.BIG, z.block_dist, 0))) <= 6


def test_save_restore_bit_exact(rollout_states):
    """Frontier checkpointing primitive: select-based save/restore is exact."""
    a = _unstack(rollout_states, 10)
    b = _unstack(rollout_states, 300)
    sel = lambda c, x, y: jax.tree_util.tree_map(lambda u, v: jnp.where(c, u, v), x, y)
    restored = sel(jnp.array(True), a, b)
    for u, v in zip(jax.tree_util.tree_leaves(restored), jax.tree_util.tree_leaves(a)):
        assert np.array_equal(np.asarray(u), np.asarray(v))


def test_policy_features_shape(rollout_states):
    z = AS.abstract_state(_unstack(rollout_states, 5))
    assert AS.policy_features(z).shape == (AS.POLICY_FEATURE_DIM,)
