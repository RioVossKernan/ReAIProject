# State interface (what your code can read)

You write JAX code that reads an *abstract state* object. This is an API reference
only. It lists what can be observed, not how the game works.

## Inventory
`z.inventory.<field>`: int, each in 0..9. Fields:
`wood, stone, coal, iron, diamond, sapling, wood_pickaxe, stone_pickaxe, iron_pickaxe, wood_sword, stone_sword, iron_sword`

## Player status (int, 0..9)
`z.health, z.food, z.drink, z.energy`
`z.is_sleeping` (bool), `z.light_level` (float, 1.0 = day, lower = night)

## Achievements
`z.achievements[A.<NAME>]`: bool. True once unlocked in this episode. Names:
`COLLECT_WOOD, PLACE_TABLE, EAT_COW, COLLECT_SAPLING, COLLECT_DRINK, MAKE_WOOD_PICKAXE, MAKE_WOOD_SWORD, PLACE_PLANT, DEFEAT_ZOMBIE, COLLECT_STONE, PLACE_STONE, EAT_PLANT, DEFEAT_SKELETON, MAKE_STONE_PICKAXE, MAKE_STONE_SWORD, WAKE_UP, PLACE_FURNACE, COLLECT_COAL, COLLECT_IRON, COLLECT_DIAMOND, MAKE_IRON_PICKAXE, MAKE_IRON_SWORD`

## World around the player
Block types `B.<NAME>`:
`INVALID, OUT_OF_BOUNDS, GRASS, WATER, STONE, TREE, WOOD, PATH, COAL, IRON, DIAMOND, CRAFTING_TABLE, FURNACE, SAND, LAVA, PLANT, RIPE_PLANT`

- `z.block_dist[B.X]`: int. Manhattan distance to the nearest block of type X (`BIG` = 99 if none is visible).
- `z.block_offset[B.X]`: int[2]. (row, col) offset to that block.
- `z.near_block[B.X]`: bool. A block of type X is in one of the 8 cells around the player.
- `z.facing_block`: int. Block type in the cell the player is facing.

Creatures `M.<NAME>`: `ZOMBIE, COW, SKELETON`
- `z.mob_dist[M.X]`: int. Distance to the nearest creature of that kind (`BIG` if none).
- `z.mob_offset[M.X]`: int[2]

## Functions you write
Every skill gets two functions. Both are called once per environment step:

```python
def task_is_done(prev, curr, start, n):
    # prev: state before this step; curr: state after this step
    # start: state when this skill began; n: how many times the skill must be achieved
    # return: a JAX bool scalar, True when the skill has achieved its goal n times
    ...

def task_reward(prev, curr, start, n):
    # return: a JAX float scalar
    ...
```

Rules:
- Use only `jnp`, `A`, `B`, `M`, `BIG` and the fields above. No imports.
- **No Python `if`, `for`, `while` or `and`/`or` on state values.** Use `jnp.where`, `jnp.logical_and`, `jnp.logical_or`, `&`, `|`, `jnp.minimum`, etc.
- No state may be kept between calls. Measure progress against `start`. For example, "collected n wood" is `curr.inventory.wood - start.inventory.wood >= n`.
- Return scalars only (no arrays of shape > 0).
