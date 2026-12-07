"""Ground-truth ("oracle") skill library for Craftax-Classic.

Quantities come from the Craftax-Classic source (craftax_classic/game_logic.py).
Used ONLY for: unit tests, debugging RL without the LLM (milestones M1/M2/M5),
fault-injection tests, and the upper-bound baseline. Never shown to the LLM.

    place table      : 2 wood                         (consumed)
    wood pickaxe     : 1 wood, near table             (consumed wood)
    stone (mine)     : wood_pickaxe
    stone pickaxe    : 1 wood + 1 stone, near table
    furnace          : 1 stone  (no table needed in Craftax-Classic)
    coal (mine)      : wood_pickaxe
    iron (mine)      : stone_pickaxe
    iron pickaxe     : 1 wood, 1 stone, 1 coal, 1 iron, near table AND furnace
    diamond (mine)   : iron_pickaxe
"""
from __future__ import annotations

from scalar.skills.library import SkillLibrary
from scalar.skills.spec import Gain, Skill


def _dense_toward(blocks: list[str], coef: float = 0.01) -> str:
    terms = []
    for b in blocks:
        terms.append(
            f"jnp.where((prev.block_dist[B.{b}] < BIG) & (curr.block_dist[B.{b}] < BIG), "
            f"(prev.block_dist[B.{b}] - curr.block_dist[B.{b}]).astype(jnp.float32), 0.0)"
        )
    return f"{coef} * (" + " + ".join(terms) + ")"


def collect_code(item: str, block: str) -> str:
    return f'''
def task_is_done(prev, curr, start, n):
    return (curr.inventory.{item} - start.inventory.{item}) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.inventory.{item} - prev.inventory.{item}, 0).astype(jnp.float32)
    dense = {_dense_toward([block])}
    return sparse + (sparse == 0.0) * dense
'''


def craft_code(tool: str, stations: list[str]) -> str:
    # tools are binary: the gain is 1 regardless of n
    return f'''
def task_is_done(prev, curr, start, n):
    return (curr.inventory.{tool} - start.inventory.{tool}) >= 1

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.inventory.{tool} - prev.inventory.{tool}, 0).astype(jnp.float32)
    dense = {_dense_toward(stations)}
    return sparse + (sparse == 0.0) * dense
'''


def place_code(block: str, item: str) -> str:
    # placed in front of the player, and the material was used up on this step
    return f'''
def task_is_done(prev, curr, start, n):
    return (curr.facing_block == B.{block}) & (prev.facing_block != B.{block}) & (curr.inventory.{item} < prev.inventory.{item})

def task_reward(prev, curr, start, n):
    return task_is_done(prev, curr, start, n).astype(jnp.float32)
'''


def oracle_skills() -> list[Skill]:
    S = []

    def add(name, desc, gain, req=None, cons=None, ephemeral=False, code=None):
        S.append(Skill(name=name, description=desc, gain=gain, requirements=req or {},
                       consumption=cons or {}, ephemeral=ephemeral, reward_code=code,
                       verified=True, origin="oracle"))

    inv = lambda e="lambda n: n": Gain("inventory", e)
    one = lambda: Gain("inventory", "lambda n: 1")

    add("collect_wood", "Collect wood from trees.", {"wood": inv()}, code=collect_code("wood", "TREE"))
    add("place_table", "Place a crafting table.", {"crafting_table": Gain("placed", "lambda n: 1")},
        req={"wood": "lambda n: 2"}, cons={"wood": "lambda n: 2"}, ephemeral=True,
        code=place_code("CRAFTING_TABLE", "wood"))
    add("make_wood_pickaxe", "Craft a wood pickaxe at a table.", {"wood_pickaxe": one()},
        req={"wood": "lambda n: 1", "crafting_table": "lambda n: 1"}, cons={"wood": "lambda n: 1"},
        code=craft_code("wood_pickaxe", ["CRAFTING_TABLE"]))
    add("collect_stone", "Mine stone.", {"stone": inv()}, req={"wood_pickaxe": "lambda n: 1"},
        code=collect_code("stone", "STONE"))
    add("make_stone_pickaxe", "Craft a stone pickaxe at a table.", {"stone_pickaxe": one()},
        req={"wood": "lambda n: 1", "stone": "lambda n: 1", "crafting_table": "lambda n: 1"},
        cons={"wood": "lambda n: 1", "stone": "lambda n: 1"},
        code=craft_code("stone_pickaxe", ["CRAFTING_TABLE"]))
    add("place_furnace", "Place a furnace.", {"furnace": Gain("placed", "lambda n: 1")},
        req={"stone": "lambda n: 1"}, cons={"stone": "lambda n: 1"}, ephemeral=True,
        code=place_code("FURNACE", "stone"))
    add("collect_coal", "Mine coal.", {"coal": inv()}, req={"wood_pickaxe": "lambda n: 1"},
        code=collect_code("coal", "COAL"))
    add("collect_iron", "Mine iron.", {"iron": inv()}, req={"stone_pickaxe": "lambda n: 1"},
        code=collect_code("iron", "IRON"))
    add("make_iron_pickaxe", "Craft an iron pickaxe near a table and furnace.", {"iron_pickaxe": one()},
        req={"wood": "lambda n: 1", "stone": "lambda n: 1", "coal": "lambda n: 1", "iron": "lambda n: 1",
             "crafting_table": "lambda n: 1", "furnace": "lambda n: 1"},
        cons={"wood": "lambda n: 1", "stone": "lambda n: 1", "coal": "lambda n: 1", "iron": "lambda n: 1"},
        code=craft_code("iron_pickaxe", ["CRAFTING_TABLE", "FURNACE"]))
    add("collect_diamond", "Mine a diamond.", {"diamond": inv()}, req={"iron_pickaxe": "lambda n: 1"},
        code=collect_code("diamond", "DIAMOND"))
    # survival skills (not on the diamond path; run as interrupts when an intrinsic runs low)
    add("collect_drink", "Drink water from a lake.", {"drink": Gain("intrinsic", "lambda n: n")},
        code='''
def task_is_done(prev, curr, start, n):
    return (curr.drink - start.drink) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.drink - prev.drink, 0).astype(jnp.float32)
    dense = ''' + _dense_toward(["WATER"]) + '''
    return sparse + (sparse == 0.0) * dense
''')
    add("eat_cow", "Hit a cow until it is defeated and eaten; restores food.",
        {"food": Gain("intrinsic", "lambda n: 6*n"), "eat_cow": Gain("achievement", "lambda n: 1")},
        code='''
def task_is_done(prev, curr, start, n):
    need = jnp.maximum(jnp.minimum(6 * n, 9 - start.food), 1)  # food is capped at 9
    return (curr.food - start.food) >= need

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.food - prev.food, 0).astype(jnp.float32)
    dense = 0.01 * jnp.where((prev.mob_dist[M.COW] < BIG) & (curr.mob_dist[M.COW] < BIG),
                             (prev.mob_dist[M.COW] - curr.mob_dist[M.COW]).astype(jnp.float32), 0.0)
    return sparse + (sparse == 0.0) * dense
''')
    add("sleep", "Sleep to restore energy.", {"energy": Gain("intrinsic", "lambda n: n")},
        code='''
def task_is_done(prev, curr, start, n):
    return (curr.energy - start.energy) >= n

def task_reward(prev, curr, start, n):
    sparse = jnp.maximum(curr.energy - prev.energy, 0).astype(jnp.float32)
    dense = 0.01 * curr.is_sleeping.astype(jnp.float32)
    return sparse + (sparse == 0.0) * dense
''')
    return S


def oracle_library() -> SkillLibrary:
    return SkillLibrary(oracle_skills())
