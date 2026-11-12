import copy

import pytest

from scalar.planner.planner import PlanError, is_feasible, is_novel, plan
from scalar.skills.library import SkillLibrary
from scalar.skills.oracle import oracle_library
from scalar.skills.spec import Gain, Skill


def test_oracle_diamond_plan_golden():
    p = plan(oracle_library(), "diamond")
    assert [repr(s) for s in p.steps] == [
        # table (2 wood) + wood pickaxe (1 wood)
        "collect_wood(2)", "place_table(1)", "collect_wood(1)", "make_wood_pickaxe(1)",
        # furnace (1 stone) is a durable requirement of the iron pickaxe -> first
        "collect_stone(1)", "place_furnace(1)",
        # stone pickaxe is needed to mine iron -> made before topping up consumables
        "collect_wood(1)", "collect_stone(1)", "make_stone_pickaxe(1)",
        # iron pickaxe: 1 wood, 1 stone, 1 coal, 1 iron (nothing collected twice)
        "collect_wood(1)", "collect_stone(1)", "collect_coal(1)", "collect_iron(1)",
        "make_iron_pickaxe(1)", "collect_diamond(1)",
    ]
    assert p.final_inventory["diamond"] == 1
    assert p.final_inventory["wood"] == 0


def test_prefix_for_curriculum():
    p = plan(oracle_library(), "diamond")
    pre = p.prefix_until("make_wood_pickaxe")
    assert pre.skills[-1] == "make_wood_pickaxe"
    assert "collect_stone" not in pre.skills


def test_tools_acquired_once():
    p = plan(oracle_library(), "diamond")
    assert p.skills.count("make_wood_pickaxe") == 1
    assert p.skills.count("place_table") == 1


def test_missing_provider():
    lib = oracle_library()
    lib.remove("collect_coal")
    with pytest.raises(PlanError) as e:
        plan(lib, "diamond")
    assert e.value.missing_key == "coal"


def test_cycle_detected():
    lib = SkillLibrary([
        Skill("a", "", gain={"wood": Gain("inventory")}, requirements={"stone": "lambda n: 1"}),
        Skill("b", "", gain={"stone": Gain("inventory")}, requirements={"wood": "lambda n: 1"}),
    ])
    with pytest.raises(PlanError, match="circular"):
        plan(lib, "wood")


def test_over_capacity_requirement():
    lib = oracle_library()
    s = copy.deepcopy(lib["make_iron_pickaxe"])
    s.requirements["wood"] = "lambda n: 19"  # SCALAR's paper example of an overestimate
    lib.replace(s)
    with pytest.raises(PlanError, match="at most 9") as e:
        plan(lib, "diamond")
    assert e.value.skill == "make_iron_pickaxe"


def test_overestimated_counts_plan_more_collection():
    lib = oracle_library()
    s = copy.deepcopy(lib["make_iron_pickaxe"])
    s.requirements["iron"] = "lambda n: 3"
    lib.replace(s)
    p = plan(lib, "diamond")
    assert any(st.skill == "collect_iron" and st.n == 3 for st in p.steps)


def test_feasible_and_novel():
    lib = oracle_library()
    sword = Skill("make_stone_sword", "", gain={"stone_sword": Gain("inventory", "lambda n: 1")},
                  requirements={"wood": "lambda n: 1", "stone": "lambda n: 1", "crafting_table": "lambda n: 1"})
    assert is_feasible(lib, sword)[0]
    assert is_novel(lib, sword)
    assert is_novel(lib, lib["collect_wood"])  # only wood provider
    chop = Skill("chop_tree", "", gain={"wood": Gain("inventory")})
    lib.add(chop)
    assert not is_novel(lib, chop)
    impossible = Skill("x", "", gain={"sapling": Gain("inventory")}, requirements={"iron_sword": "lambda n: 1"})
    ok, why = is_feasible(lib, impossible)
    assert not ok and "iron_sword" in why
