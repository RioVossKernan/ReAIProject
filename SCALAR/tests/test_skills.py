import pytest

from scalar.skills import exprs
from scalar.skills.codegen import CodegenError, compile_skill_code
from scalar.skills.library import SkillLibrary
from scalar.skills.oracle import collect_code, oracle_library
from scalar.skills.spec import Gain, Skill, check_skill
from scalar.skills.validate import validate_skill


# ---------------------------------------------------------------- exprs
@pytest.mark.parametrize("src,n,expected", [
    ("lambda n: n", 3, 3),
    ("lambda n: 2*n + 1", 2, 5),
    ("lambda k: max(1, k//2)", 5, 2),
    ("3", 7, 3),
    ("lambda n: n/2", 3, 2),  # rounded up
    ("lambda n: 1 - n", 5, 0),  # clamped at 0
])
def test_exprs(src, n, expected):
    assert exprs.evaluate(src, n) == expected


@pytest.mark.parametrize("src", [
    "__import__('os').system('ls')", "lambda n: n.__class__", "lambda n, m: n",
    "lambda n: foo(n)", "lambda n: [n]", "lambda n: 1/0", "",
])
def test_exprs_rejects(src):
    with pytest.raises(exprs.ExprError):
        exprs.evaluate(src, 1)


# ---------------------------------------------------------------- spec
def test_oracle_specs_are_valid():
    for s in oracle_library():
        assert check_skill(s) == [], s.name


def test_check_skill_catches_errors():
    s = Skill("bad", "x", gain={"wod": Gain("inventory")},
              requirements={"wood": "lambda n: 1"},
              consumption={"wood": "lambda n: 2", "wood_pickaxe": "lambda n: 1"})
    errs = " | ".join(check_skill(s))
    assert "'wod' is not a valid inventory" in errs
    assert "requires less 'wood'" in errs
    assert "does not require it" in errs  # wood_pickaxe consumed but not required
    assert "tools are durable" in errs


def test_skill_roundtrip_and_signature():
    lib = oracle_library()
    d = lib.to_dict()
    lib2 = SkillLibrary.from_dict(d)
    for s in lib:
        assert lib2[s.name].spec_signature() == s.spec_signature()
    # LLM-style JSON (skill_name, bare gain expression)
    s = Skill.from_dict({"skill_name": "collect_wood", "description": "d", "gain": {"wood": "lambda n: n"},
                         "requirements": {}, "consumption": {}, "ephemeral": False})
    assert s.gain["wood"].type == "inventory"


def test_library_ids_stable():
    lib = oracle_library()
    i = lib.ids["collect_stone"]
    s = lib["collect_stone"]
    lib.remove("collect_stone")
    lib.add(s)
    assert lib.ids["collect_stone"] == i
    lib.add(Skill("new_skill", "", gain={"sapling": Gain("inventory")}))
    assert lib.ids["new_skill"] == max(i for n, i in lib.ids.items() if n != "new_skill") + 1


# ---------------------------------------------------------------- codegen
BROKEN = {
    "python if": ("""
def task_is_done(prev, curr, start, n):
    if curr.inventory.wood > start.inventory.wood:
        return True
    return False
def task_reward(prev, curr, start, n):
    return 0.0
""", "Python `if`"),
    "and/or": ("""
def task_is_done(prev, curr, start, n):
    return curr.inventory.wood > 0 and curr.inventory.stone > 0
def task_reward(prev, curr, start, n):
    return 0.0
""", "`and`/`or`"),
    "import": ("""
import os
def task_is_done(prev, curr, start, n):
    return True
def task_reward(prev, curr, start, n):
    return 0.0
""", "imports"),
    "dunder": ("""
def task_is_done(prev, curr, start, n):
    return curr.__class__
def task_reward(prev, curr, start, n):
    return 0.0
""", "private attribute"),
    "unknown name": ("""
def task_is_done(prev, curr, start, n):
    return np.array(True)
def task_reward(prev, curr, start, n):
    return 0.0
""", "unknown name 'np'"),
    "missing fn": ("""
def task_is_done(prev, curr, start, n):
    return True
""", "missing function `task_reward`"),
    "bad signature": ("""
def task_is_done(prev, curr):
    return True
def task_reward(prev, curr, start, n):
    return 0.0
""", "signature"),
    "builtin call": ("""
def task_is_done(prev, curr, start, n):
    return max(curr.inventory.wood, 0) > 0
def task_reward(prev, curr, start, n):
    return 0.0
""", "call to 'max'"),
    "chained compare": ("""
def task_is_done(prev, curr, start, n):
    return 0 < curr.inventory.wood < 3
def task_reward(prev, curr, start, n):
    return 0.0
""", "chained"),
}


@pytest.mark.parametrize("name", list(BROKEN))
def test_codegen_rejects_broken(name):
    code, msg = BROKEN[name]
    with pytest.raises(CodegenError, match=None) as ei:
        compile_skill_code(code)
    assert msg in str(ei.value), str(ei.value)


def test_codegen_strips_fences():
    code = "```python\n" + collect_code("wood", "TREE") + "\n```"
    compile_skill_code(code)


# ---------------------------------------------------------------- validate
def test_oracle_code_passes_validation():
    for s in oracle_library():
        fns, errs = validate_skill(s)
        assert errs == [], (s.name, errs)


SEMANTIC_BROKEN = {
    "always done": ("""
def task_is_done(prev, curr, start, n):
    return jnp.array(True)
def task_reward(prev, curr, start, n):
    return jnp.float32(0.0)
""", "prev == curr == start"),
    "nan reward": ("""
def task_is_done(prev, curr, start, n):
    return (curr.inventory.wood - start.inventory.wood) >= n
def task_reward(prev, curr, start, n):
    return jnp.log(curr.inventory.wood - curr.inventory.wood - 1.0)
""", "NaN"),
    "wrong item": ("""
def task_is_done(prev, curr, start, n):
    return (curr.inventory.stone - start.inventory.stone) >= n
def task_reward(prev, curr, start, n):
    return (curr.inventory.stone - prev.inventory.stone).astype(jnp.float32)
""", "declared gain was obtained"),
    "array output": ("""
def task_is_done(prev, curr, start, n):
    return curr.near_block
def task_reward(prev, curr, start, n):
    return jnp.float32(0.0)
""", "scalar"),
    "python bool on tracer": ("""
def task_is_done(prev, curr, start, n):
    return bool(curr.inventory.wood > 0)
def task_reward(prev, curr, start, n):
    return jnp.float32(0.0)
""", "call to 'bool'"),
}


@pytest.mark.parametrize("name", list(SEMANTIC_BROKEN))
def test_validation_rejects_semantic_errors(name):
    code, msg = SEMANTIC_BROKEN[name]
    s = Skill("collect_wood", "d", gain={"wood": Gain("inventory")}, reward_code=code)
    fns, errs = validate_skill(s)
    assert fns is None
    assert any(msg in e for e in errs), errs


# ---------------------------------------------------------------- key normalization (OSCAR run 1)
@pytest.mark.parametrize("raw,req,expected", [
    ("A.PLACE_TABLE", True, "crafting_table"),      # the key that broke the first OSCAR run
    ("A.PLACE_TABLE", False, "place_table"),
    ("z.achievements[A.COLLECT_WOOD]", False, "collect_wood"),
    ("z.inventory.wood", False, "wood"),
    ("inventory:stone", False, "stone"),
    ("B.CRAFTING_TABLE", True, "crafting_table"),
    ("B.FURNACE", True, "furnace"),
    ("Table", True, "crafting_table"),
    ("near table", True, "crafting_table"),
    ("Wood_Pickaxe", False, "wood_pickaxe"),
    ("place_furnace", True, "furnace"),
    ("wood", True, "wood"),
])
def test_normalize_key(raw, req, expected):
    from scalar.skills.spec import normalize_key
    assert normalize_key(raw, requirement=req) == expected


def test_llm_style_spec_is_normalized_and_valid():
    s = Skill.from_dict({"skill_name": "make_wood_pickaxe", "description": "",
                         "gain": {"z.inventory.wood_pickaxe": {"type": "inventory", "expression": "lambda n: 1"}},
                         "requirements": {"A.PLACE_TABLE": "lambda n: 1", "inventory.wood": "lambda n: 1"},
                         "consumption": {"wood": "lambda n: 1"}})
    assert s.requirements == {"crafting_table": "lambda n: 1", "wood": "lambda n: 1"}
    assert list(s.gain) == ["wood_pickaxe"]
    assert check_skill(s) == []


def test_invalid_key_error_lists_valid_names():
    s = Skill("x", "", gain={"wood": Gain("inventory")}, requirements={"M.ZOMBIE": "lambda n: 1"})
    err = " ".join(check_skill(s))
    assert "plain lowercase names" in err and "crafting_table" in err


def test_achievement_requirement_rejected():
    """SCALAR E.5 / OSCAR run 4 (eat_plant required the place_plant achievement)."""
    s = Skill("eat_plant", "", gain={"food": Gain("intrinsic")}, requirements={"collect_sapling": "lambda n: 1"})
    assert any("achievements unlock only once" in e for e in check_skill(s))
