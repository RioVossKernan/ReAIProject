"""LLM layer tests with scripted responses (no network)."""
import json
import re

import pytest

from scalar.config import load_config
from scalar.llm import stages
from scalar.llm.client import FakeLLM, LLMCacheMiss, LLMClient, _key, ask_json, extract_json
from scalar.planner.planner import plan
from scalar.skills.library import SkillLibrary
from scalar.skills.oracle import oracle_library
from scalar.skills.spec import Gain, Skill

RULEBOOK = "test rulebook"


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure! Here it is:\n```json\n{"a": [1, 2]}\n```\nDone.', {"a": [1, 2]}),
    ('<think>maybe {"wrong": 1}</think>{"a": 2}', {"a": 2}),
    ('{"a": 1, "b": [1, 2,],}', {"a": 1, "b": [1, 2]}),  # trailing commas
    ('prefix {"s": "brace } inside", "n": {"x": 1}} suffix', {"s": "brace } inside", "n": {"x": 1}}),
    ('{"code": "def f():\\n    return {\\"k\\": 1}"}', {"code": 'def f():\n    return {"k": 1}'}),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_extract_json_failure():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_ask_json_feeds_errors_back():
    answers = iter(['not json', '{"x": 0}', '{"x": 5}'])
    llm = FakeLLM(lambda tag, msgs: next(answers))
    obj, errs = ask_json(llm, "sys", "user", tag="t",
                         validate=lambda o: [] if o.get("x") == 5 else ["x must be 5"])
    assert obj == {"x": 5} and errs == []
    assert len(llm.calls) == 3
    last_msgs = llm.calls[-1][1]
    assert "x must be 5" in last_msgs[-1]["content"]
    assert last_msgs[-2]["role"] == "assistant"


def test_ask_json_gives_up():
    llm = FakeLLM(lambda tag, msgs: '{"x": 0}')
    obj, errs = ask_json(llm, "s", "u", tag="t", validate=lambda o: ["bad"], max_retries=2)
    assert errs == ["bad"] and len(llm.calls) == 3


# ---------------------------------------------------------------- client cache
def test_client_cache_and_staged_mode(tmp_path):
    cfg = load_config().llm
    msgs = [{"role": "user", "content": "hi"}]
    client = LLMClient(cfg, tmp_path, stop_on_cache_miss=True)
    with pytest.raises(LLMCacheMiss):
        client.chat(msgs, tag="x")
    params = {"temperature": float(cfg.temperature), "max_tokens": int(cfg.max_tokens)}
    (tmp_path / f"{_key(cfg.model, msgs, params)}.json").write_text(json.dumps({"response": "cached!"}))
    assert client.chat(msgs, tag="x") == "cached!"
    assert client.usage["cached"] == 1


from tests.helpers import oracle_responder  # noqa: E402


def build_library_with(llm) -> SkillLibrary:
    lib = stages.extract_skills(llm, RULEBOOK)
    for name in list(lib.skills):
        s, errs = stages.infer_prereqs(llm, RULEBOOK, lib, name)
        assert not errs, errs
        lib.replace(s)
    for name in list(lib.skills):
        s, errs = stages.generate_reward(llm, lib[name])
        assert not errs, (name, errs)
        lib.replace(s)
    return lib


def test_full_llm_pipeline_with_oracle_llm_reproduces_oracle_plan():
    """Rulebook -> extract -> prereqs -> reward code -> plan, entirely through the
    LLM stages. With a perfect LLM, the plan must equal the oracle plan."""
    llm = FakeLLM(oracle_responder(broken_first={"collect_wood"}))
    lib = build_library_with(llm)
    assert [repr(s) for s in plan(lib, "diamond").steps] == [repr(s) for s in plan(oracle_library(), "diamond").steps]
    # the broken first answer for collect_wood was fed back with the validator's message
    retry = [m for tag, m in llm.calls if tag.startswith("reward_code:collect_wood#1")]
    assert retry and "Python `if`" in retry[0][-1]["content"]


def test_extract_drops_invalid_skills():
    good = {"skill_name": "collect_wood", "description": "", "gain": {"wood": {"type": "inventory", "expression": "lambda n: n"}}}
    bad = {"skill_name": "build_house", "description": "", "gain": {"house": {"type": "placed", "expression": "lambda n: 1"}}}
    events = []
    llm = FakeLLM(lambda tag, msgs: json.dumps({"skills": [good, bad]}))
    lib = stages.extract_skills(llm, RULEBOOK, max_retries=1, log=events.append)
    assert list(lib.skills) == ["collect_wood"]
    assert events and "house" in " ".join(events[0]["errors"])


def test_prereqs_rejects_invalid_then_accepts():
    lib = oracle_library()
    answers = iter([
        '{"skill_name": "collect_stone", "requirements": {"pickaxe": "lambda n: 1"}, "consumption": {}, "ephemeral": false}',
        '{"skill_name": "collect_stone", "requirements": {"wood_pickaxe": "lambda n: 1"}, "consumption": {}, "ephemeral": false}',
    ])
    llm = FakeLLM(lambda tag, msgs: next(answers))
    s, errs = stages.infer_prereqs(llm, RULEBOOK, lib, "collect_stone")
    assert errs == [] and s.requirements == {"wood_pickaxe": "lambda n: 1"}
    assert "'pickaxe'" in llm.calls[1][1][-1]["content"]


def test_prereqs_allows_key_without_provider():
    """A valid interface name that no skill provides yet is accepted (the planner flags the gap)."""
    lib = oracle_library()
    lib.remove("collect_coal")
    llm = FakeLLM(lambda tag, msgs: json.dumps({
        "skill_name": "make_iron_pickaxe", "requirements": {**lib["make_iron_pickaxe"].requirements},
        "consumption": lib["make_iron_pickaxe"].consumption, "ephemeral": False}))
    s, errs = stages.infer_prereqs(llm, RULEBOOK, lib, "make_iron_pickaxe")
    assert errs == [] and "coal" in s.requirements


def test_analyze_success_revision_keeps_primary_gain():
    lib = oracle_library()
    wrong = lib["make_iron_pickaxe"]
    resp = {"reasoning": "agent used 1 iron", "changed": True,
            "requirements": {**wrong.requirements, "iron": "lambda n: 1"}, "consumption": wrong.consumption,
            "gain": {"iron_pickaxe": {"type": "inventory", "expression": "lambda n: 1"}}}
    llm = FakeLLM(lambda tag, msgs: json.dumps(resp))
    new, errs = stages.analyze_success(llm, wrong, lib, "Execution 1 (success, 10 steps): ...")
    assert errs == [] and new.primary_gain() == "iron_pickaxe"
    assert new.reward_code == wrong.reward_code  # code untouched by a revision
    # dropping the primary gain is rejected
    bad = dict(resp, gain={"iron": {"type": "inventory", "expression": "lambda n: 1"}})
    llm = FakeLLM(lambda tag, msgs: json.dumps(bad))
    new, errs = stages.analyze_success(llm, wrong, lib, "...", max_retries=1)
    assert new is None and any("primary gain" in e for e in errs)


def test_propose_skill_checks_novelty_and_feasibility():
    lib = oracle_library()
    lib.remove("collect_coal")
    answers = iter([
        # infeasible: needs an iron sword nobody can make
        json.dumps({"skill_name": "collect_coal", "description": "", "gain": {"coal": {"type": "inventory", "expression": "lambda n: n"}},
                    "requirements": {"iron_sword": "lambda n: 1"}, "consumption": {}, "ephemeral": False}),
        json.dumps({"skill_name": "collect_coal", "description": "Mine coal.", "gain": {"coal": {"type": "inventory", "expression": "lambda n: n"}},
                    "requirements": {"wood_pickaxe": "lambda n: 1"}, "consumption": {}, "ephemeral": False}),
    ])
    llm = FakeLLM(lambda tag, msgs: next(answers))
    s, errs = stages.propose_skill(llm, RULEBOOK, lib, "coal", "no skill provides 'coal'")
    assert errs == [] and s.name == "collect_coal" and s.origin == "proposal"
    assert "not feasible" in llm.calls[1][1][-1]["content"]


def test_prompts_have_no_unfilled_placeholders():
    s = oracle_library()["collect_wood"]
    lib = oracle_library()
    texts = [
        stages.render("extract", RULEBOOK=RULEBOOK),
        stages.render("prereqs", RULEBOOK=RULEBOOK, SKILLS=stages.gains_listing(lib), SKILL=stages.skill_json(s),
                      SKILL_NAME=s.name, GAIN_KEYS="a"),
        stages.render("reward_design", SKILL=stages.skill_json(s)),
        stages.render("reward_code", SKILL=stages.skill_json(s), DESIGN="{}"),
        stages.render("traj_success", SKILL="x", SKILLS="y", GAIN_KEYS="z", TRAJECTORIES="t"),
        stages.render("traj_failure", SKILL="x", SKILLS="y", GAIN_KEYS="z", TRAJECTORIES="t", RULEBOOK="r",
                      SUCCESS_RATE="1%", FRAMES="10"),
        stages.render("propose_skill", RULEBOOK="r", SKILLS="s", KEY="coal", PROBLEM="p", GAIN_KEYS="g"),
    ]
    for t in texts:
        assert not re.search(r"\{\{[A-Z_]+\}\}", t), re.search(r"\{\{[A-Z_]+\}\}", t).group(0)
    # the true recipes must never appear in prompts built from the rulebook
    assert "2 wood" not in texts[0] and "lambda n: 2" not in texts[0]


def test_llm_benchmark_scores_perfect_llm():
    from scalar.tools.llm_benchmark import benchmark
    llm = FakeLLM(oracle_responder(broken_first={"collect_stone"}))
    res = benchmark(llm, RULEBOOK, log=lambda *a: None)
    assert res["reward_code"]["pass_rate"] == 1.0
    assert res["reward_code"]["first_try_rate"] < 1.0  # collect_stone needed feedback
    assert res["oracle"] == {"path_coverage": 1.0, "requirement_key_f1": 1.0, "quantity_exact": 1.0}
    assert res["plan"]["ok"]
