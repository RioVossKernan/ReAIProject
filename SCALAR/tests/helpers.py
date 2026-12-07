"""Shared test helpers."""
import json

from scalar.skills.library import SkillLibrary
from scalar.skills.oracle import oracle_library


def _skill_name_from_tag(tag: str) -> str:
    return tag.split(":", 1)[1].split("#", 1)[0]


def oracle_responder(lib: SkillLibrary = None, broken_first: set = frozenset()):
    """Answers every SCALAR prompt from the oracle library (the 'perfect LLM')."""
    lib = lib or oracle_library()
    seen = set()

    def respond(tag, msgs):
        kind = tag.split(":", 1)[0].split("#", 1)[0]
        if kind == "extract":
            return json.dumps({"skills": [
                {"skill_name": s.name, "description": s.description,
                 "gain": {k: {"type": g.type, "expression": g.expression} for k, g in s.gain.items()}}
                for s in lib]})
        if kind == "propose":
            key = _skill_name_from_tag(tag)
            s = next(x for x in lib if x.primary_gain() == key)
            return json.dumps({"skill_name": s.name, "description": s.description,
                               "gain": {k: {"type": g.type, "expression": g.expression} for k, g in s.gain.items()},
                               "requirements": s.requirements, "consumption": s.consumption, "ephemeral": s.ephemeral})
        name = _skill_name_from_tag(tag)
        s = lib[name]
        if kind == "prereqs":
            return json.dumps({"skill_name": name, "reasoning": "oracle", "requirements": s.requirements,
                               "consumption": s.consumption, "ephemeral": s.ephemeral})
        if kind == "reward_design":
            return '{"sparse_reward_only_function": "return 0", "dense_reward_function": "return 0"}'
        if kind == "reward_code":
            if name in broken_first and name not in seen:
                seen.add(name)
                return json.dumps({"code": "def task_is_done(prev, curr, start, n):\n    if curr.inventory.wood > 0:\n        return True\n"
                                           "def task_reward(prev, curr, start, n):\n    return 0.0\n"})
            return "```json\n" + json.dumps({"code": s.reward_code}) + "\n```"
        if kind in ("traj_success", "traj_failure"):
            return json.dumps({"reasoning": "matches", "changed": False, "requirements": s.requirements,
                               "consumption": s.consumption,
                               "gain": {k: {"type": g.type, "expression": g.expression} for k, g in s.gain.items()}})
        raise AssertionError(f"unexpected tag {tag}")

    return respond


