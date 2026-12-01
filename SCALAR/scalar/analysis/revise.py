"""Apply an LLM-revised skill spec to the library (SCALAR Alg. 2).

If the quantitative spec changed: bump the skill's revision, keep its reward
code unless the *gain* changed (requirements/consumption only affect planning),
and report a readable diff. The caller resets the skill's policy head and
re-plans.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from scalar.skills.library import SkillLibrary
from scalar.skills.spec import Skill


@dataclass
class RevisionResult:
    changed: bool
    gain_changed: bool
    skill: Skill
    diff: list[str] = field(default_factory=list)


def spec_diff(old: Skill, new: Skill) -> list[str]:
    out = []
    for label in ("requirements", "consumption"):
        a, b = getattr(old, label), getattr(new, label)
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append(f"{label}.{k}: {a.get(k, '-')} -> {b.get(k, '-')}")
    ga = {k: (g.type, g.expression) for k, g in old.gain.items()}
    gb = {k: (g.type, g.expression) for k, g in new.gain.items()}
    for k in sorted(set(ga) | set(gb)):
        if ga.get(k) != gb.get(k):
            out.append(f"gain.{k}: {ga.get(k, '-')} -> {gb.get(k, '-')}")
    if old.ephemeral != new.ephemeral:
        out.append(f"ephemeral: {old.ephemeral} -> {new.ephemeral}")
    return out


def apply_revision(lib: SkillLibrary, old: Skill, new: Skill | None) -> RevisionResult:
    if new is None or new.spec_signature() == old.spec_signature():
        kept = copy.deepcopy(old)
        kept.verified = True
        lib.replace(kept)
        return RevisionResult(changed=False, gain_changed=False, skill=kept)
    new = copy.deepcopy(new)
    gain_changed = new.spec_signature()[0] != old.spec_signature()[0]
    new.name = old.name
    new.description = new.description or old.description
    new.revision = old.revision + 1
    new.verified = True
    new.origin = old.origin
    new.reward_code = None if gain_changed else old.reward_code
    lib.replace(new)
    return RevisionResult(changed=True, gain_changed=gain_changed, skill=new, diff=spec_diff(old, new))
