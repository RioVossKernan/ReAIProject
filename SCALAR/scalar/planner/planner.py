"""Count-aware backward-chaining planner over skill specs (SCALAR §4.2, App. D.2).

Given a library and a goal gain key (e.g. "diamond"), produce an ordered list of
(skill, n) steps that, according to the specs, gets from an empty inventory to
the goal. A simulated inventory tracks resources:
  - consumables are topped up just before the skill that needs them,
  - durable keys (tools, placed blocks, achievements) are acquired once and kept,
  - intrinsic requirements (health/food/...) are not planned for.
This is not a general STRIPS solver, and it doesn't need to be: the specs form a
dependency DAG and resources only flow forward.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scalar.skills.library import SkillLibrary
from scalar.skills.spec import Skill, is_durable, key_type

INVENTORY_CAP = 9  # from the interface spec: inventory counts are 0..9
MAX_REPEATS = 20
MAX_DEPTH = 32


class PlanError(Exception):
    def __init__(self, msg: str, missing_key: str | None = None, skill: str | None = None):
        super().__init__(msg)
        self.missing_key = missing_key
        self.skill = skill


@dataclass
class PlanStep:
    skill: str
    n: int

    def __repr__(self):
        return f"{self.skill}({self.n})"


@dataclass
class Plan:
    steps: list[PlanStep]
    goal_key: str
    final_inventory: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def skills(self) -> list[str]:
        return [s.skill for s in self.steps]

    def unique_skills(self) -> list[str]:
        out = []
        for s in self.steps:
            if s.skill not in out:
                out.append(s.skill)
        return out

    def prefix_until(self, skill: str) -> "Plan":
        """Steps up to and including the first occurrence of `skill` (used for curriculum)."""
        idx = next(i for i, s in enumerate(self.steps) if s.skill == skill)
        return Plan(self.steps[: idx + 1], goal_key=self.goal_key, warnings=self.warnings)

    def __str__(self):
        return " -> ".join(map(repr, self.steps))


class _Planner:
    def __init__(self, lib: SkillLibrary, exclude: set[str] = frozenset()):
        self.lib = lib
        self.exclude = set(exclude)
        self.inv: dict[str, int] = {}
        self.steps: list[PlanStep] = []
        self.warnings: list[str] = []

    def provider(self, key: str, stack: list[str]) -> Skill:
        cands = [s for s in self.lib.providers(key) if s.name not in stack and s.name not in self.exclude]
        if not cands:
            if any(s.name in stack for s in self.lib.providers(key)):
                raise PlanError(f"circular dependency while acquiring {key!r}: {' -> '.join(stack)}", missing_key=key, skill=stack[-1] if stack else None)
            raise PlanError(f"no skill provides {key!r}" + (f" (needed by {stack[-1]})" if stack else ""), missing_key=key, skill=stack[-1] if stack else None)
        return cands[0]

    def ensure(self, key: str, amount: int, stack: list[str]) -> None:
        if key_type(key) == "intrinsic":
            self.warnings.append(f"intrinsic requirement {key}>={amount} not planned for")
            return
        if key_type(key) == "inventory" and amount > INVENTORY_CAP:
            raise PlanError(f"{stack[-1] if stack else 'goal'} requires {amount} {key}, but the inventory holds at most {INVENTORY_CAP}",
                            missing_key=key, skill=stack[-1] if stack else None)
        have = self.inv.get(key, 0)
        if have >= amount:
            return
        p = self.provider(key, stack)
        deficit = amount - have
        k = None
        for cand in range(1, MAX_REPEATS + 1):
            if p.gained(cand).get(key, 0) >= deficit:
                k = cand
                break
            if cand > 1 and p.gained(cand).get(key, 0) == p.gained(1).get(key, 0):
                break  # gain doesn't grow with n (e.g. tools)
        if k is None:
            got = p.gained(1).get(key, 0)
            if got <= 0:
                raise PlanError(f"{p.name} declares gain {key!r} but its amount is 0", missing_key=key, skill=p.name)
            # constant gain: repeat the skill as separate steps
            reps = -(-deficit // got)
            for _ in range(reps):
                self.execute(p, 1, stack + [p.name])
            return
        self.execute(p, k, stack + [p.name])

    def prepare(self, key: str, stack: list[str]) -> None:
        if key_type(key) != "inventory":
            return
        try:
            p = self.provider(key, stack)
        except PlanError:
            return  # reported properly by ensure()
        for k, v in p.required(1).items():
            if is_durable(k):
                self.ensure(k, v, stack + [p.name])

    def execute(self, skill: Skill, n: int, stack: list[str]) -> None:
        if len(stack) > MAX_DEPTH:
            raise PlanError(f"plan too deep: {' -> '.join(stack)}", skill=skill.name)
        req = skill.required(n)
        durable = [k for k in req if is_durable(k)]
        consumable = [k for k in req if not is_durable(k)]
        # acquire durable requirements first, then the durable prerequisites of the
        # consumables' providers (e.g. the stone pickaxe needed to mine iron), so
        # that topping up consumables afterwards doesn't spend them on tools.
        for key in durable:
            self.ensure(key, req[key], stack)
        for key in consumable:
            self.prepare(key, stack)
        for _ in range(6):
            for key in durable + consumable:
                self.ensure(key, req[key], stack)
            if all(self.inv.get(k, 0) >= v for k, v in req.items() if key_type(k) != "intrinsic"):
                break
        else:
            raise PlanError(f"could not satisfy requirements of {skill.name}: {req} (have {self.inv})", skill=skill.name)
        self._append(skill, n)
        for k, v in skill.consumed(n).items():
            self.inv[k] = self.inv.get(k, 0) - v
        for k, v in skill.gained(n).items():
            if is_durable(k) or key_type(k) == "inventory":
                cap = INVENTORY_CAP if key_type(k) == "inventory" else 1
                self.inv[k] = min(cap, self.inv.get(k, 0) + v)

    def _append(self, skill: Skill, n: int) -> None:
        if self.steps and self.steps[-1].skill == skill.name and _is_additive(skill, self.steps[-1].n, n):
            self.steps[-1].n += n
        else:
            self.steps.append(PlanStep(skill.name, n))


def _is_additive(skill: Skill, a: int, b: int) -> bool:
    try:
        for f in (skill.gained, skill.consumed, skill.required):
            fa, fb, fab = f(a), f(b), f(a + b)
            if any(fa.get(k, 0) + fb.get(k, 0) != fab.get(k, 0) for k in fab):
                return False
        return True
    except Exception:
        return False


def plan(lib: SkillLibrary, goal_key: str, amount: int = 1) -> Plan:
    pl = _Planner(lib)
    pl.ensure(goal_key, amount, [])
    if not pl.steps:
        raise PlanError(f"goal {goal_key!r} produced an empty plan", missing_key=goal_key)
    return Plan(pl.steps, goal_key=goal_key, final_inventory=dict(pl.inv), warnings=pl.warnings)


def is_feasible(lib: SkillLibrary, skill: Skill) -> tuple[bool, str]:
    """Can the skill's requirements be produced by *other* skills, from scratch?"""
    pl = _Planner(lib, exclude={skill.name})
    try:
        pl.execute(skill, 1, [skill.name])
    except PlanError as e:
        return False, str(e)
    return True, ""


def is_novel(lib: SkillLibrary, skill: Skill) -> bool:
    """Does the skill provide at least one gain key no other skill provides?"""
    others = {k for s in lib if s.name != skill.name for k in s.gain}
    return any(k not in others for k in skill.gain)
