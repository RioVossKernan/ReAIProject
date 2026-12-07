"""The LLM stages of SCALAR, each wrapped with validation and retry-with-feedback.

    extract_skills      rulebook -> skills with gains            (App. E.1)
    infer_prereqs       one skill -> requirements/consumption    (App. E.2)
    generate_reward     one skill -> design -> JAX code           (App. E.3a/b)
    analyze_success     successful trajectories -> revised spec   (App. E.5, §4.4)
    analyze_failure     failed trajectories -> revised spec       (App. E.5)
    propose_skill       planning gap -> new skill                 (§4.1 proposals)
"""
from __future__ import annotations

import copy
import json
import pathlib

from scalar.env.abstract_state import ACHIEVEMENT_NAMES, INVENTORY_FIELDS
from scalar.llm.client import ask_json
from scalar.planner.planner import is_feasible, is_novel
from scalar.skills.library import SkillLibrary
from scalar.skills.spec import PLACEABLE, Gain, Skill, _normalize_dict, check_skill
from scalar.skills.validate import validate_skill

PROMPTS = pathlib.Path(__file__).parent / "prompts"
INTERFACE = (pathlib.Path(__file__).parent.parent / "env" / "interface_spec.md").read_text()


def render(name: str, **kw) -> str:
    text = (PROMPTS / f"{name}.md").read_text()
    defaults = {
        "INTERFACE": INTERFACE,
        "INVENTORY_FIELDS": ", ".join(INVENTORY_FIELDS),
        "ACHIEVEMENTS": ", ".join(ACHIEVEMENT_NAMES),
        "PLACEABLE": ", ".join(PLACEABLE),
    }
    for k, v in {**defaults, **kw}.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def system() -> str:
    return (PROMPTS / "system.md").read_text().strip()


def skill_json(s: Skill, with_reqs: bool = True) -> str:
    d = {"skill_name": s.name, "description": s.description,
         "gain": {k: {"type": g.type, "expression": g.expression} for k, g in s.gain.items()}}
    if with_reqs:
        d.update(requirements=s.requirements, consumption=s.consumption, ephemeral=s.ephemeral)
    return json.dumps(d, indent=1)


def gains_listing(lib: SkillLibrary, exclude: str | None = None) -> str:
    return "\n".join(f"- {s.name}: gain " + ", ".join(f"{k} [{g.type}] {g.expression}" for k, g in s.gain.items())
                     for s in lib if s.name != exclude)


def gain_keys(lib: SkillLibrary) -> list[str]:
    return sorted(lib.all_gain_keys())


# ------------------------------------------------------------------ E.1
def extract_skills(llm, rulebook: str, max_retries: int = 3, log=None) -> SkillLibrary:
    def parse(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("skills"), list):
            raise ValueError('expected {"skills": [...]}')
        out, errs, seen = [], [], set()
        for raw in obj["skills"]:
            try:
                d = dict(raw)
                d.pop("requirements", None)
                d.pop("consumption", None)
                d.pop("prerequisites", None)
                s = Skill.from_dict(d)
            except Exception as e:
                errs.append(f"could not read skill {raw!r:.80}: {e}")
                continue
            if s.name in seen:
                errs.append(f"duplicate skill name {s.name!r}")
                continue
            seen.add(s.name)
            e = check_skill(s)
            if e:
                errs.extend(e)
            else:
                out.append(s)
        return out, errs

    def validate(obj):
        _, errs = parse(obj)
        return errs

    obj, errs = ask_json(llm, system(), render("extract", RULEBOOK=rulebook), tag="extract",
                         validate=validate, max_retries=max_retries)
    if obj is None:
        raise RuntimeError(f"skill extraction failed: {errs}")
    skills, errs = parse(obj)
    if log and errs:
        log({"event": "extract_dropped", "errors": errs})
    if not skills:
        raise RuntimeError(f"skill extraction produced no valid skills: {errs}")
    return SkillLibrary(skills)


# ------------------------------------------------------------------ E.2
def _apply_spec(base: Skill, obj: dict, keep_gain: bool = True) -> Skill:
    s = copy.deepcopy(base)
    s.requirements = _normalize_dict(obj.get("requirements") or {}, requirement=True)
    s.consumption = _normalize_dict(obj.get("consumption") or {}, requirement=False)
    if "ephemeral" in obj:
        s.ephemeral = bool(obj["ephemeral"])
    if not keep_gain and obj.get("gain"):
        s.gain = Skill.from_dict({"name": s.name, "gain": obj["gain"]}).gain
    return s


def _spec_errors(s: Skill, keys: set[str]) -> list[str]:
    """Structural errors only. A requirement key that no skill provides yet is
    allowed (if it's valid interface vocabulary): the planner reports it as a gap
    and propose_skill fills it."""
    return check_skill(s)


def infer_prereqs(llm, rulebook: str, lib: SkillLibrary, name: str, max_retries: int = 3) -> tuple[Skill, list[str]]:
    base = lib[name]
    keys = set(gain_keys(lib))
    prompt = render("prereqs", RULEBOOK=rulebook, SKILLS=gains_listing(lib), SKILL=skill_json(base, with_reqs=False),
                    SKILL_NAME=name, GAIN_KEYS=", ".join(sorted(keys)))

    def validate(obj):
        if not isinstance(obj, dict):
            return ["expected a JSON object"]
        try:
            return _spec_errors(_apply_spec(base, obj), keys)
        except Exception as e:
            return [str(e)]

    obj, errs = ask_json(llm, system(), prompt, tag=f"prereqs:{name}", validate=validate, max_retries=max_retries)
    if errs:
        return base, errs
    return _apply_spec(base, obj), []


# ------------------------------------------------------------------ E.3
def reward_targets(skill: Skill) -> str:
    """What task_is_done must check, per gain, with the amounts spelled out.

    OSCAR run 3: a proposed tool skill had the gain `lambda n: 1`; following the
    prompt's `>= n` example, the model wrote code that needs 2 pickaxes at n=2,
    failed validation 4 times, and the planner got stuck."""
    lines = []
    repeatable = any(g.type != "achievement" for g in skill.gain.values())
    for key, g in skill.gain.items():
        amts = [max(1, g.amount(n)) for n in (1, 2, 3)]
        if g.type == "achievement":
            if repeatable:
                # OSCAR run 4: `wood_ok & achievement-newly-unlocked` made the second
                # collect_wood in a plan impossible (achievements unlock once per episode).
                lines.append(f"- {key} [achievement]: do NOT use it in task_is_done. An achievement unlocks only "
                             f"once per episode, but this skill can run several times in one episode (the plan may "
                             f"need it again later), so the check must rely on the other gains listed here.")
            else:
                lines.append(f"- {key} [achievement]: done when `curr.achievements[A.{key.upper()}]` is True "
                             f"and `start.achievements[A.{key.upper()}]` was False. Ignore n.")
            continue
        field = f"inventory.{key}" if g.type == "inventory" else key
        if len(set(amts)) == 1:
            amt, how = str(amts[0]), f"always {amts[0]}, whatever n is: do NOT compare against n"
        elif amts == [1, 2, 3]:
            amt, how = "n", "equal to n"
        else:
            amt, how = "<amount>", f"compute it from n with jnp operations (n=1 -> {amts[0]}, n=2 -> {amts[1]}, n=3 -> {amts[2]})"
        lines.append(f"- {key} [{g.type}]: gain expression `{g.expression}`, so the amount is {how}. "
                     f"Example: `(curr.{field} - start.{field}) >= {amt}`")
    return "\n".join(lines)


def generate_reward(llm, skill: Skill, attempts: int = 4, validate_n=(1, 2)) -> tuple[Skill, list[str]]:
    sj = skill_json(skill)
    design, errs = ask_json(
        llm, system(), render("reward_design", SKILL=sj), tag=f"reward_design:{skill.name}",
        validate=lambda o: [] if isinstance(o, dict) and "sparse_reward_only_function" in o else
        ["expected keys sparse_reward_only_function and dense_reward_function"],
        max_retries=2)
    design_txt = json.dumps(design, indent=1) if design else "(no design: use a sparse reward on the primary gain)"

    def validate(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("code"), str):
            return ['expected {"code": "<python source>"}']
        cand = copy.deepcopy(skill)
        cand.reward_code = obj["code"]
        _, e = validate_skill(cand, n_values=tuple(validate_n))
        return e

    obj, errs = ask_json(llm, system(), render("reward_code", SKILL=sj, DESIGN=design_txt, TARGETS=reward_targets(skill)),
                         tag=f"reward_code:{skill.name}", validate=validate, max_retries=attempts - 1)
    if errs:
        return skill, errs
    out = copy.deepcopy(skill)
    from scalar.skills.codegen import strip_fences
    out.reward_code = strip_fences(obj["code"])
    return out, []


# ------------------------------------------------------------------ E.5
def _revision(llm, template: str, skill: Skill, lib: SkillLibrary, tag: str, max_retries: int, **kw):
    keys = set(gain_keys(lib))
    prompt = render(template, SKILL=skill_json(skill), SKILLS=gains_listing(lib, exclude=skill.name),
                    GAIN_KEYS=", ".join(sorted(keys)), **kw)

    def build(obj):
        cand = _apply_spec(skill, obj, keep_gain=False)
        if cand.primary_gain() != skill.primary_gain() and skill.primary_gain() in cand.gain:
            # keep the original primary gain first
            cand.gain = {skill.primary_gain(): cand.gain[skill.primary_gain()],
                         **{k: v for k, v in cand.gain.items() if k != skill.primary_gain()}}
        return cand

    def validate(obj):
        if not isinstance(obj, dict):
            return ["expected a JSON object"]
        try:
            cand = build(obj)
        except Exception as e:
            return [str(e)]
        errs = _spec_errors(cand, keys)
        if skill.primary_gain() not in cand.gain:
            errs.append(f"the primary gain {skill.primary_gain()!r} must be kept")
        return errs

    obj, errs = ask_json(llm, system(), prompt, tag=tag, validate=validate, max_retries=max_retries)
    if errs or obj is None:
        return None, errs
    cand = build(obj)
    return cand, []


def analyze_success(llm, skill: Skill, lib: SkillLibrary, trajectories: str, max_retries: int = 3):
    return _revision(llm, "traj_success", skill, lib, f"traj_success:{skill.name}", max_retries,
                     TRAJECTORIES=trajectories)


def analyze_failure(llm, rulebook: str, skill: Skill, lib: SkillLibrary, trajectories: str,
                    success_rate: float, frames: int, max_retries: int = 3):
    return _revision(llm, "traj_failure", skill, lib, f"traj_failure:{skill.name}", max_retries,
                     TRAJECTORIES=trajectories, RULEBOOK=rulebook, SUCCESS_RATE=f"{success_rate:.1%}",
                     FRAMES=f"{frames:,}")


# ------------------------------------------------------------------ proposals
def propose_skill(llm, rulebook: str, lib: SkillLibrary, key: str, problem: str, max_retries: int = 3):
    keys = set(gain_keys(lib))

    def build(obj):
        s = Skill.from_dict(obj)
        s.origin = "proposal"
        return s

    def validate(obj):
        try:
            s = build(obj)
        except Exception as e:
            return [f"could not read skill: {e}"]
        errs = _spec_errors(s, keys)
        if key not in s.gain:
            errs.append(f"the skill must provide {key!r}")
        if s.name in lib:
            errs.append(f"a skill named {s.name!r} already exists")
        if not errs:
            trial = SkillLibrary(list(copy.deepcopy(list(lib))), ids=dict(lib.ids))
            trial.add(s)
            if not is_novel(trial, s):
                errs.append("the skill is not novel: other skills already provide all its gains")
            ok, why = is_feasible(trial, s)
            if not ok:
                errs.append(f"the skill is not feasible with existing skills: {why}")
        return errs

    prompt = render("propose_skill", RULEBOOK=rulebook, SKILLS=lib.summary(), KEY=key, PROBLEM=problem,
                    GAIN_KEYS=", ".join(sorted(keys)))
    obj, errs = ask_json(llm, system(), prompt, tag=f"propose:{key}", validate=validate, max_retries=max_retries)
    if errs or obj is None:
        return None, errs
    return build(obj), []
