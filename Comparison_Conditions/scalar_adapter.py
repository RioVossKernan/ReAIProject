"""Run SCALAR's stage and planning logic with a Crafter vocabulary."""
import ast
from contextlib import contextmanager, ExitStack
import itertools
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

from .artifacts import save
from .env import INVENTORY, MATERIALS, PLACED, ROOT, TOOLS

sys.path.insert(0, str(ROOT / "SCALAR"))

from scalar.llm import stages
from scalar.llm.client import LLMClient
from scalar.planner import planner
from scalar.skills import spec
from scalar.skills.library import SkillLibrary

GOALS = ("wood", "table", "wood_pickaxe", "stone")
VITALS = ("health", "food", "drink", "energy")
FIELDS = (*INVENTORY, *("near_" + key for key in PLACED),
          *("distance_" + key for key in MATERIALS))
INTERFACE = (
    f"Inventory keys: {', '.join(INVENTORY)}. Placed keys: {', '.join(PLACED)}. "
    f"Reward functions get prev, curr and start, dictionaries of scalar integers. "
    f"Fields: {', '.join(FIELDS)}. near_* counts adjacent tiles. "
    "distance_* is local Manhattan distance, with 99 for an unseen material."
)

OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.USub, ast.UAdd,
             ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
             ast.Gt, ast.GtE)
ARGUMENTS = ("prev", "curr", "start", "n")
FUNCTIONS = {"abs": abs, "max": max, "min": min}


def compile_reward(source):
    """Accept two scalar expressions over the declared fields."""
    code = source.strip()
    if code.startswith("```"):
        code = "\n".join(code.splitlines()[1:-1])
    if len(code) > 8192:
        raise ValueError("Reward source exceeds the expression size limit")
    tree = ast.parse(code)
    names = {"task_is_done", "task_reward"}
    if len(tree.body) != 2 or {getattr(node, "name", None) for node in tree.body} != names:
        raise ValueError("Define exactly task_is_done and task_reward")
    for node in tree.body:
        expected = ast.parse("def f(prev, curr, start, n): pass").body[0].args
        if (not isinstance(node, ast.FunctionDef) or node.decorator_list or node.returns
                or getattr(node, "type_params", ()) or ast.dump(node.args) != ast.dump(expected)
                or len(node.body) != 1 or not isinstance(node.body[0], ast.Return)
                or node.body[0].value is None):
            raise ValueError("Each function needs the four declared arguments and one return expression")
        subscripts = [part for part in ast.walk(node.body[0].value) if isinstance(part, ast.Subscript)]
        field_nodes = {id(part.slice) for part in subscripts}
        state_nodes = {id(part.value) for part in subscripts}
        for part in ast.walk(node.body[0].value):
            if isinstance(part, ast.Subscript):
                if (not isinstance(part.value, ast.Name) or part.value.id not in ARGUMENTS[:3]
                        or not isinstance(part.slice, ast.Constant) or part.slice.value not in FIELDS):
                    raise ValueError("Index state only with declared field names")
            elif isinstance(part, ast.Call):
                if not isinstance(part.func, ast.Name) or part.func.id not in FUNCTIONS or part.keywords:
                    raise ValueError("Only abs, min and max calls are allowed")
            elif isinstance(part, ast.Name):
                if part.id not in (*FUNCTIONS, "n") and id(part) not in state_nodes:
                    raise ValueError(f"Unknown name {part.id}")
            elif isinstance(part, ast.Constant):
                if id(part) not in field_nodes and (
                    type(part.value) not in (int, float, bool) or abs(part.value) > 1e6
                ):
                    raise ValueError("Unsupported constant")
            elif not isinstance(part, (ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp,
                                       ast.Compare, ast.IfExp, *OPERATORS)):
                raise ValueError(f"Unsupported reward syntax {type(part).__name__}")
    namespace = {"__builtins__": {}, **FUNCTIONS}
    exec(compile(tree, "<crafter reward>", "exec"), namespace)
    return namespace["task_is_done"], namespace["task_reward"]


def validate_reward(skill, n_values=(1, 2)):
    try:
        terminate, reward = compile_reward(skill.reward_code)
        empty = dict.fromkeys(FIELDS, 0)
        for n in n_values:
            if terminate(empty, empty, empty, n) is not False:
                raise ValueError("Completion must be False before progress")
            for value in (0, 1, 9, 99):
                current = dict.fromkeys(FIELDS, value)
                if type(terminate(empty, current, empty, n)) is not bool:
                    raise ValueError("Completion must return a boolean")
                amount = reward(empty, current, empty, n)
                if type(amount) not in (int, float) or not math.isfinite(amount):
                    raise ValueError("Reward must return a finite number")
    except (ValueError, SyntaxError, ArithmeticError, TypeError) as error:
        return None, [str(error)]
    return (terminate, reward), []


def render(name, **values):
    if name == "reward_code":
        return (
            f"Implement this skill and reward design.\n{INTERFACE}\n"
            f"Skill: {values['SKILL']}\nDesign: {values['DESIGN']}\n"
            "Return JSON with key code. Define task_is_done(prev, curr, start, n) "
            "and task_reward(prev, curr, start, n), each with a single return expression. "
            "Use scalar Python arithmetic and comparisons and only abs, min or max calls. "
            "Return a boolean for completion and a finite number for reward."
        )
    template = (stages.PROMPTS / f"{name}.md").read_text()
    template = "\n".join(line for line in template.splitlines() if "{{ACHIEVEMENTS}}" not in line)
    template = (template.replace("inventory|achievement|intrinsic|placed", "inventory|intrinsic|placed")
                .replace(", achievement", "").replace("or unlocked ", "")
                .replace("crafting table", "table")
                .replace("curr.inventory.wood - prev.inventory.wood", "curr['wood'] - prev['wood']"))
    values.update(INTERFACE=INTERFACE, INVENTORY_FIELDS=", ".join(INVENTORY),
                  PLACEABLE=", ".join(PLACED))
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", str(value))
    return template


def check_skill(skill):
    errors = spec.check_skill(skill)
    if skill.origin != "llm" or skill.revision or skill.verified:
        errors.append("Expected a new generated skill")
    if set(skill.consumption) & set(PLACED):
        errors.append("Placed blocks cannot be consumed")
    for n in range(1, planner.MAX_REPEATS + 1):
        try:
            skill.spec_signature((n,))
        except (ValueError, TypeError, ArithmeticError) as error:
            errors.append(str(error))
            break
    return errors


@contextmanager
def crafter_scalar():
    """SCALAR binds environment vocabulary as globals. Scope substitutions to one run stage."""
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(
            spec, INVENTORY_FIELDS=tuple(k for k in INVENTORY if k not in VITALS),
            ACHIEVEMENT_NAMES=(), INTRINSIC_FIELDS=VITALS, PLACEABLE=PLACED,
            TOOL_FIELDS=TOOLS, GAIN_TYPES=("inventory", "intrinsic", "placed"),
        ))
        stack.enter_context(patch.multiple(
            stages, render=render, check_skill=check_skill, validate_skill=validate_reward,
            system=lambda: "Infer Crafter mechanics from supplied evidence. Follow the JSON schema.",
        ))
        yield


class LoggedLLM(LLMClient):
    """Keep raw messages, retries, and usage for cache hits and fresh calls."""
    def chat(self, messages, tag=""):
        response = super().chat(messages, tag)
        index = next(i for i in itertools.count() if not (self.cache_dir / f"call-{i:05d}.json").exists())
        save(self.cache_dir / f"call-{index:05d}.json",
             {"model": self.model, "tag": tag, "messages": messages, "response": response})
        return response


class ClientConfig(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def proposals(rulebook, settings, out):
    llm = LoggedLLM(ClientConfig(**settings["client"]), out / "llm")
    events = []
    try:
        with crafter_scalar():
            lib = stages.extract_skills(llm, rulebook, settings["retries"], log=events.append)
            for name in list(lib.skills):
                skill, errors = stages.infer_prereqs(llm, rulebook, lib, name, settings["retries"])
                if errors:
                    raise ValueError(f"Prerequisites for {name}: {errors}")
                lib.replace(skill)
            plans = {goal: planner.plan(lib, goal) for goal in GOALS}
            trained = dict.fromkeys(step.skill for plan in plans.values() for step in plan.steps)
            for name in trained:
                skill, errors = stages.generate_reward(
                    llm, lib[name], attempts=settings["retries"] + 1,
                    validate_n=sorted({step.n for plan in plans.values()
                                       for step in plan.steps if step.skill == name}),
                )
                if errors:
                    raise ValueError(f"Reward for {name}: {errors}")
                lib.replace(skill)
            return {"library": lib.to_dict(),
                    "plans": {goal: [vars(step) for step in plan.steps] for goal, plan in plans.items()}}
    except (ValueError, RuntimeError, planner.PlanError) as error:
        events.append({"event": "proposal_failure", "error": str(error)})
        raise
    finally:
        save(out / "proposal_diagnostics.json", {"events": events, "invocation_usage": llm.usage})
