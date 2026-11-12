"""Compile LLM-written reward / termination code into JAX functions.

The code is untrusted. Two layers of protection:
  1. static AST checks (whitelist of node types, no imports, no dunder access,
     no Python control flow on traced values), which also catch the most common
     JAX tracing mistakes with a clear error message for the LLM;
  2. exec with empty __builtins__ and a namespace that holds only jnp and the
     interface constants.
This is a guard against mistakes, not a security sandbox. The model is ours and
runs on our machines.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp

from scalar.env.abstract_state import A, B, BIG, M

REQUIRED_FUNCS = ("task_is_done", "task_reward")
SIGNATURE = ("prev", "curr", "start", "n")


class CodegenError(ValueError):
    pass


_FORBIDDEN = {
    ast.Import: "imports are not allowed",
    ast.ImportFrom: "imports are not allowed",
    ast.If: "Python `if` is not allowed; use jnp.where",
    ast.IfExp: "`x if c else y` is not allowed; use jnp.where(c, x, y)",
    ast.For: "loops are not allowed",
    ast.While: "loops are not allowed",
    ast.AsyncFor: "loops are not allowed",
    ast.Try: "try/except is not allowed",
    ast.With: "with is not allowed",
    ast.BoolOp: "`and`/`or` are not allowed on JAX values; use & | or jnp.logical_and/or",
    ast.Global: "global is not allowed",
    ast.Nonlocal: "nonlocal is not allowed",
    ast.ClassDef: "classes are not allowed",
    ast.Lambda: "lambdas are not allowed",
    ast.Delete: "del is not allowed",
    ast.Assert: "assert is not allowed",
    ast.Raise: "raise is not allowed",
    ast.Yield: "yield is not allowed",
    ast.Await: "await is not allowed",
    ast.ListComp: "comprehensions are not allowed",
    ast.SetComp: "comprehensions are not allowed",
    ast.DictComp: "comprehensions are not allowed",
    ast.GeneratorExp: "comprehensions are not allowed",
}
_ALLOWED_NAMES = {"jnp", "A", "B", "M", "BIG", "True", "False", "None"}


@dataclass
class CompiledSkillFns:
    is_done: Callable
    reward: Callable
    source: str


def strip_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        lines = code.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        code = "\n".join(lines)
    return code.strip() + "\n"


def static_check(code: str) -> ast.Module:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise CodegenError(f"syntax error at line {e.lineno}: {e.msg}") from None

    for node in ast.walk(tree):
        for bad, msg in _FORBIDDEN.items():
            if isinstance(node, bad):
                raise CodegenError(f"line {getattr(node, 'lineno', '?')}: {msg}")

    defined = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # docstring
        else:
            raise CodegenError(f"only function definitions are allowed at top level (found {type(node).__name__})")
    for f in REQUIRED_FUNCS:
        if f not in defined:
            raise CodegenError(f"missing function `{f}`")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in REQUIRED_FUNCS:
            args = [a.arg for a in node.args.args]
            if tuple(args) != SIGNATURE:
                raise CodegenError(f"`{node.name}` must have signature ({', '.join(SIGNATURE)}), got ({', '.join(args)})")

    local_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            local_names.update(a.arg for a in node.args.args)
            if node.decorator_list:
                raise CodegenError("decorators are not allowed")
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        local_names.add(n.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise CodegenError(f"line {node.lineno}: access to private attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise CodegenError(f"line {node.lineno}: name {node.id!r} is not allowed")
            if isinstance(node.ctx, ast.Load) and node.id not in _ALLOWED_NAMES | local_names | defined:
                raise CodegenError(f"line {node.lineno}: unknown name {node.id!r} (only jnp, A, B, M, BIG and your own variables are available)")
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            raise CodegenError(f"line {node.lineno}: chained comparisons (a < b < c) are not allowed on JAX values")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in defined:
            raise CodegenError(f"line {node.lineno}: call to {node.func.id!r} is not allowed (use jnp.* functions)")
    return tree


def compile_skill_code(code: str) -> CompiledSkillFns:
    code = strip_fences(code)
    static_check(code)
    ns = {"__builtins__": {}, "jnp": jnp, "A": A, "B": B, "M": M, "BIG": BIG}
    try:
        exec(compile(code, "<skill_code>", "exec"), ns)  # noqa: S102 - see module docstring
    except Exception as e:  # pragma: no cover - static check catches most
        raise CodegenError(f"error while defining functions: {type(e).__name__}: {e}") from None
    return CompiledSkillFns(is_done=ns["task_is_done"], reward=ns["task_reward"], source=code)
