"""Safe evaluation of quantity expressions like "lambda n: 2*n + 1".

LLM output is untrusted, so we never eval() it. We parse it with `ast` and
interpret a small whitelist: integer/float literals, the variable n, + - * / //
%, unary minus, and the calls max/min/ceil/floor/abs.
"""
from __future__ import annotations

import ast
import math
import operator
from functools import lru_cache


class ExprError(ValueError):
    pass


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_FUNCS = {"max": max, "min": min, "ceil": math.ceil, "floor": math.floor, "abs": abs}


@lru_cache(maxsize=4096)
def _parse(src: str) -> tuple[str, ast.AST]:
    src = src.strip()
    if not src:
        raise ExprError("empty expression")
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError as e:
        raise ExprError(f"cannot parse {src!r}: {e.msg}") from None
    if isinstance(tree, ast.Lambda):
        args = tree.args
        if len(args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
            raise ExprError(f"{src!r}: lambda must take exactly one argument")
        return args.args[0].arg, tree.body
    return "n", tree  # bare expression / constant


def _eval(node: ast.AST, var: str, n: int):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == var:
            return n
        raise ExprError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left, var, n), _eval(node.right, var, n))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, var, n)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a, var, n) for a in node.args])
    raise ExprError(f"unsupported syntax: {ast.dump(node)[:80]}")


def evaluate(src: str | int | float, n: int) -> int:
    """Evaluate a quantity expression at n. Result is rounded up to an int >= 0."""
    if isinstance(src, (int, float)):
        val = src
    else:
        var, body = _parse(str(src))
        try:
            val = _eval(body, var, n)
        except ZeroDivisionError:
            raise ExprError(f"{src!r}: division by zero") from None
    if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
        raise ExprError(f"{src!r} did not evaluate to a finite number")
    return max(0, int(math.ceil(val - 1e-9)))
