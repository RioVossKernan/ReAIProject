"""Skill specification (SCALAR Appendix E.2 format, slightly extended).

A skill is a hypothesis proposed by the LLM:
  - gain:          what executing it n times produces
  - requirements:  what must hold before executing it n times (superset of consumption)
  - consumption:   what executing it n times uses up
  - ephemeral:     its effect is spatial (e.g. a placed table) rather than an inventory item
  - reward_code:   JAX source defining task_is_done / task_reward (interface_spec.md)

Quantities are strings "lambda n: <expr>" (see exprs.py).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from scalar.env.abstract_state import (
    ACHIEVEMENT_NAMES,
    BLOCK_NAMES,
    INTRINSIC_FIELDS,
    INVENTORY_FIELDS,
    TOOL_FIELDS,
)
from scalar.skills import exprs

GAIN_TYPES = ("inventory", "achievement", "intrinsic", "placed")
PLACEABLE = ("crafting_table", "furnace", "plant", "stone")


class SpecError(ValueError):
    pass


@dataclass
class Gain:
    type: str
    expression: str = "lambda n: n"
    description: str = ""

    def amount(self, n: int) -> int:
        return exprs.evaluate(self.expression, n)


@dataclass
class Skill:
    name: str
    description: str
    gain: dict[str, Gain]
    requirements: dict[str, str] = field(default_factory=dict)
    consumption: dict[str, str] = field(default_factory=dict)
    ephemeral: bool = False
    reward_code: str | None = None
    # bookkeeping
    verified: bool = False  # trajectory analysis has run on it
    revision: int = 0
    origin: str = "llm"  # llm | oracle | proposal

    # ---- quantities -------------------------------------------------------
    def required(self, n: int) -> dict[str, int]:
        return {k: exprs.evaluate(v, n) for k, v in self.requirements.items()}

    def consumed(self, n: int) -> dict[str, int]:
        return {k: exprs.evaluate(v, n) for k, v in self.consumption.items()}

    def gained(self, n: int) -> dict[str, int]:
        return {k: g.amount(n) for k, g in self.gain.items()}

    def primary_gain(self) -> str:
        return next(iter(self.gain))

    # ---- (de)serialization ------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Skill":
        d = dict(d)
        gain = {}
        for k, g in (d.pop("gain", None) or {}).items():
            if isinstance(g, dict):
                gain[k] = Gain(
                    type=g.get("type", "inventory"),
                    expression=str(g.get("expression", "lambda n: n")),
                    description=g.get("description", "") or "",
                )
            else:  # bare expression -> inventory gain
                gain[k] = Gain(type="inventory", expression=str(g))
        name = d.pop("skill_name", None) or d.pop("name")
        allowed = {f.name for f in dataclasses.fields(Skill)}
        extra = {k: v for k, v in d.items() if k in allowed}
        sk = Skill(name=name, description=extra.pop("description", ""), gain=gain, **extra)
        sk.requirements = {k: str(v) for k, v in (sk.requirements or {}).items()}
        sk.consumption = {k: str(v) for k, v in (sk.consumption or {}).items()}
        return sk

    def spec_signature(self, ns=(1, 2, 3)) -> tuple:
        """Comparable summary of the quantitative spec (used to detect revisions)."""
        def q(dct):
            return tuple(sorted((k, tuple(exprs.evaluate(v, n) for n in ns)) for k, v in dct.items()))
        gains = tuple(sorted((k, g.type, tuple(g.amount(n) for n in ns)) for k, g in self.gain.items()))
        return (gains, q(self.requirements), q(self.consumption), bool(self.ephemeral))


def key_type(key: str) -> str | None:
    """Infer which vocabulary a requirement/gain key belongs to."""
    if key in INVENTORY_FIELDS:
        return "inventory"
    if key in PLACEABLE:
        return "placed"
    if key in ACHIEVEMENT_NAMES:
        return "achievement"
    if key in INTRINSIC_FIELDS:
        return "intrinsic"
    return None


def is_durable(key: str) -> bool:
    """Tools, placed blocks and achievements are not used up by holding them."""
    return key in TOOL_FIELDS or key_type(key) in ("placed", "achievement")


def check_skill(sk: Skill) -> list[str]:
    """Structural validation against the interface vocabulary. Returns error strings."""
    errs = []
    if not sk.name or not sk.name.replace("_", "").isalnum():
        errs.append(f"invalid skill name {sk.name!r}")
    if not sk.gain:
        errs.append(f"{sk.name}: gain is empty")
    for k, g in sk.gain.items():
        if g.type not in GAIN_TYPES:
            errs.append(f"{sk.name}: gain {k!r} has unknown type {g.type!r}")
            continue
        vocab = {
            "inventory": INVENTORY_FIELDS,
            "achievement": ACHIEVEMENT_NAMES,
            "intrinsic": INTRINSIC_FIELDS,
            "placed": PLACEABLE,
        }[g.type]
        if k not in vocab:
            errs.append(f"{sk.name}: gain key {k!r} is not a valid {g.type} name (valid: {', '.join(vocab)})")
        try:
            g.amount(1)
        except exprs.ExprError as e:
            errs.append(f"{sk.name}: gain {k!r}: {e}")
    for label, dct in (("requirements", sk.requirements), ("consumption", sk.consumption)):
        for k, v in dct.items():
            if key_type(k) is None:
                errs.append(f"{sk.name}: {label} key {k!r} is not a known inventory/placed/achievement/intrinsic name")
            try:
                exprs.evaluate(v, 1)
            except exprs.ExprError as e:
                errs.append(f"{sk.name}: {label} {k!r}: {e}")
    # requirements must be a superset of consumption (SCALAR E.2)
    for k, v in sk.consumption.items():
        if k not in sk.requirements:
            errs.append(f"{sk.name}: consumes {k!r} but does not require it")
        else:
            try:
                for n in (1, 2, 3):
                    if exprs.evaluate(sk.requirements[k], n) < exprs.evaluate(v, n):
                        errs.append(f"{sk.name}: requires less {k!r} than it consumes (n={n})")
                        break
            except exprs.ExprError:
                pass
    for k in sk.consumption:
        if k in TOOL_FIELDS:
            errs.append(f"{sk.name}: tools are durable; {k!r} must not be in consumption")
    return errs
