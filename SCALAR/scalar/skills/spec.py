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
import difflib
import re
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


# Common ways an LLM writes a key instead of the plain lowercase name.
_KEY_ALIASES = {
    "table": "crafting_table", "workbench": "crafting_table", "crafting_bench": "crafting_table",
    "near_table": "crafting_table", "nearby_table": "crafting_table", "near_crafting_table": "crafting_table",
    "near_furnace": "furnace", "nearby_furnace": "furnace",
    "water": "drink", "rest": "energy", "hunger": "food", "thirst": "drink",
}
# Requirement keys only: "the table was placed" (achievement) means "a table is nearby" (placed).
_REQUIREMENT_ALIASES = {"place_table": "crafting_table", "place_furnace": "furnace"}


def normalize_key(key: str, requirement: bool = False) -> str:
    """Map LLM spellings onto interface names: 'A.PLACE_TABLE' -> 'place_table',
    'z.inventory.wood' / 'inventory:wood' -> 'wood', 'B.CRAFTING_TABLE' -> 'crafting_table',
    'Table' -> 'crafting_table'. Unknown keys are returned lowercased (and then rejected
    by check_skill with a list of valid names)."""
    k = str(key).strip().strip("'\"`")
    m = re.fullmatch(r"(?:\w+\.)?achievements\[\s*A\.(\w+)\s*\]", k)
    if m:
        k = m.group(1)
    k = re.sub(r"^(?:z|curr|prev|start)\.", "", k)
    k = re.sub(r"^(?:inventory|A|B|M)\.", "", k)
    k = re.sub(r"^(?:inventory|achievement|placed|intrinsic|block|item)\s*[:.]\s*", "", k, flags=re.I)
    k = re.sub(r"[\s\-]+", "_", k).lower()
    k = _KEY_ALIASES.get(k, k)
    if requirement:
        k = _REQUIREMENT_ALIASES.get(k, k)
    return k


def _normalize_dict(d: dict, requirement: bool) -> dict:
    out: dict = {}
    for k, v in (d or {}).items():
        nk = normalize_key(k, requirement)
        if nk in out:  # two spellings of the same key: keep the larger amount
            try:
                v = max((out[nk], str(v)), key=lambda e: exprs.evaluate(e, 1))
            except exprs.ExprError:
                pass
        out[nk] = str(v)
    return out


def valid_key_hint(key: str) -> str:
    vocab = list(INVENTORY_FIELDS) + list(PLACEABLE) + list(ACHIEVEMENT_NAMES) + list(INTRINSIC_FIELDS)
    close = difflib.get_close_matches(key, vocab, n=3, cutoff=0.5)
    hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
    return (hint + " Keys are plain lowercase names, not code: inventory items (" + ", ".join(INVENTORY_FIELDS)
            + "), placed blocks (" + ", ".join(PLACEABLE) + "), achievements (e.g. place_table, collect_wood)"
            + ", or intrinsics (" + ", ".join(INTRINSIC_FIELDS) + ").")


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
            k = normalize_key(k)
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
        sk.requirements = _normalize_dict(sk.requirements, requirement=True)
        sk.consumption = _normalize_dict(sk.consumption, requirement=False)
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
            errs.append(f"{sk.name}: gain key {k!r} is not a valid {g.type} name (valid: {', '.join(vocab)}).{valid_key_hint(k)}")
        try:
            g.amount(1)
        except exprs.ExprError as e:
            errs.append(f"{sk.name}: gain {k!r}: {e}")
    for label, dct in (("requirements", sk.requirements), ("consumption", sk.consumption)):
        for k, v in dct.items():
            if key_type(k) is None:
                errs.append(f"{sk.name}: {label} key {k!r} is not a known inventory/placed/achievement/intrinsic name.{valid_key_hint(k)}")
            elif label == "requirements" and key_type(k) == "achievement":
                # SCALAR E.5: don't add one-time achievements as prerequisites. They unlock once
                # per episode, so a skill that requires one can't be planned a second time.
                errs.append(f"{sk.name}: requirement {k!r} is an achievement; achievements unlock only once per "
                            "episode, so they can't be requirements. Require the item, placed block or stat "
                            "it produces instead (e.g. 'crafting_table' rather than 'place_table').")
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
