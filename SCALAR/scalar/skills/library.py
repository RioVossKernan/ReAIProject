"""Versioned skill library.

Skill ids are stable: a name keeps its id across revisions, and ids are never
reused. The network has one head per id.
"""
from __future__ import annotations

import json
import pathlib
from typing import Iterable

from scalar.skills.spec import Skill


class SkillLibrary:
    def __init__(self, skills: Iterable[Skill] = (), ids: dict[str, int] | None = None, version: int = 0):
        self.skills: dict[str, Skill] = {}
        self.ids: dict[str, int] = dict(ids or {})
        self.version = version
        for s in skills:
            self.add(s)

    # ---- mutation ---------------------------------------------------------
    def add(self, skill: Skill) -> None:
        if skill.name in self.skills:
            raise KeyError(f"skill {skill.name!r} already exists")
        self.skills[skill.name] = skill
        if skill.name not in self.ids:
            self.ids[skill.name] = max(self.ids.values(), default=-1) + 1

    def replace(self, skill: Skill) -> None:
        if skill.name not in self.skills:
            raise KeyError(skill.name)
        self.skills[skill.name] = skill

    def remove(self, name: str) -> None:
        self.skills.pop(name)

    # ---- queries ----------------------------------------------------------
    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def __getitem__(self, name: str) -> Skill:
        return self.skills[name]

    def __iter__(self):
        return iter(self.skills.values())

    def __len__(self):
        return len(self.skills)

    def providers(self, key: str) -> list[Skill]:
        """Skills whose gain includes `key`. Skills whose *primary* gain is the key come first."""
        prim = [s for s in self if s.primary_gain() == key]
        other = [s for s in self if key in s.gain and s.primary_gain() != key]
        return prim + other

    def all_gain_keys(self) -> set[str]:
        return {k for s in self for k in s.gain}

    # ---- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": self.version, "ids": self.ids, "skills": [s.to_dict() for s in self]}

    @staticmethod
    def from_dict(d: dict) -> "SkillLibrary":
        return SkillLibrary([Skill.from_dict(s) for s in d["skills"]], ids=d.get("ids"), version=d.get("version", 0))

    def save(self, directory: str | pathlib.Path, bump: bool = True) -> pathlib.Path:
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if bump:
            self.version += 1
        path = directory / f"v{self.version:03d}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))
        (directory / "latest.json").write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @staticmethod
    def load(path: str | pathlib.Path) -> "SkillLibrary":
        path = pathlib.Path(path)
        if path.is_dir():
            path = path / "latest.json"
        return SkillLibrary.from_dict(json.loads(path.read_text()))

    def summary(self, with_code: bool = False) -> str:
        """Compact text listing used inside prompts."""
        lines = []
        for s in self:
            parts = [f"- {s.name}: {s.description}"]
            parts.append(f"  gain: " + ", ".join(f"{k} [{g.type}] {g.expression}" for k, g in s.gain.items()))
            if s.requirements:
                parts.append("  requirements: " + ", ".join(f"{k}: {v}" for k, v in s.requirements.items()))
            if s.consumption:
                parts.append("  consumption: " + ", ".join(f"{k}: {v}" for k, v in s.consumption.items()))
            if s.ephemeral:
                parts.append("  ephemeral: true")
            if with_code and s.reward_code:
                parts.append("  code:\n" + "\n".join("    " + l for l in s.reward_code.splitlines()))
            lines.append("\n".join(parts))
        return "\n".join(lines)
