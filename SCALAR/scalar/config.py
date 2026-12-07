"""YAML config with dotted CLI overrides:  python -m scalar.loop --config configs/default.yaml ppo.num_envs=64"""
from __future__ import annotations

import copy
import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent  # the SCALAR/ folder


class Config(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k) from None
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def __setattr__(self, k, v):
        self[k] = v

    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))


def _coerce(s: str) -> Any:
    return yaml.safe_load(s)


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | pathlib.Path | None = None, overrides: list[str] | None = None) -> Config:
    base = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    if path is not None:
        p = pathlib.Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        if p.resolve() != (ROOT / "configs" / "default.yaml").resolve():
            _deep_update(base, yaml.safe_load(p.read_text()) or {})
    for o in overrides or []:
        if "=" not in o:
            raise ValueError(f"override must be key=value, got {o!r}")
        key, val = o.split("=", 1)
        d = base
        parts = key.split(".")
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = _coerce(val)
    _normalize(base)
    return _wrap(base)


def _normalize(cfg: dict) -> None:
    # YAML parses 3.0e7 as a float; make counts ints
    for sec, keys in {"training": ("frames_per_skill", "goal_extra_frames"), "survival": ("frames_per_skill",)}.items():
        for k in keys:
            if k in cfg.get(sec, {}):
                cfg[sec][k] = int(float(cfg[sec][k]))


def _wrap(d):
    if isinstance(d, dict):
        return Config({k: _wrap(v) for k, v in d.items()})
    return d


def resolve_path(p: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(p)
    return p if p.is_absolute() else ROOT / p
