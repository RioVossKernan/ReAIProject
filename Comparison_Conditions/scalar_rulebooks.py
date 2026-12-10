"""Benchmark finished rulebooks using native SCALAR's Claude API configuration."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .__main__ import ROOT, settings
from .artifacts import read, save
from .report import CLIP_LABELS
from .scalar_runner import run_cell, scalar_identity


def prepare(args, out, root):
    native_env = {**os.environ, "PYTHONPATH": str(root)}
    native = json.loads(subprocess.check_output([
        sys.executable, "-c",
        "import json; from scalar.config import load_config; "
        "print(json.dumps(load_config('configs/anthropic.yaml', ['training.goal_extra_frames=3e8'])))",
    ], cwd=root, env=native_env))
    if native["llm"]["provider"] != "anthropic":
        raise ValueError("SCALAR configs/anthropic.yaml must use the native Claude provider")
    training = {
        **read(args.config)["training"],
        "evaluation_seed": 123,
        "evaluation_episodes": native["eval"]["episodes"],
        "evaluation_max_steps": native["eval"]["max_steps"],
        "evaluation_greedy": False,
    }
    cfg = {
        "native_scalar": True,
        "scalar_backend": scalar_identity(root, native=True),
        "scalar": native,
        "training": training,
    }
    sources = args.rulebooks.resolve()
    selected = read(sources / "selection.json")["conditions"]
    plan = {"budget_unit": "clips", "cells": []}
    rulebooks = {}
    for condition in CLIP_LABELS:
        rows = selected[condition]
        count = len({row["id"] for row in rows})
        if not count or count != len(rows):
            raise ValueError(f"{condition}: missing or duplicate clip IDs")
        path = sources / condition / "rulebook.md"
        markdown = path.read_text()
        if not markdown.strip():
            raise ValueError(f"{condition}: empty rulebook")
        plan["cells"].append({"condition": condition, "vlm_clips": count,
                              "sha256": hashlib.sha256(markdown.encode()).hexdigest()})
        rulebooks[condition] = markdown
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan_path = out / "selection.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Rulebooks or clip counts changed. Choose a new output directory.")
        settings(out, cfg)
        for cell in plan["cells"]:
            name = cell["condition"]
            directory = out / name / f"clips-{cell['vlm_clips']}"
            save(directory / "rulebook.json", {"rulebook": rulebooks[name]})
        save(plan_path, plan)
    print(f"Prepared {len(plan['cells'])} rulebooks × {len(training['seeds'])} seeds in {out}")


def run(args, out, root):
    cfg = read(out / "config.json")
    if not cfg.get("native_scalar") or cfg["scalar_backend"] != scalar_identity(root, native=True):
        raise ValueError("Use the same SCALAR code and config as the prepared experiment")
    if args.seed not in cfg["training"]["seeds"]:
        raise ValueError("Seed is outside the prepared experiment")
    key = cfg["scalar"]["llm"]["api_key_env"]
    if not os.environ.get(key):
        raise ValueError(f"Set {key} in your environment")
    cell = next(c for c in read(out / "selection.json")["cells"] if c["condition"] == args.condition)
    directory = out / args.condition / f"clips-{cell['vlm_clips']}"
    with (directory / f".seed-{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        text = read(directory / "rulebook.json")["rulebook"]
        if hashlib.sha256(text.encode()).hexdigest() != cell["sha256"]:
            raise ValueError("Prepared rulebook text changed")
        return run_cell(cfg, directory, root, ROOT, seed_filter=args.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scalar-root", type=Path, default=ROOT / "SCALAR")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--config", type=Path, required=True)
    setup.add_argument("--rulebooks", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--condition", choices=CLIP_LABELS, required=True)
    execute.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    out, root = args.out.resolve(), args.scalar_root.resolve()
    if args.command == "prepare":
        prepare(args, out, root)
        return 0
    return run(args, out, root)


if __name__ == "__main__":
    sys.exit(main())
