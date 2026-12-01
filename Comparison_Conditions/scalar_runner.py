"""Hand off a rulebook to SCALAR and translate native evaluation output."""
import os
from pathlib import Path
import subprocess
import sys

from .artifacts import atomic, digest, read, save

ACHIEVEMENTS = {
    "wood": "collect_wood", "table": "place_table",
    "wood_pickaxe": "make_wood_pickaxe", "stone": "collect_stone",
}


def scalar_identity(root, fingerprint):
    files = [*root.joinpath("scalar").rglob("*.py"), *root.joinpath("scalar").rglob("*.md"),
             root / "configs/default.yaml"]
    for name in ("loop.py", "eval.py"):
        if not (root / "scalar" / name).is_file():
            raise ValueError("SCALAR loop and evaluator are required. Use the current main checkout "
                             "or set --scalar-root to its SCALAR directory.")
    return fingerprint({str(path.relative_to(root)): digest(path) for path in sorted(files)})


def run_native(module, args, root, repo, allowed=(0,)):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(repo), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=root, env=env).returncode
    if code not in allowed:
        raise RuntimeError(f"{module} exited with code {code}")
    return code


def run_condition(stage, args, cfg, out, rulebook, root, repo):
    settings = cfg["training"]
    seeds = [args.seed] if stage == "evaluate" else settings["seeds"]
    caps = [args.budget] if stage == "evaluate" else settings["frames_per_skill"]
    if not set(seeds) <= set(settings["seeds"]) or not set(caps) <= set(settings["frames_per_skill"]):
        raise ValueError("Choose a training seed and per-skill frame cap from the configuration")
    rule_file = (out / "scalar_rulebook.md").resolve()
    if rule_file.exists():
        if rule_file.read_text() != rulebook:
            raise ValueError("The rulebook differs from the one passed to SCALAR")
    else:
        atomic(rule_file, lambda stream: stream.write(rulebook.encode()))
    for seed in seeds:
        seed_out = out / f"seed-{seed}"
        for cap in caps:
            job = (seed_out / f"cap-{cap}").resolve()
            config = {
                **cfg["scalar"],
                "run": {"rulebook": str(rule_file), "dir": str(job), "seed": seed, "goal_key": "stone"},
                "training": {**cfg["scalar"]["training"], "frames_per_skill": cap, "goal_extra_frames": 0},
                "analysis": {"enabled": False},
                "survival": {"enabled": False},
                "frontier": {"enabled": False},
            }
            job_cfg = job / "comparison_config.json"
            state_path = job / "state.json"
            if stage != "evaluate":
                job.mkdir(parents=True, exist_ok=True)
                shared_cache = out.resolve() / "llm_cache"
                shared_cache.mkdir(exist_ok=True)
                job_cache = job / "llm_cache"
                if not job_cache.exists():
                    job_cache.symlink_to(os.path.relpath(shared_cache, job), target_is_directory=True)
                save(job_cfg, config)
                options = ["--config", job_cfg]
                if stage == "proposals":
                    options.extend(["--stop-before", "train"])
                state = read(state_path) if state_path.exists() else {}
                if state.get("stage") not in {"done", "stuck"} and (
                    stage != "proposals" or state.get("stage") != "train"
                ):
                    run_native("Comparison_Conditions.scalar_adapter", options, root, repo, allowed=(0, 2, 5))
                if stage == "proposals":
                    continue
            if not state_path.exists():
                raise ValueError(f"No SCALAR state to evaluate in {job}")
            state = read(state_path)
            params = job / "ckpt/params.msgpack"
            result = {"budget_per_skill": cap, "scalar_stage": state["stage"],
                      "training_steps": state["total_frames"], "evaluations": []}
            if params.exists():
                eval_seed = settings["evaluation_seed"]
                run_native("scalar.eval", [
                    "--run", job, "--seed", eval_seed, "--episodes", settings["evaluation_episodes"],
                    "--max-steps", settings["evaluation_max_steps"], "--greedy",
                ], root, repo)
                native = read(job / f"eval_seed{eval_seed}_greedy.json")
                scores = {goal: native["achievements"][achievement] / 100
                          for goal, achievement in ACHIEVEMENTS.items()}
                scores["chain"] = native["goal_success"]
                result["evaluations"].append({
                    "summary": {goal: {"success_rate": rate, "episodes": native["episodes"]}
                                for goal, rate in scores.items()},
                    "evaluation_steps": round(native["mean_length"] * native["episodes"]),
                })
            save(job / "comparison_result.json", result)
