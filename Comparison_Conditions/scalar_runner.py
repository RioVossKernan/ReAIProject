"""Delegate training and evaluation to the shared SCALAR implementation."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .artifacts import atomic, digest, read, save

MILESTONES = ("collect_wood", "collect_stone", "collect_iron", "collect_diamond")


def scalar_identity(root, native=False):
    for name in ("loop.py", "eval.py", "config.py"):
        if not (root / "scalar" / name).is_file():
            raise ValueError("Use --scalar-root with an updated SCALAR checkout containing its loop and evaluator")
    files = [*root.joinpath("scalar").rglob("*.py"), *root.joinpath("scalar").rglob("*.md"),
             root / "configs/default.yaml"]
    if native:
        files.append(root / "configs/anthropic.yaml")
    hashes = {str(path.relative_to(root)): digest(path) for path in sorted(files)}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def run_native(module, args, root, repo, allowed=(0,), forward_walltime=False):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(repo), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-m", module, *map(str, args)]
    if forward_walltime:
        with subprocess.Popen(command, cwd=root, env=env) as child:
            def checkpoint(signum, _frame):
                if child.poll() is None:
                    child.send_signal(signum)

            previous = signal.signal(signal.SIGUSR1, checkpoint)
            try:
                code = child.wait()
            finally:
                signal.signal(signal.SIGUSR1, previous)
    else:
        code = subprocess.run(command, cwd=root, env=env).returncode
    if code not in allowed:
        raise RuntimeError(f"{module} exited with code {code}")
    return code


def evaluation(job, cfg, root, repo):
    settings = cfg["training"]
    seed = settings["evaluation_seed"]
    greedy = settings.get("evaluation_greedy", True)
    path = job / f"eval_seed{seed}{'_greedy' if greedy else ''}.json"
    if not path.exists():
        native = cfg.get("native_scalar", False)
        module = "Comparison_Conditions.scalar_adapter" if native else "scalar.eval"
        code = run_native(module, [
            *(["--eval"] if native else []),
            "--run", job, "--seed", seed, "--episodes", settings["evaluation_episodes"],
            "--max-steps", settings["evaluation_max_steps"], *(["--greedy"] if greedy else []),
        ], root, repo, allowed=(0, 6) if native else (0,))
        if code == 6:
            return None
    native = read(path)
    rates = native["achievements"]
    return {
        "episodes": native["episodes"],
        "mean_achievements": sum(rates.values()) / 100,
        **({"goal_success": native["goal_success"]} if "goal_success" in native else {}),
        **{key: rates[key] / 100 for key in MILESTONES},
    }


def run_cell(cfg, directory, root, repo, seed_filter=None):
    rulebook = directory / "scalar_rulebook.md"
    source = read(directory / "rulebook.json")["rulebook"]
    if rulebook.exists() and rulebook.read_text() != source:
        raise ValueError("Cannot resume a SCALAR run with a changed rulebook")
    if not rulebook.exists():
        atomic(rulebook, lambda stream: stream.write(source.encode()))
    settings = cfg["training"]
    native = cfg.get("native_scalar", False)
    for seed in settings["seeds"]:
        if seed_filter is not None and seed != seed_filter:
            continue
        job = directory / f"seed-{seed}"
        result = job / "result.json"
        if result.exists() and read(result)["status"] in ("done", "stuck"):
            continue
        state_path = job / "state.json"
        state = read(state_path) if state_path.exists() else {}
        if state.get("stage") not in ("done", "stuck"):
            config = {
                **cfg["scalar"],
                "run": {**cfg["scalar"].get("run", {}), "rulebook": str(rulebook),
                        "dir": str(job), "seed": seed, "goal_key": "diamond"},
                "comparison_checkpoints": settings["checkpoints"],
            }
            job_cfg = job / "comparison_config.json"
            save(job_cfg, config)
            code = run_native("Comparison_Conditions.scalar_adapter", [
                "--config", job_cfg, *(["--native-prompts"] if native else []),
            ], root, repo, allowed=(0, 2, 4), forward_walltime=native)
            if native and code == 4:
                return code
        state = read(state_path)
        actual = state.get("comparison_frames", state.get("total_frames", 0))
        snapshots = job / "comparison_checkpoints"
        evaluations = {}
        if snapshots.exists():
            for checkpoint in sorted(snapshots.iterdir()):
                if not (checkpoint / "ready.json").exists():
                    continue
                frames = int(checkpoint.name)
                evaluations[frames] = evaluation(checkpoint, cfg, root, repo)
        if (state["stage"] in ("done", "stuck") and actual and (native or actual not in evaluations)
                and (job / "ckpt/params.msgpack").exists()):
            # The native evaluator reads its existing checkpoint layout.
            final = evaluation(job, cfg, root, repo)
            if final is not None or actual not in evaluations:
                evaluations[actual] = final
        save(result, {
            "status": state["stage"],
            "reason": state.get("stuck_reason"),
            "last_rl_steps": actual,
            "ended_early": state["stage"] in ("done", "stuck") and actual < settings["checkpoints"][-1],
            "unevaluable_steps": sorted(k for k, value in evaluations.items() if value is None),
            "evaluations": [{"rl_steps": k, **value} for k, value in sorted(evaluations.items())
                            if value is not None],
        })
    return 0
