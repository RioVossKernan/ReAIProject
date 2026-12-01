"""Entry point for staged comparison runs."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess

from .artifacts import digest, read, save

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("static", "recorded", "real-probes", "world-model")
STAGES = ("evidence", "rulebook", "proposals", "train")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_identity():
    directories = (ROOT / "SCALAR" / "scalar", ROOT / "World_Model" / "crafter-main" / "crafter")
    files = [ROOT / "PPO_Crafter" / "ppo_crafter.py", *(ROOT / "Comparison_Conditions").glob("*.py")]
    files += [p for folder in directories for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".png")]
    return fingerprint({str(file.relative_to(ROOT)): digest(file) for file in sorted(files)})


def versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pillow", "ruamel.yaml", "opensimplex", "imageio", "torch",
                 "matplotlib", "craftax", "jax", "flax", "openai"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def validate(cfg):
    from .env import ACTIONS

    evidence, train = cfg["evidence"], cfg["training"]
    seed_sets = [evidence["seeds"], train["seeds"], train["evaluation_seeds"]]
    seen = set()
    for seeds in seed_sets:
        if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("Each split requires unsigned 32-bit integer seeds")
        if len(set(seeds)) != len(seeds) or seen.intersection(seeds):
            raise ValueError("Evidence, training and held-out evaluation seed lists must be disjoint and unique")
        seen.update(seeds)
    candidates = evidence["candidate_actions"]
    if (not candidates or len(set(candidates)) != len(candidates)
            or any(type(action) is not int or not 0 <= action < len(ACTIONS) for action in candidates)):
        raise ValueError("Candidate actions must be unique valid Crafter action indices")
    budgets = train["budgets_per_goal"]
    if not budgets or sorted(set(budgets)) != budgets or budgets[0] < 1:
        raise ValueError("Training budgets must be positive and strictly increasing")
    if evidence["warmup_steps"] < 0 or evidence["warmup_steps"] >= evidence["episode_steps"]:
        raise ValueError("Warmup must stop before the episode limit")
    if min(evidence["clip_steps"], train["episode_steps"], train["rollout_steps"],
           train["skill_steps"], train["checkpoint_every_attempts"], train["torch_threads"],
           train["ppo"]["n_epochs"], train["ppo"]["batch_size"]) < 1:
        raise ValueError("Expected positive horizons, update sizes and checkpoint intervals")
    if not 0 < train["success_threshold"] <= 1 or train["ppo"]["device"] != "cpu":
        raise ValueError("Set a threshold in (0, 1] and use CPU for checkpoint RNG reproducibility")
    train["reserved_seeds"] = sorted(seen)


def evidence_stage(condition, cfg, directory, external):
    from .evidence import collect, import_world_model

    if condition == "world-model":
        manifest = import_world_model(external, cfg, directory)
    else:
        manifest = collect(condition, cfg, directory)
    manifest["public_hashes"] = {path.name: digest(path) for path in (directory / "public").iterdir()}
    return manifest


def check_evidence(out, manifest):
    public = out / "evidence" / "public"
    current = {path.name: digest(path) for path in public.iterdir()}
    if current != manifest["public_hashes"]:
        raise ValueError("Evidence files differ from the completed stage manifest")
    return public / "examples.json"


def run_locked(args, out):
    cfg = read(args.config)
    validate(cfg)
    if args.condition == "world-model" and not args.world_model_input:
        raise ValueError("The world-model condition requires --world-model-input")
    if args.condition != "world-model" and args.world_model_input:
        raise ValueError("--world-model-input applies only to the world-model condition")
    runtime = versions()
    external = str(Path(args.world_model_input).resolve()) if args.world_model_input else None
    control = {**cfg, "evidence": {k: v for k, v in cfg["evidence"].items() if k != "real_probe_manifest"}}
    record = {"condition": args.condition, "config": cfg, "external_source": external,
              "comparison_identity": fingerprint(control),
              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_identity": source_identity(), "runtime": runtime,
              "python_hash_seed": os.environ.get("PYTHONHASHSEED")}
    identity_path = out / "run.json"
    if identity_path.exists() and read(identity_path) != record:
        raise ValueError("Run directory belongs to a different configuration, code revision, or runtime")
    if not identity_path.exists():
        save(identity_path, record)
    evidence_path = out / "evidence" / "manifest.json"
    rule_path = out / "rulebook.json"
    proposal_path = out / "proposals.json"
    execute = STAGES if args.stage == "all" else (args.stage,)
    for stage in execute:
        if stage == "evidence":
            if evidence_path.exists():
                check_evidence(out, read(evidence_path))
            else:
                save(evidence_path, evidence_stage(args.condition, cfg["evidence"], evidence_path.parent, external))
        elif stage == "rulebook":
            from .integrations import generate_rulebook

            examples = check_evidence(out, read(evidence_path))
            if not rule_path.exists():
                save(rule_path, generate_rulebook(examples, cfg["rulebook"]))
        elif stage == "proposals":
            from .scalar_adapter import proposals

            check_evidence(out, read(evidence_path))
            if not proposal_path.exists():
                save(proposal_path, proposals(read(rule_path)["rulebook"], cfg["scalar"], out))
        else:
            from .training import Curriculum, train

            check_evidence(out, read(evidence_path))
            proposed = read(proposal_path)
            identity = fingerprint([record, digest(evidence_path), digest(rule_path), digest(proposal_path)])
            if stage == "evaluate":
                curriculum = Curriculum(proposed, cfg["training"], args.seed)
                progress = curriculum.load_checkpoint(args.checkpoint, identity)
                evaluation = curriculum.evaluate(cfg["training"]["evaluation_seeds"])
                save(out / f"evaluation-seed-{args.seed}-steps-{sum(progress['counts'].values())}.json",
                     evaluation)
                print(json.dumps(evaluation["summary"], indent=2))
            else:
                for seed in cfg["training"]["seeds"]:
                    seed_out = out / f"seed-{seed}"
                    try:
                        train(proposed, cfg["training"], seed, seed_out, identity)
                    except (ValueError, ArithmeticError, TypeError) as error:
                        save(seed_out / "training_failure.json",
                             {"type": type(error).__name__, "error": str(error)})
                        raise


def compare(paths):
    result = {}
    identities = set()
    seen = set()
    failures = []
    for folder in paths:
        folder = Path(folder)
        record = read(folder / "run.json")
        identities.add((record["comparison_identity"], record["source_identity"],
                        fingerprint(record["runtime"]), record["python_hash_seed"]))
        condition = record["condition"]
        for seed in record["config"]["training"]["seeds"]:
            if (condition, seed) in seen:
                raise ValueError("Duplicate condition and training seed")
            seen.add((condition, seed))
            results_path = folder / f"seed-{seed}" / "results.json"
            if not results_path.exists():
                diagnostics = folder / "proposal_diagnostics.json"
                failures.append({
                    "condition": condition, "seed": seed, "status": "no_training_results",
                    "proposal_events": read(diagnostics)["events"] if diagnostics.exists() else [],
                })
                continue
            training = read(results_path)
            for row in training["evaluations"]:
                key = (condition, row["training_steps"])
                result.setdefault(key, []).append({
                    "seed": seed, "goals": row["summary"], "evaluation_steps": row["real_steps"],
                    "first_threshold_steps": training["first_threshold_steps"],
                })
    if len(identities) != 1:
        raise ValueError("Comparison controls, source code or runtime differ across runs")
    for failure in failures:
        print(json.dumps(failure))
    for (condition, budget), rows in sorted(result.items()):
        summary = {}
        for goal in rows[0]["goals"]:
            rates = [row["goals"][goal]["success_rate"] for row in rows]
            summary[goal] = {"mean": statistics.mean(rates),
                             "seed_stdev": statistics.stdev(rates) if len(rates) > 1 else None}
        print(json.dumps({"condition": condition, "training_steps": budget, "summary": summary, "seeds": rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--condition", choices=CONDITIONS, required=True)
    run.add_argument("--stage", choices=("all", *STAGES, "evaluate"), default="all")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--world-model-input")
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--seed", type=int)
    report = sub.add_parser("compare")
    report.add_argument("runs", nargs="+")
    sub.add_parser("check")
    args = parser.parse_args()
    if args.command == "check":
        from . import env, scalar_adapter, training  # noqa: F401
        import openai  # noqa: F401
        print(json.dumps(versions(), indent=2))
        return
    if args.command == "compare":
        compare(args.runs)
        return
    if args.stage == "evaluate" and (args.checkpoint is None or args.seed is None):
        parser.error("The evaluate stage requires --checkpoint and --seed")
    if args.out.resolve().is_relative_to(ROOT) and not args.out.resolve().is_relative_to(ROOT / "Comparison_Conditions"):
        parser.error("Place run outputs in Comparison_Conditions or outside the checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process currently owns the run directory")
        run_locked(args, args.out)


if __name__ == "__main__":
    main()
