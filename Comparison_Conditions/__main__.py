"""Entry point for staged comparison runs."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess

from .artifacts import digest, read, save

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("static", "recorded", "real-probes", "world-model")
STAGES = ("evidence", "rulebook", "proposals", "train")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_identity():
    directories = (ROOT / "World_Model" / "crafter-main" / "crafter",)
    files = list((ROOT / "Comparison_Conditions").glob("*.py"))
    files += [p for folder in directories for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".png")]
    return fingerprint({str(file.relative_to(ROOT)): digest(file) for file in sorted(files)})


def versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pillow", "ruamel.yaml", "opensimplex", "imageio", "optax",
                 "matplotlib", "craftax", "jax", "flax", "openai"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def validate(cfg):
    from .env import ACTIONS

    evidence, train = cfg["evidence"], cfg["training"]
    seed_sets = [evidence["seeds"], train["seeds"], [train["evaluation_seed"]]]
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
    caps = train["frames_per_skill"]
    update_size = cfg["scalar"]["ppo"]["num_envs"] * cfg["scalar"]["ppo"]["num_steps"]
    if update_size < 1 or not caps or sorted(set(caps)) != caps or any(
        type(cap) is not int or cap <= 0 or cap % update_size for cap in caps
    ):
        raise ValueError("Frame caps must increase and be positive multiples of SCALAR's PPO update size")
    if not 0 <= evidence["warmup_steps"] < evidence["episode_steps"] or min(
        evidence["clip_steps"], train["evaluation_episodes"], train["evaluation_max_steps"]
    ) < 1:
        raise ValueError("Check evidence horizons and evaluation sizes")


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
    from .scalar_runner import run_condition, scalar_identity

    scalar_root = Path(args.scalar_root).resolve()
    native_id = scalar_identity(scalar_root, fingerprint) if args.stage not in ("evidence", "rulebook") else None
    runtime = versions()
    external = str(Path(args.world_model_input).resolve()) if args.world_model_input else None
    control = {**cfg, "evidence": {k: v for k, v in cfg["evidence"].items() if k != "real_probe_manifest"}}
    record = {"condition": args.condition, "config": cfg, "external_source": external,
              "comparison_identity": fingerprint(control),
              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_identity": source_identity(), "runtime": runtime,
              "scalar_identity": native_id, "training_environment": "craftax-classic",
              "python_hash_seed": os.environ.get("PYTHONHASHSEED")}
    identity_path = out / "run.json"
    if identity_path.exists():
        previous = read(identity_path)
        old_native = previous.get("scalar_identity")
        if {**previous, "scalar_identity": None} != {**record, "scalar_identity": None} or (
            old_native and native_id and old_native != native_id
        ):
            raise ValueError("Run directory belongs to a different configuration, code revision, or runtime")
        record["scalar_identity"] = native_id or old_native
    save(identity_path, record)
    evidence_path = out / "evidence" / "manifest.json"
    rule_path = out / "rulebook.json"
    execute = ("evidence", "rulebook", "train") if args.stage == "all" else (args.stage,)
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
        else:
            check_evidence(out, read(evidence_path))
            run_condition(stage, args, cfg, out, read(rule_path)["rulebook"], scalar_root, ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--condition", choices=CONDITIONS, required=True)
    run.add_argument("--stage", choices=("all", *STAGES, "evaluate"), default="all")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--world-model-input")
    run.add_argument("--scalar-root", type=Path, default=ROOT / "SCALAR")
    run.add_argument("--budget", type=int, help="Per-skill SCALAR frame cap to evaluate")
    run.add_argument("--seed", type=int)
    report = sub.add_parser("compare")
    report.add_argument("runs", nargs="+")
    check = sub.add_parser("check")
    check.add_argument("--scalar-root", type=Path, default=ROOT / "SCALAR")
    args = parser.parse_args()
    if args.command == "check":
        from . import env  # noqa: F401
        from .scalar_runner import run_native, scalar_identity

        native = args.scalar_root.resolve()
        scalar_identity(native, fingerprint)
        run_native("Comparison_Conditions.scalar_adapter", ["--help"], native, ROOT)
        run_native("scalar.eval", ["--help"], native, ROOT)
        print(json.dumps(versions(), indent=2))
        return
    if args.command == "compare":
        from .paper.__main__ import print_comparison

        print_comparison(args.runs)
        return
    if args.stage == "evaluate" and (args.budget is None or args.seed is None):
        parser.error("The evaluate stage requires --budget and --seed")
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
