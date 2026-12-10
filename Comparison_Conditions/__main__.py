"""Prepare archived evidence, run shared inference and SCALAR, or export results."""
import argparse
import fcntl
from pathlib import Path

from .artifacts import digest, read, save

ROOT = Path(__file__).resolve().parents[1]


def settings(out, config):
    cfg = config if isinstance(config, dict) else read(config)
    training = cfg["training"]
    batch = cfg["scalar"]["ppo"]["num_envs"] * cfg["scalar"]["ppo"]["num_steps"]
    points = training["checkpoints"]
    if batch <= 0 or not points or sorted(set(points)) != points or any(
        type(step) is not int or step <= 0 or step % batch for step in points
    ):
        raise ValueError("RL checkpoints must increase and be positive multiples of the PPO batch size")
    seeds = training["seeds"]
    if (not seeds or len(set(seeds)) != len(seeds) or training["evaluation_seed"] in seeds
            or min(training["evaluation_episodes"], training["evaluation_max_steps"]) < 1):
        raise ValueError("Use distinct training and evaluation seeds and positive evaluation limits")
    identity = out / "config.json"
    if identity.exists() and read(identity) != cfg:
        raise ValueError("This experiment directory already has a different config")
    if not identity.exists():
        save(identity, cfg)
    return cfg


def run(args, cfg, out, plan):
    from .evidence import prepare
    from .integrations import consolidate_archive, describe_archive, generate_rulebook
    from .scalar_runner import run_cell, scalar_identity

    chosen = [cell for cell in plan["cells"] if
              (args.condition is None or args.condition == cell["condition"]) and
              (args.frames is None or args.frames == cell["vlm_frames"])]
    if not chosen:
        raise ValueError("No selected evidence cell matches these filters")
    if args.stage in ("all", "scalar"):
        identity = {"backend": scalar_identity(args.scalar_root)}
        record = out / "scalar_backend.json"
        if record.exists() and read(record) != identity:
            raise ValueError("The SCALAR backend has changed for this experiment")
        save(record, identity)
    for cell in chosen:
        job = out / cell["condition"] / f"frames-{cell['vlm_frames']}"
        job.mkdir(parents=True, exist_ok=True)
        with (job / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evidence = job / "evidence"
            manifest = evidence / "manifest.json"
            rulebook = job / "rulebook.json"
            if args.stage in ("all", "evidence") and not manifest.exists():
                if args.cache is None:
                    raise ValueError("--cache is required to prepare archive evidence")
                prepare(plan, cell, args.cache, evidence)
            archive = cfg["rulebook"].get("archive")
            if args.stage == "describe" and not archive:
                raise ValueError("The describe stage requires rulebook.archive settings")
            if args.stage == "all" and archive:
                raise ValueError("Run separate describe, rulebook, and scalar stages for the archive configuration")
            if args.stage in ("all", "describe", "rulebook"):
                record = read(manifest)
                public = evidence / "public"
                if {path.name: digest(path) for path in public.iterdir()} != record["public_hashes"]:
                    raise ValueError("Prepared VLM inputs have changed")
                if args.stage == "describe":
                    descriptions = describe_archive(public / "examples.json", archive["vision"])
                    save(evidence / "descriptions/complete.json", descriptions)
                    continue
                if not rulebook.exists():
                    result = (consolidate_archive(evidence, read(evidence / "descriptions/complete.json"),
                                                  archive["writer"]) if archive else
                              generate_rulebook(public / "examples.json", cfg["rulebook"]))
                    consumed = result.get("frames_consumed")
                    if type(consumed) is not int or consumed != cell["vlm_frames"]:
                        raise ValueError("VLM adapter must confirm the exact number of frames it consumed")
                    save(rulebook, result)
            if args.stage in ("all", "scalar"):
                run_cell(cfg, job, args.scalar_root, ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    select.add_argument("--archive", required=True, type=Path)
    execute = sub.add_parser("run")
    execute.add_argument("--cache", type=Path)
    execute.add_argument("--condition")
    execute.add_argument("--frames", type=int)
    execute.add_argument("--stage", choices=("all", "evidence", "describe", "rulebook", "scalar"), default="all")
    execute.add_argument("--scalar-root", type=Path, default=ROOT / "SCALAR")
    report = sub.add_parser("report")
    report.add_argument("--line-frames", type=int, action="append")
    for command in (select, execute, report):
        command.add_argument("--out", required=True, type=Path)
    for command in (select, execute):
        command.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "Comparison_Conditions"):
        parser.error("Choose an output inside Comparison_Conditions or outside the checkout")
    if args.command == "report":
        from .report import report_experiment
        report_experiment(out, args.line_frames)
    elif args.command == "select":
        from .evidence import write_selection
        cfg = settings(out, args.config)
        write_selection(args.archive, cfg["evidence"], out)
    else:
        args.scalar_root = args.scalar_root.resolve()
        cfg = settings(out, args.config)
        run(args, cfg, out, read(out / "selection.json"))


if __name__ == "__main__":
    main()
