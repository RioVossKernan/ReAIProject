"""Copy a finished run's small, citable files into SCALAR/results/<name>/ for the paper.

    python -m scalar.tools.archive_run <run_dir> <name> [--note "..."]

Copied: config.json, overrides.txt, state.json, logs/events.jsonl, logs/metrics.jsonl
(gzipped when over 2 MB), library/latest.json, eval_*.json, and the Slurm logs.
Never copied: checkpoints, llm_cache (can hold large prompts), anything else.
Writes provenance.json (source run, git commits and Slurm jobs found in the logs,
archive time) and summary.md (eval results with 95% Wilson intervals, per-skill training).
Refuses to overwrite an existing results/<name>/ unless --force.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import re
import shutil
import subprocess
import time

RESULTS = pathlib.Path(__file__).resolve().parents[2] / "results"
GZIP_OVER = 2 * 1024 * 1024
FILES = ["config.json", "overrides.txt", "config_file.txt", "state.json",
         "logs/events.jsonl", "logs/metrics.jsonl", "library/latest.json"]


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _copy(src: pathlib.Path, dst: pathlib.Path, base: pathlib.Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size > GZIP_OVER:
        dst = dst.with_name(dst.name + ".gz")
        with open(src, "rb") as f, gzip.open(dst, "wb") as g:
            shutil.copyfileobj(f, g)
    else:
        shutil.copy2(src, dst)
    return str(dst.relative_to(base))


def _events(run: pathlib.Path) -> list[dict]:
    p = run / "logs" / "events.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def summarize(name: str, run: pathlib.Path, evals: dict[str, dict], events: list[dict], prov: dict) -> str:
    L = [f"# {name}", "", f"Source run: `{prov['source_run']}`  ",
         f"Git commit(s): {', '.join(prov['git_commits']) or 'unknown'}  ",
         f"Slurm jobs: {', '.join(prov['slurm_jobs']) or 'unknown'}  ",
         f"Archived: {prov['archived_at']}", ""]
    if prov.get("note"):
        L += [prov["note"], ""]
    for fname, e in sorted(evals.items()):
        n = int(e.get("episodes", 0))
        L += [f"## Evaluation `{fname}`", "",
              f"{n} episodes, {'greedy' if e.get('greedy') else 'sampled'} actions. Intervals are 95% Wilson.", "",
              "| Metric | Value | 95% CI |", "|---|---|---|"]
        for k in ("goal_success", "deaths", "timeouts", "unfinished"):
            if k in e:
                lo, hi = wilson(float(e[k]), n)
                L.append(f"| {k} | {e[k]:.1%} | {lo:.1%} – {hi:.1%} |")
        for k in ("mean_length", "mean_interrupts", "crafter_score"):
            if k in e:
                L.append(f"| {k} | {e[k]:.2f} | |")
        if e.get("plan"):
            L += ["", f"Plan: `{e['plan']}`"]
        if e.get("completed"):
            L += ["", "| Plan step | Completed |", "|---|---|"]
            L += [f"| {k} | {v:.1%} |" for k, v in e["completed"].items()]
        dc = e.get("death_causes")
        if dc:
            L += ["", "Deaths by cause (share of deaths): " + ", ".join(f"{k} {v:.0%}" for k, v in dc["causes"].items()),
                  "", "Deaths by plan step: " + ", ".join(f"{k} {v:.0%}" for k, v in dc["at_step"].items()),
                  "", f"Died during a survival interrupt: {dc['during_survival_interrupt']:.0%}"]
        sw = e.get("stalled_with_achievement")
        if sw:
            L += ["", "Ended on a step although its achievement was unlocked (share of episodes): "
                  + ", ".join(f"{k} {v:.0%}" for k, v in sw.items())]
        L.append("")
    ends = [ev for ev in events if ev.get("event") == "train_end"]
    if ends:
        L += ["## Training stages", "", "| Skill | Status | Success rate | Frames |", "|---|---|---|---|"]
        for ev in ends:
            L.append(f"| {ev.get('skill')} | {ev.get('status')} | {ev.get('success_rate', '')} | {ev.get('frames', '')} |")
        L.append("")
    final = [ev for ev in events if ev.get("event") in ("done", "stuck")]
    if final:
        L += [f"Run ended: `{json.dumps(final[-1])[:300]}`", ""]
    return "\n".join(L)


def archive(run: pathlib.Path, name: str, note: str = "", force: bool = False) -> pathlib.Path:
    run = run.resolve()
    if not (run / "state.json").exists() and not list(run.glob("eval_*.json")):
        raise SystemExit(f"{run} does not look like a SCALAR run (no state.json or eval_*.json)")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise SystemExit("name may only use letters, digits, '_', '-', '.'")
    out = RESULTS / name
    if out.exists():
        if not force:
            raise SystemExit(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    copied = []
    for rel in FILES:
        if (run / rel).exists():
            copied.append(_copy(run / rel, out / rel, out))
    evals = {}
    for p in sorted(run.glob("eval_*.json")):
        copied.append(_copy(p, out / p.name, out))
        evals[p.name] = json.loads(p.read_text())
    commits, jobs = [], []
    for p in sorted(run.glob("slurm-*.out")):
        copied.append(_copy(p, out / "slurm" / p.name, out))
        m = re.search(r"slurm-\w+-(\d+)\.out$", p.name)
        if m:
            jobs.append(f"{p.name.split('-')[1]}:{m.group(1)}")
        for c in re.findall(r"^== repo (\w+)", p.read_text(errors="replace"), re.M):
            if c not in commits:
                commits.append(c)
    try:
        here = subprocess.run(["git", "-C", str(RESULTS.parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        here = ""
    prov = {"name": name, "source_run": str(run), "git_commits": commits, "slurm_jobs": jobs,
            "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "archived_from_commit": here,
            "note": note, "files": copied}
    events = _events(run)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "summary.md").write_text(summarize(name, run, evals, events, prov))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("name")
    ap.add_argument("--note", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out = archive(pathlib.Path(a.run), a.name, a.note, a.force)
    print((out / "summary.md").read_text())
    print("archived to", out)


if __name__ == "__main__":
    main()
