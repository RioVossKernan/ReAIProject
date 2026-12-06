"""Copy a finished run's small, citable files into SCALAR/results/<name>/ for the paper.

    python -m scalar.tools.archive_run <run_dir> <name> [--note "..."]
    python -m scalar.tools.archive_run --add-rulebook results/<name> [...]

Copied: config.json, overrides.txt, state.json, logs/events.jsonl, logs/metrics.jsonl
(gzipped when over 2 MB), library/latest.json, eval_*.json, the Slurm logs, and the
rulebook the run used (rulebook/<file>; see below).
Never copied: checkpoints, llm_cache (can hold large prompts), anything else.
Writes provenance.json (source run, git commits and Slurm jobs found in the logs,
rulebook, archive time) and summary.md (rulebook, eval results with 95% Wilson
intervals, per-skill training).
Refuses to overwrite an existing results/<name>/ unless --force.

Rulebook: the run's config.json names it (run.rulebook, relative to SCALAR/) and its
state.json records the SHA-256 of its text. The rulebook is read from this checkout and
copied only if its hash matches the recorded one, so an edited or regenerated file is
never archived as the text a run used. A mismatch or a missing file is reported in
summary.md and provenance.json, and the copy is skipped.
--add-rulebook adds the rulebook to archives made before this existed, and rewrites
their provenance.json and summary.md.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import time

SCALAR_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = SCALAR_ROOT / "results"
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


def _read_json(p: pathlib.Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _rulebook(src: pathlib.Path, out: pathlib.Path) -> dict:
    """Copy the rulebook named in src/config.json into out/rulebook/ if its text still has
    the SHA-256 recorded in src/state.json. Returns the provenance record."""
    rel = (_read_json(src / "config.json").get("run") or {}).get("rulebook")
    recorded = _read_json(src / "state.json").get("rulebook_sha256")
    rec = {"path": rel, "sha256": recorded, "file": None, "status": "not_recorded"}
    if not rel:
        return rec
    p = pathlib.Path(rel)
    p = p if p.is_absolute() else SCALAR_ROOT / p
    if not p.is_file():
        rec["status"] = "missing"
        return rec
    text = p.read_text()
    found = hashlib.sha256(text.encode()).hexdigest()  # the same hash loop.py records
    if recorded and found != recorded:
        rec.update(status="hash_mismatch", checkout_sha256=found)
        return rec
    dst = out / "rulebook" / p.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    rec.update(file=str(dst.relative_to(out)), sha256=found,
               status="copied" if recorded else "copied_unverified")
    return rec


def _rulebook_line(rb: dict | None) -> str:
    if not rb or not rb.get("path"):
        return "Rulebook: not recorded"
    sha = rb.get("sha256") or "no hash recorded"
    line = f"Rulebook: `{rb['path']}` (SHA-256 `{sha}`)"
    if rb.get("status") == "copied":
        return line + f", copied to `{rb['file']}`"
    if rb.get("status") == "copied_unverified":
        return line + f", copied to `{rb['file']}`; the run recorded no hash, so the copy is unverified"
    if rb.get("status") == "hash_mismatch":
        return line + (f". **Not copied:** the file in this checkout has SHA-256 `{rb['checkout_sha256']}`, "
                       "so it is not the text this run used")
    if rb.get("status") == "missing":
        return line + ". **Not copied:** the file is not in this checkout"
    return line


def _events(run: pathlib.Path) -> list[dict]:
    p = run / "logs" / "events.jsonl"
    gz = p.with_name(p.name + ".gz")
    if p.exists():
        text = p.read_text()
    elif gz.exists():
        text = gzip.open(gz, "rt").read()
    else:
        return []
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def summarize(name: str, evals: dict[str, dict], events: list[dict], prov: dict) -> str:
    L = [f"# {name}", "", f"Source run: `{prov['source_run']}`  ",
         f"Git commit(s): {', '.join(prov['git_commits']) or 'unknown'}  ",
         f"Slurm jobs: {', '.join(prov['slurm_jobs']) or 'unknown'}  ",
         _rulebook_line(prov.get("rulebook")) + "  ",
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
    rb = _rulebook(run, out)
    if rb["file"]:
        copied.append(rb["file"])
    prov = {"name": name, "source_run": str(run), "git_commits": commits, "slurm_jobs": jobs,
            "rulebook": rb, "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "archived_from_commit": here, "note": note, "files": copied}
    events = _events(run)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "summary.md").write_text(summarize(name, evals, events, prov))
    return out


def add_rulebook(out: pathlib.Path) -> dict:
    """Add the rulebook to an archive made before archives included it; rewrite its
    provenance.json and summary.md. Everything else in the archive is left as it is."""
    out = out.resolve()
    prov = _read_json(out / "provenance.json")
    if not prov:
        raise SystemExit(f"{out} has no provenance.json; is it an archive?")
    rb = _rulebook(out, out)  # the archive holds the run's config.json and state.json
    prov["rulebook"] = rb
    prov["files"] = [f for f in prov.get("files", []) if not f.startswith("rulebook/")]
    if rb["file"]:
        prov["files"].append(rb["file"])
    prov["rulebook_added_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    evals = {p.name: json.loads(p.read_text()) for p in sorted(out.glob("eval_*.json"))}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "summary.md").write_text(summarize(prov.get("name", out.name), evals, _events(out), prov))
    return rb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--note", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--add-rulebook", nargs="+", metavar="ARCHIVE", type=pathlib.Path,
                    help="add the rulebook to existing archives instead of archiving a run")
    a = ap.parse_args(argv)
    if a.add_rulebook:
        for out in a.add_rulebook:
            print(f"{out}: {_rulebook_line(add_rulebook(out))}")
        return
    if not (a.run and a.name):
        ap.error("give <run_dir> <name>, or --add-rulebook ARCHIVE...")
    out = archive(pathlib.Path(a.run), a.name, a.note, a.force)
    print((out / "summary.md").read_text())
    rb = json.loads((out / "provenance.json").read_text())["rulebook"]
    if rb["status"] not in ("copied",):
        print("WARNING:", _rulebook_line(rb))
    print("archived to", out)


if __name__ == "__main__":
    main()
