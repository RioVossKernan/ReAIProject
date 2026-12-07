"""Model selection (plan Phase 2): run SCALAR's LLM stages with a candidate model
and score the result. Run each candidate against the same rulebook; pick by
`reward_code.pass_rate` first, then `oracle.*` agreement.

    python -m scalar.tools.llm_benchmark --out docs/llm_bench/<name>.json \\
        llm.model=<served-name> llm.base_url=http://localhost:8000/v1

Scores:
  reward_code.pass_rate         skills whose code passed validation within the attempt budget
  reward_code.first_try_rate    ... on the first answer (no error feedback needed)
  prereqs.pass_rate             skills whose prerequisites passed structural checks
  oracle.path_coverage          true diamond-path skills whose primary gain an LLM skill provides
  oracle.requirement_key_f1     requirement keys vs. the truth, per matched skill (mean F1)
  oracle.quantity_exact         matched requirement quantities equal to the truth (at n=1)
  plan.ok / plan.length         whether a diamond plan exists from the generated library
The oracle is used only to SCORE here; it is never shown to the model.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

from scalar.config import load_config, resolve_path
from scalar.llm import stages
from scalar.llm.client import LLMClient
from scalar.planner.planner import PlanError, plan
from scalar.skills import exprs
from scalar.skills.oracle import oracle_library


def _n_calls(llm) -> int:
    u = llm.usage
    return u["calls"] + u.get("cached", 0)


def benchmark(llm, rulebook: str, goal_key: str = "diamond", codegen_attempts: int = 4, log=print) -> dict:
    t0 = time.time()
    lib = stages.extract_skills(llm, rulebook)
    log(f"extracted {len(lib)} skills: {', '.join(lib.skills)}")
    pre_ok = 0
    for name in list(lib.skills):
        s, errs = stages.infer_prereqs(llm, rulebook, lib, name)
        if not errs:
            lib.replace(s)
            pre_ok += 1
        else:
            log(f"prereqs failed for {name}: {errs[:2]}")
    code_ok = first_try = 0
    for name in list(lib.skills):
        before = _n_calls(llm)
        s, errs = stages.generate_reward(llm, lib[name], attempts=codegen_attempts)
        if not errs:
            lib.replace(s)
            code_ok += 1
            if _n_calls(llm) - before == 2:  # one design call + one code call
                first_try += 1
        else:
            log(f"reward code failed for {name}: {errs[:2]}")

    # agreement with the truth (scoring only)
    truth = oracle_library()
    path = plan(truth, goal_key).unique_skills()
    matched, f1s, q_total, q_exact = 0, [], 0, 0
    for tname in path:
        t = truth[tname]
        cands = lib.providers(t.primary_gain())
        if not cands:
            log(f"no generated skill provides {t.primary_gain()!r} (truth: {tname})")
            continue
        matched += 1
        g = cands[0]
        tk, gk = set(t.requirements), set(g.requirements)
        p = len(tk & gk) / len(gk) if gk else (1.0 if not tk else 0.0)
        r = len(tk & gk) / len(tk) if tk else 1.0
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
        for k in tk & gk:
            q_total += 1
            try:
                q_exact += exprs.evaluate(g.requirements[k], 1) == exprs.evaluate(t.requirements[k], 1)
            except exprs.ExprError:
                pass
    try:
        p_gen = plan(lib, goal_key)
        plan_info = {"ok": True, "length": len(p_gen.steps), "plan": str(p_gen)}
    except PlanError as e:
        plan_info = {"ok": False, "error": str(e)}
    n = max(len(lib), 1)
    return {
        "skills": list(lib.skills),
        "prereqs": {"pass_rate": pre_ok / n},
        "reward_code": {"pass_rate": code_ok / n, "first_try_rate": first_try / n},
        "oracle": {"path_coverage": matched / len(path),
                   "requirement_key_f1": sum(f1s) / len(f1s) if f1s else 0.0,
                   "quantity_exact": q_exact / q_total if q_total else 0.0},
        "plan": plan_info,
        "usage": dict(getattr(llm, "usage", {})),
        "seconds": round(time.time() - t0, 1),
        "library": lib.to_dict(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.parent / (out.stem + "_llm_cache")
    llm = LLMClient(cfg.llm, cache)
    res = benchmark(llm, resolve_path(cfg.run.rulebook).read_text(), cfg.run.goal_key,
                    int(cfg.skills.codegen_attempts))
    res["model"] = cfg.llm.model
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("library", "skills")}, indent=2))


if __name__ == "__main__":
    main()
