# SCALAR results

Results we may cite in the final paper. Each folder is one finished run, archived from OSCAR with:

```bash
cd ~/ReAIProject/SCALAR
~/reai/scalar-venv/bin/python -m scalar.tools.archive_run <run_dir> <name> --note "<one line: what this run tests>"
```

Each folder holds:
- `summary.md`: eval table with 95% Wilson intervals, per-step completion, and per-skill training stages
- `provenance.json`: source run dir, git commit(s), Slurm job IDs, archive time, and the list of copied files
- the raw files: `config.json`, `overrides.txt`, `state.json`, `eval_*.json`, `logs/events.jsonl`, `logs/metrics.jsonl[.gz]`, `library/latest.json`, `slurm/*.out`

Checkpoints and `llm_cache/` are never copied; they stay in the run dir on OSCAR scratch. Scratch is purged after 30 days without access, so archive a run soon after it finishes.

## Reporting conventions
- Evaluation: `python -m scalar.eval --run <dir>`, 256 episodes, seed 123, sampled (non-greedy) actions unless the row says otherwise.
- Goal success counts an episode as successful when the final plan step (the goal skill) completes.
- Intervals are 95% Wilson intervals over evaluation episodes. They do not cover variation across training seeds; a claim about a method needs several training seeds (experiment matrix, `SCALAR_PLAN.md`).

## Index

| Folder | Milestone | Setup | Goal success (95% CI) | Deaths | Frames | Wall time | Commit |
|---|---|---|---|---|---|---|---|
| `m5_oracle_diamond` | M5 | Hand-written oracle skills, no LLM, goal diamond, 1 GPU (`gpu` partition) | 70.3% (64.4–75.6) | 30.5% | 144.0M (131M of them on `collect_diamond`) | 37 min training + 41 s eval | `1d222e4` |
| `m3_skeleton5` | M3 | Claude Sonnet 5.5 (`configs/anthropic.yaml`), Crafter rulebook, goal wood_pickaxe, 1 GPU | 84.8% (79.9–88.7) | 15.2% | 4.2M | 17 min (49 LLM calls, 48 from cache) + 42 s eval | `3de33f8` (training), `1d8d196` (eval) |
| `m6_run1_stuck` | M6 (failed) | Claude Sonnet 5.5, Crafter rulebook, goal diamond, 1 GPU | 0.0% (0.0–1.5) | 100% | 415.8M | 2 h 40 min (17 LLM calls, 75 from cache), stuck | `353757c`, eval `0df0d78` |
| `m6_run2_stuck` | M6 (failed) | Same as run 1 | no eval (stuck) | n/a | 1.40B | 8 h 10 min (70 LLM calls, 26 from cache), stuck | `3770418` |
| `m6_run3_eval0` | M6 (failed) | Same as run 1 | 0.0% (0.0–1.5) | 100% | 369.1M | 1 h 37 min (12 LLM calls, 75 from cache) + eval | `acead32` |
