# SCALAR implementation status (handoff)

Last updated: 2026-11-29. **The done / left-to-do checklist is the Progress section of [SCALAR_PLAN.md](SCALAR_PLAN.md)**; keep it updated. This file holds setup steps, a map of the code, and implementation notes.

## Setup (laptop)
```bash
cd SCALAR
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q -m "not slow"     # 82 fast tests, ~2 min on CPU
python -m pytest -q                    # all 87, incl. M1 / M4 / walking skeleton / staged handoff / survival (~9 min CPU)
```
OSCAR: see [slurm/README.md](slurm/README.md).

## Running
```bash
python -m scalar.loop [--config FILE] run.dir=runs/x [overrides...]   # main loop (resumable)
python -m scalar.loop run.dir=runs/oracle run.library=oracle            # oracle skills, no LLM
python -m scalar.eval --run runs/x                                      # evaluation -> runs/x/eval_*.json
python -m scalar.tools.benchmark_throughput --num-envs 512 1024
python -m scalar.tools.archive_run runs/x <name> --note "..."           # copy a finished run into results/<name>/ for the paper
python -m scalar.tools.llm_benchmark --out bench.json llm.model=... llm.base_url=...
```

## Code map
| Area | Files | Tests |
|---|---|---|
| Abstract state z + LLM interface spec | `scalar/env/abstract_state.py`, `scalar/env/interface_spec.md` | `tests/test_abstract_state.py` |
| Skill spec, safe exprs, library, sandboxed codegen, validation, oracle | `scalar/skills/*.py` | `tests/test_skills.py` |
| Planner | `scalar/planner/planner.py` | `tests/test_planner.py` |
| Network, executor (frontier, optimistic resets), PPO, stage trainer | `scalar/rl/*.py` | `tests/test_rl.py` |
| LLM client, prompts, stages | `scalar/llm/client.py`, `scalar/llm/prompts/*.md`, `scalar/llm/stages.py` | `tests/test_llm.py` |
| Trajectory collection/summaries, spec revision | `scalar/analysis/*.py` | `tests/test_analysis.py` (incl. M4) |
| Main loop (state machine) | `scalar/loop.py` | `tests/test_loop.py` (incl. walking skeleton, staged handoff) |
| Evaluation | `scalar/eval.py` | in `tests/test_loop.py` |
| Benchmarks, result archiving | `scalar/tools/*.py` | `tests/test_llm.py` (LLM benchmark), `tests/test_loop.py` (archive) |
| Archived results for the paper | `results/` (index in `results/README.md`) | |
| OSCAR scripts | `slurm/*` | syntax + local dry run only |
| Shared test helper: oracle-answering fake LLM | `tests/helpers.py` | |

## What's verified, and what isn't
- **Verified on CPU:** every component; M1, M2, M4; the full loop end to end with a **scripted** LLM (including interrupt/resume, proposals for planning gaps, and the staged-mode handoff).
- **Not yet verified:** anything on OSCAR (GPU throughput, vLLM serving, Slurm chaining), and any **real** LLM's output quality. Prompts were written from the paper's Appendix E and have only been exercised with scripted responses.

## Design decisions made during implementation
- Generated code signature: `task_is_done(prev, curr, start, n)` / `task_reward(prev, curr, start, n)`. `start` = z when the skill began (replaces the paper's diffs).
- A requirement key may be any valid interface name, even one no skill provides yet. The planner reports the gap and `propose_skill` fills it (exercised in `test_plan_gap_triggers_proposal`).
- The planner gets durable requirements first, then the tools needed to collect consumables, then tops up consumables. This yields the optimal oracle plan (5 wood, 3 stone).
- Tools are binary: gain `lambda n: 1`; done means "≥ 1 more than at start".
- Each training stage evaluates only the heads of skills in the current plan prefix. `head_width=256` (the paper doesn't give it); the trunk is 512 as in the paper.
- Per-skill timeout (`training.skill_timeout`, 1000 steps) ends stuck attempts. Graduation threshold 0.3 (the paper gives both 30% and 80%); the goal skill uses 0.9.
- **Found by M4:** when a nearby-block requirement isn't met at the skill's start (the table placed earlier is far away), the policy learns to place a new table *inside* the crafting skill, spending extra wood. Whole-segment before/after diffs then overstate consumption. The success-analysis prompt now attributes consumption only to the step that produced the gain. A possible further improvement: an `ephemeral_policy: per_use` planner option that re-places stations right before each consumer.
- Staged mode: the RL job writes trajectory summaries to `<run>/analysis/*.txt` before the LLM call, so the LLM job (JAX on CPU, GPU used by vLLM) never needs to collect trajectories.
- **Survival (not in the paper).** In Craftax-Classic, while awake, drink drops 1 point every ~21 steps (empty after ~190), food every ~26 (~235), energy every ~31 (~280). Eating a cow gives +6 food, drinking +1, and sleep gives +1 energy per ~11 steps but blocks all actions until energy is full. The diamond chain is far longer than that, so:
  - survival skills = library skills with an `intrinsic` gain for each key in `survival.keys` (chosen by the LLM, not hard-coded);
  - they are trained first (`survival.train_first`) in single-step stages whose fresh worlds start with that intrinsic at 1..`survival.low`, so the skill can succeed and graduation can be measured. n is set from the deficit (`refill_to - level`) through the skill's own gain expression;
  - in every later stage (and in eval), graduated survival skills **interrupt** the running skill when its intrinsic is ≤ `survival.low`, run until refilled to `survival.refill_to` or `survival.timeout`, and then the paused skill resumes with its `start` state and step counter intact. A timeout triggers `survival.cooldown` so the agent can't thrash;
  - the paused skill's GAE segment is cut at the interrupt (a small bias; bootstrapping across interrupts is a possible refinement);
  - trajectory summaries mark interrupt steps, so the LLM doesn't attribute e.g. "drink +5" to crafting;
  - a missing survival skill is proposed (`survival.propose_missing`); an unlearnable one is **abandoned** (the run continues without that interrupt).
  - Known limits: sleeping in the open is dangerous (zombies wake the player), and health has no dedicated skill (it regenerates when the other three are non-zero).
- On OSCAR, SCALAR uses its own venv (JAX 0.10) instead of the team container (JAX 0.4.33 for DreamerV3), plus vLLM's official container.
