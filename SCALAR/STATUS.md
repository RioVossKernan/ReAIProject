# SCALAR implementation status (handoff)

Last updated: 2026-11-12. **The done / left-to-do checklist is the Progress section of [SCALAR_PLAN.md](SCALAR_PLAN.md)**; keep it updated. This file holds setup steps, details of what was built, and implementation notes for the next steps.

## Setup
```bash
cd SCALAR
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt          # on OSCAR also: pip install -U "jax[cuda12]"
python -m pytest -q -m "not slow"           # 50 fast tests, ~1 min on CPU
python -m pytest -q                          # + M1 learning test (~1.5 min CPU)
```

## Done and tested
| Area | Files | Tests |
|---|---|---|
| Abstract state z + LLM interface spec | `scalar/env/abstract_state.py`, `scalar/env/interface_spec.md` | `tests/test_abstract_state.py` (vs raw state, brute force, save/restore) |
| Skill spec, safe `lambda n:` eval, library (stable ids, versions) | `scalar/skills/{spec,exprs,library}.py` | `tests/test_skills.py` |
| Sandboxed codegen + validation gate | `scalar/skills/{codegen,validate}.py` | broken-code suite in `tests/test_skills.py` |
| Oracle library (true Craftax recipes; tests/baselines only) | `scalar/skills/oracle.py` | |
| Count-aware planner, feasibility/novelty | `scalar/planner/planner.py` | `tests/test_planner.py` (golden diamond plan) |
| Multi-head network, executor (skill chain, optimistic resets, frontier checkpointing), PPO, stage trainer | `scalar/rl/*.py` | `tests/test_rl.py` |
| Config (YAML + `key=value` overrides) | `configs/default.yaml`, `scalar/config.py` | |
| Stand-in rulebook | `rulebooks/crafter_paper.md` | |

**Milestones reached (on laptop CPU):**
- **M1:** oracle `collect_wood` reaches 91% success in about 86k frames (~3k fps).
- **M2:** oracle chain `collect_wood(2) → place_table → collect_wood(1) → make_wood_pickaxe` graduates every stage (threshold 0.6, < 200k frames per stage).
- Random agents die after a median of about 154 steps in raw Craftax (zombies). This is the environment, not a bug.

## Written but NOT yet tested
- `scalar/llm/client.py`: OpenAI-compatible client, disk cache, `FakeLLM`, `extract_json`, `ask_json` (retries with the error fed back).
- `scalar/llm/stages.py`: extract / prereqs / reward design+code / analyze_success / analyze_failure / propose_skill.
- `scalar/llm/prompts/*.md`: prompt templates (`{{NAME}}` placeholders).
- `scalar/analysis/trajectories.py`: `collect_segments` + `summarize`.
  - Known inefficiency: each step runs the transition twice (`_transition` for the record, then `ex.step`). Refactor so `Executor.step` also returns the post-transition z.

## Next steps (in order)
1. **Tests for the LLM layer** with `FakeLLM`: `extract_json` edge cases; `ask_json` retry path; each stage parses and validates; reward-code generation recovers after a broken first answer.
2. **Test trajectory analysis**: train M2, collect segments, check the summaries. **Fault injection (M4):** corrupt the oracle (e.g. `make_iron_pickaxe` needs 5 iron) with a FakeLLM that answers from the summaries, and check the corrected spec is applied.
3. **`scalar/loop.py`**: resumable state machine `EXTRACT → PREREQS → REWARDS → PLAN → TRAIN(skill) → ANALYZE → …` with `runs/<id>/state.json`, library versions, flax-serialized params and optimizer checkpoints, an `events.jsonl` log, and `--stop-on-llm-cache-miss` (exit code 3) for staged mode. Logic is in plan §1/§5 Phase 5:
   - curriculum: the first non-graduated skill in `plan(lib, goal_key)`, trained with `plan.prefix_until(skill)`;
   - first success and not verified → `analyze_success`. If `spec_signature()` changed: save library v+1, `networks.reset_head` + `ppo.reset_head_opt_state`, retrain. Regenerate reward code only if the gain changed;
   - budget exhausted without graduation → `analyze_failure`; cap at `max_revisions_per_skill`;
   - `PlanError.missing_key` → `propose_skill` → prereqs → reward code;
   - `run.library=oracle` skips the LLM (milestones M2/M5).
4. **`scalar/eval.py`**: diamond success over 256 fresh episodes (no frontier), per-achievement rates, videos.
5. **OSCAR**: `slurm/colocated.sbatch` (vLLM on GPU 0, training on GPU 1; `--constraint=a5000|geforce3090`), `slurm/serve_llm.sh`, throughput benchmark script (plan Phase 1). Choose the open model by validation pass rate (plan Phase 2). Record it in `docs/llm_selection.md`.
6. Milestones M3 (walking skeleton: goal `wood_pickaxe` from the rulebook with the real LLM) → M5 (oracle diamond on OSCAR) → M6 (full run), then ablations.

## Design decisions made during implementation
- Generated code signature: `task_is_done(prev, curr, start, n)` / `task_reward(prev, curr, start, n)`. `start` = z when the skill began (replaces the paper's diffs).
- A requirement key may be any valid interface name, even one no skill provides yet. The planner reports the gap, and `propose_skill` fills it.
- The planner gets durable requirements first, then the tools needed to collect consumables, then tops up consumables. This yields the optimal oracle plan (5 wood, 3 stone).
- Tools are binary: gain `lambda n: 1`, and done means "≥ 1 more than at start".
- Each training stage evaluates only the heads of skills in the current plan prefix (slots). `head_width=256` (the paper doesn't give it); the trunk is 512 as in the paper.
- Per-skill timeout (`training.skill_timeout`, default 1000 steps) ends stuck attempts.
- Graduation threshold 0.3 (the paper gives both 30% and 80%); the goal skill uses 0.9.
