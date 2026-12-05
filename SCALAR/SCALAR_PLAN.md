# SCALAR on Craftax-Classic: Implementation Plan

## Goal

Train an agent to **collect a diamond** in Craftax-Classic, the JAX reimplementation of Crafter. We reimplement SCALAR (Zabounidis et al., [arXiv 2603.09036](https://arxiv.org/abs/2603.09036)), with one change: the only game knowledge the LLM receives is a **text rulebook we supply**.

The full project pipeline:

```
world model ──► gameplay clips ──► VLM ──► text rulebook ──► [ SCALAR ] ──► trained agent
                                                         ▲
                     this plan covers only this part ────┘
```

Until the VLM rulebook exists, the stand-in rulebook is text from the **Crafter paper and README**. That text describes the achievements and the tech tree, but it leaves out most recipe quantities. That's useful: the VLM rulebook will be incomplete and noisy in similar ways, so SCALAR's self-correction (trajectory analysis) gets a real test from day one.

No official SCALAR code is released, so everything below is reconstructed from the paper: its algorithm boxes and the Appendix D/E details.

---

## Progress

*Last updated 2026-11-29. Legend: [x] done and tested · [~] written, not yet run where it matters (OSCAR) · [ ] not started. Setup commands and implementation notes are in [STATUS.md](STATUS.md); OSCAR usage in [slurm/README.md](slurm/README.md).*

**Phase 0: Scaffolding**
- [x] Self-contained `SCALAR/` folder: `.venv`, pinned `requirements.txt`, `pytest.ini`, `.gitignore`
- [x] `configs/default.yaml` + `scalar/config.py` (YAML with `key=value` overrides)
- [x] Stand-in rulebook `rulebooks/crafter_paper.md` (no recipe quantities)
- [~] OSCAR scripts in `slurm/`: setup (venv + vLLM container + weights), `submit.sh` with modes `run`/`rl`/`llm`/`bench`/`llmbench`/`eval`, walltime checkpoint + self-resubmission, staged chaining. Syntax-checked and dry-run locally only.
- [x] First OSCAR run: `setup_oscar.sh` (venv, vLLM image, Qwen3-14B-AWQ weights) and GPU check (`bench`) succeeded on 2026-12-01

**Phase 1: Environment, abstract state, throughput**
- [x] `AbstractState` from Craftax `EnvState` (`scalar/env/abstract_state.py`), tested against raw state and brute force
- [x] `interface_spec.md` given to the LLM (a test keeps it in sync with the code)
- [x] Frontier save/restore primitive (bit-exact test)
- [x] Throughput benchmark tool (`scalar/tools/benchmark_throughput.py`; CPU: ~1.1k fps with 9 active heads)
- [x] Measured on OSCAR (2026-12-01, RTX A5500, 9 active heads): 512 envs 22.8k fps (8.2e7 frames/h), **1024 envs 38.8k fps (1.4e8/h)**, 2048 envs 62.9k fps (2.3e8/h). At 1024 envs the paper's 1e8 frames/skill is ~43 min/skill, so full diamond runs can use the paper's budget.

**Phase 2: LLM stages and skill library**
- [x] Skill schema, safe `lambda n:` evaluation, versioned library with stable ids
- [x] Sandboxed codegen + validation gate (oracle code passes; a suite of broken snippets is rejected)
- [x] LLM client: vLLM/OpenAI-compatible, disk cache, staged-mode cache-miss exit, `FakeLLM`, JSON extraction, retry with error feedback
- [x] Prompts and stages: extract, prereqs, reward design+code, analyze success/failure, propose skill. Tested with scripted LLMs, including a full rulebook → library → plan run that reproduces the oracle plan.
- [x] Model-selection benchmark (`scalar/tools/llm_benchmark.py`): codegen pass rates, agreement with the oracle, plan success
- [x] Model chosen: **`Qwen/Qwen3-14B-AWQ`** (official 4-bit, ~10 GB, fits one 24 GB GPU). Reasons, alternatives and settings are in [docs/llm_selection.md](docs/llm_selection.md). The client passes the card's sampling settings with a fixed seed, caps `max_tokens` to the 32k context, strips (even unclosed) `<think>` blocks, and tells the model when an answer was truncated.
- [x] **Switched to the Claude API (2026-12-03):** `claude-sonnet-5-5` via `configs/anthropic.yaml` and `submit.sh api` (1 GPU, no vLLM). Why: OSCAR run 3, where Qwen3-14B could not fix its reward code from validator feedback; see [docs/llm_selection.md](docs/llm_selection.md).
- [ ] (Optional, vLLM path only) Run `submit.sh llmbench` with it on OSCAR and record the results in `docs/llm_selection.md`. Optionally compare `Qwen3.8-27B-FP8` on a 48 GB card.

**Phase 3: Planner and oracle library**
- [x] Oracle library with the true Craftax recipes (tests and baselines only)
- [x] Count-aware planner: golden diamond plan, cycle and missing-provider errors, capacity check, feasibility and novelty

**Phase 4: RL core**
- [x] Shared-trunk, per-skill-head network; head reset, including its optimizer moments
- [x] Skill-chain executor: skill switching, per-skill timeout, optimistic resets, frontier checkpointing
- [x] PPO (GAE, clipping, linear LR annealing) and stage trainer with graduation logic

**Phase 5: Full loop and trajectory analysis**
- [x] Trajectory collection and summaries (`scalar/analysis/trajectories.py`), single transition per step
- [x] Applying revised specs (`scalar/analysis/revise.py`): diff, version bump, head reset, reward-code regeneration when the gain changes
- [x] `scalar/loop.py`: resumable state machine, checkpoints, `events.jsonl`/`metrics.jsonl`, SIGTERM/USR1 checkpoint-and-exit, staged mode (cache-miss exit 3, `--stop-before`, trajectory summaries cached on disk for the LLM job)
- [x] Failure analysis branch, revision cap, `propose_skill` on planning gaps, STUCK state with reason
- [x] **Survival** (our addition; the paper doesn't describe it): skills that restore food/drink/energy (from the library's intrinsic gains) are trained first, with that intrinsic lowered at reset. They then interrupt any skill when the intrinsic drops to `survival.low` and run until it's refilled, after which the paused skill resumes. Missing survival skills are proposed; unlearnable ones are abandoned instead of making the run stuck. On CPU: the drink skill learns, and with interrupts thirsty agents spend 11% of steps at zero drink instead of 60%.

**Phase 6: Evaluation and experiments**
- [x] `scalar/eval.py`: goal success over N fresh episodes (no frontier), per-step completion, per-achievement rates, Crafter score
- [ ] Videos of evaluation episodes
- [ ] Experiment matrix (baseline PPO, oracle, rulebook, ablations) with seeds

**Milestones (§8)**
- [x] **M1:** oracle `collect_wood` learned on CPU (91% success in about 86k frames)
- [x] **M2:** oracle chain to `wood_pickaxe`, all stages graduated on CPU
- [x] **M3:** walking skeleton passes end to end **with a scripted LLM** (rulebook → train → analysis → graduated → eval, with interrupt and resume). With the real LLM on OSCAR: runs 1–3 (Qwen3-14B) got stuck on wood_pickaxe. Run 4 (Claude Sonnet 5.5) graduated the 3 survival skills, collect_wood and place_table (trajectory analysis corrected the table to 2 wood), then stalled: collect_wood's code required a newly unlocked achievement, so its second use in the plan never finished. Fixed (prompt, a repeat-execution validation check, stall detection that revalidates earlier skills). **Run 5 (Claude Sonnet 5.5) reached wood_pickaxe**: every stage graduated in 4.2M frames and 17 min; eval 84.8% goal success (95% CI 79.9–88.7%), all failures deaths. Trajectory analysis made three corrections: sleep needs no stone, the table costs 2 wood, the pickaxe costs 1 wood. Bug found: the repeat check rejected correct code for place_table/furnace/stone/plant, because 'placed' gains were never put into the synthetic test states. place_table came back through a gap proposal; the others were dropped. Fixed (the synthetic states now include placed blocks and used-up materials).
- [x] **M4:** fault injection (5 wood instead of 1) corrected by trajectory analysis. This also showed the policy compensating for a missing table by placing one inside the skill; the success prompt now attributes consumption only to the step that produced the gain.
- [x] **M5:** oracle diamond on OSCAR (`submit.sh rl -- run.library=oracle`): eval over 256 episodes (seed 123, sampled actions) gives 70.3% diamond success, 30.5% deaths, 0 timeouts, mean episode length 204, Crafter score 21.4; archived in `results/m5_oracle_diamond/`. Every failed episode was a death; the biggest drops are at make_iron_pickaxe (89% → 79%) and collect_diamond (→ 70%).
- [ ] **M6:** full diamond run from the rulebook — run 1 (m6_diamond, Claude Sonnet 5.5): every skill through make_iron_pickaxe graduated in 85M frames. Failure analysis of make_iron_pickaxe found the missing stone and the 1-each amounts. collect_diamond reached only 3.6% after 330M frames (oracle: 90% in 131M), with only 0.4% of frames spent on the diamond step (oracle: 42%). The run then got stuck: the failure analysis had 0 trajectories, because collection started in fresh worlds and none finished the 13-step prefix within 2000 steps. Fixed: training's frontier states are saved and collection starts from them. Eval of run 1 (with new death-cause reporting): 0% goal, 100% deaths. Steps 0–4 completed in 100% of episodes, place_furnace in 30%. 70% of deaths happened at place_furnace, 59% were starvation, and 92% came during a survival interrupt. The oracle: 81% zombie, late in the chain. Cause: Claude's shaping paid for states (near the table, near/facing water, facing iron, a visible diamond, holding stone), so staying put was worth about as much as finishing. Fixed: the prompts require shaping to be a prev/curr difference, and validation rejects reward code that pays on a step where nothing changed (awake states only: a sleeping agent can't act). Run 2 (8.2 h, 1.40B frames): every skill graduated, and **collect_diamond reached 75% training success** after its first 330M frames. The loop then sent it to failure analysis anyway: `failure_success_threshold` (paper E.5: analyze only below 2%) was in the config but never read. Claude's three revisions added food/drink/energy/health requirements, which the planner ignores, plus stone and an iron sword. Each revision also reset the trained head: 75% → 17% → 0% → 1%, then stuck. Fixed: at the end of a budget, a skill at or above 2% graduates (`graduated_below_threshold` event) and only skills below 2% go to failure analysis. Revisions that change only requirements keep the policy head. Changes to intrinsic requirements are ignored (`revision_ignored` event). Run 3 (1 h 37 min, 369M frames): every skill graduated and collect_diamond ended its budget at 65.8% (`graduated_below_threshold`), but the **eval reached 0% (100% deaths)**. Every eval episode placed a furnace (achievement 100%), yet only 35% completed the place_furnace step: Claude's task_is_done required stone to have dropped since `start`, so an agent that mined one more stone before placing the furnace never finished the step and stayed there until hunger, thirst or zombies killed it (89% of deaths during survival interrupts, 65% at place_furnace). Training hid it: the success rate is dominated by frontier restores, and only ~0.1% of fresh-world episodes reached the diamond step (oracle: 5–9%). Survival skills trained about as well as the oracle's (31–46% vs 39–40%). Fixed: validation requires a material-consuming skill to be done also when the agent collected more of the material first (detour check); the reward-code prompt says so; train_end reports `fresh_reach` and a `fresh_chain_weak` event warns below 1%; the eval reports `stalled_with_achievement`. Next: M6 run 4.

**Next up (all on OSCAR):** M6 (goal diamond with Claude) → experiment matrix and ablations.

---

## 1. How SCALAR works

| Step | What happens | Who does it |
|---|---|---|
| 1. Skill extraction | Rulebook → list of skills, each with a name, description and `gain` | LLM |
| 2. Prerequisite inference | For each skill: `requirements`, `consumption` and `ephemeral` | LLM |
| 3. Reward code | For each skill: JAX functions `is_done(...)` and `reward(...)` | LLM |
| 4. Planning | Backward chaining over skills, with resource counts, to the goal | Symbolic planner (ours) |
| 5. Skill training | PPO with a shared trunk and one actor-critic head per skill. Prerequisite skills run first in each episode | RL |
| 6. Trajectory analysis | On a skill's first success, send about 10 successful trajectories to the LLM, which corrects requirements and consumption. If success stays under 2%, the LLM adds missing prerequisites instead | LLM |
| 7. Frontier checkpointing | Save the env state when the target skill's preconditions first hold. On termination, reset there with probability p=0.9 | RL infra |

The main loop (the paper's Algorithms 1 and 2):

```
skills = extract(rulebook); infer_prereqs(skills); gen_reward_code(skills)
while goal skill not graduated:
    plan = planner.plan(goal)                    # ordered skills, with counts
    s = first skill in plan that is not graduated
    train(s, prereq_chain=plan[:index(s)])       # until it graduates or the budget runs out
    if first success and not s.verified:
        s' = trajectory_analysis(s, successful_trajectories)
        if s' != s: replace s, reset head s, retrain
        s.verified = True
    if budget exhausted (or success < 2%):
        s' = failure_analysis(s, failed_trajectories)   # adds missing prereqs
```

---

## 2. Decisions so far

| Topic | Decision | Notes |
|---|---|---|
| Environment | **Craftax-Classic** (`craftax` pip package), symbolic observations | Same rules as Crafter, runs on GPU. The original `crafter` stays in the repo as an optional final eval |
| Goal | **Collect Diamond** only | Matches the paper's headline result. All-achievement mode is out of scope |
| Rulebook | **Text**. Stand-in: Crafter paper and README | Stored in `scalar/rulebooks/`. The VLM rulebook will drop in later |
| LLM | **Open-weight model served on OSCAR** with vLLM (OpenAI-compatible API) | 24 GB GPUs. See §3 |
| Compute | OSCAR **`gpu` partition** (24 GB cards: A5000, RTX 3090, Quadro RTX, TITAN RTX) | No `gpu-he`, so budgets are cut from the paper's |
| RL | PPO, written in JAX with flax and optax, in the PureJaxRL style | The paper used PPO. We follow its hyperparameters, with budgets scaled down |

### What the LLM may see

To keep the comparison between rulebooks fair, the LLM receives **only**:
1. the rulebook text;
2. an **interface spec**: the names of the inventory fields, block types, achievements and intrinsics it can reference in code. The paper gave this too. It is an API, not game knowledge;
3. its own earlier outputs (the skill library) and trajectory summaries from our own RL runs.

The true recipes from the Craftax source are **never put in a prompt**. They are used only by tests and by an "oracle" skill library for debugging (§5, Phase 3).

---

## 3. OSCAR setup

**GPUs.** The `gpu` partition's cards all have 24 GB. Prefer Ampere cards (`--constraint=a5000` or `geforce3090`) for bf16 and faster JAX. Turing cards (`quadrortx`, `titanrtx`) also work. Check the exact `--constraint` and `--gres` syntax with `sinfo` or CCV support. Walltime limits aren't published, so **every job must be resumable** (§4, `loop.py`).

**Two environments.** vLLM and JAX have conflicting CUDA and pip dependencies, so use two separate virtualenvs:
- `envs/rl`: `jax[cuda12]`, `flax`, `optax`, `craftax`, `pyyaml`, `orjson`
- `envs/llm`: `vllm`, `openai` (client)

**Serving the LLM.** The model must write correct, branch-free JAX code, so a strong coding model matters more than a general chat model. Choose a ~30B coder or reasoning model quantized to fit one or two 24 GB GPUs (AWQ or GPTQ int4, or FP8 split across 2 cards with `--tensor-parallel-size 2`). Shortlist current models during Phase 2 and pick by **measured pass rate on our reward-code validation suite** (§5, Phase 2). The model name goes in config, never in code. Use temperature 0 and cache every response by (prompt hash, model) so runs replay exactly.

**Job layout.** The LLM is only called between training stages, roughly 50–150 times per run (the paper used about 1.4M input tokens in total). There are two modes, chosen in config:
- **Co-located (default):** one Slurm job with 2–3 GPUs. vLLM runs on GPU 0 (or 0–1) and JAX training on the last GPU. Simple, but the LLM GPU sits idle most of the time.
- **Staged:** the loop runs as a state machine. LLM stages run in a short vLLM job and RL stages in a longer JAX job, handing off through the run directory. This uses fewer GPU-hours and fits walltime limits better. Implement it once co-located mode works.

**Budget (measured 2026-12-01 on an RTX A5500).** With 9 active skill heads: 1024 envs (the paper's setting) run at 38.8k frames/s = 1.4e8 frames/hour; 2048 envs reach 2.3e8/hour. (The paper reports about 1e9/hour on an H100.)
- skeleton / first runs: the default 3e7 frames per skill (~13 min at 1024 envs) with early stop at graduation;
- full diamond runs: the paper's 1e8 frames per skill (~43 min each), set with `training.frames_per_skill=1e8` once the skeleton run has shown the loop works;
- expect about 12–18 skills on the diamond path including survival skills and retrains, so **roughly 8–12 GPU-hours per full run** in the worst case (every skill using its whole budget), plus the LLM GPU in co-located mode.

---

## 4. Code layout

New top-level package. `World_Model/` is not touched.

```
scalar/
  config/
    default.yaml              # all hyperparameters, thresholds and the model name
    oscar/                    # Slurm templates: colocated.sbatch, llm_stage.sbatch, rl_stage.sbatch
  rulebooks/
    crafter_paper.md          # stand-in rulebook (from the Crafter paper and README)
    README.md                 # rulebook format notes; how the VLM rulebook plugs in
  env/
    interface_spec.md         # inventory, blocks, achievements, intrinsics given to the LLM
    abstract_state.py         # AbstractState pytree built from the Craftax EnvState
    wrappers.py               # symbolic obs, skill reward and termination, frontier reset
  llm/
    client.py                 # OpenAI-compatible client; temp 0; disk cache; retries; JSON repair
    prompts/                  # extract.md, prereqs.md, reward_design.md, reward_code.md,
                              # traj_success.md, traj_failure.md
  skills/
    spec.py                   # Skill dataclass, JSON schema, (de)serialization
    codegen.py                # turns LLM code strings into jittable functions in a restricted namespace
    validate.py               # static checks and rollout smoke tests for generated code
    library.py                # SkillLibrary: versioned on disk, with spec history
    oracle.py                 # hand-written true skills, for tests and debugging only
  planner/
    planner.py                # count-aware backward chaining; feasibility and novelty checks
  rl/
    networks.py               # shared trunk and per-skill heads (selected by skill id)
    ppo.py                    # jitted PPO update (GAE, clipping, minibatches)
    executor.py               # runs the prerequisite chain, then the target skill, in vectorized envs
    frontier.py               # frontier state buffer and probabilistic resets
    rollout_log.py            # records abstract-state trajectories for analysis
  analysis/
    summarize.py              # trajectory → compact text (action counts; inventory, vital and achievement changes)
    revise.py                 # applies the LLM's corrected spec; diffs against the old one
  loop.py                     # resumable main loop (state machine over stages)
  eval.py                     # diamond success rate, per-achievement rates, video export
  tests/
runs/<run_id>/               # created at runtime (gitignored)
  state.json                  # loop state: current stage, current skill, counters
  library/v{k}.json           # skill library, one version per revision
  llm_cache/                  # prompt hash → response
  ckpt/                       # network params and optimizer state
  logs/metrics.jsonl
```

---

## 5. Phases

Each phase ends with a concrete check. Phases 2 and 4 can run in parallel once Phase 1 is done.

### Phase 0: Scaffolding (½ day)
- Create the `scalar/` package, `config/default.yaml`, the two env requirement files, the Slurm templates, and add `runs/` to `.gitignore`.
- Write `rulebooks/crafter_paper.md`: the paper's environment description (world, resources, achievements, tech-tree text) plus the README's action and achievement lists. Keep only what those sources state. Don't add recipe quantities they leave out.
- **Check:** `python -c "import craftax, jax; print(jax.devices())"` shows a GPU on an OSCAR interactive node (`interact -q gpu -g 1`).

### Phase 1: Environment, abstract state, throughput (1–2 days)
- `AbstractState`: inventory (wood, stone, coal, iron, diamond, sapling; tool flags), the 22 achievements, intrinsics (health, food, drink, energy), and for each block type the offsets of the K nearest instances. Everything is computed from Craftax's `EnvState` inside `jit`.
- `interface_spec.md`: a description of the fields above, which is what the LLM writes code against.
- Wrapper API: `reward_fn(z, z_next) -> float` and `done_fn(z, z_next, achievements, n) -> bool`, applied per skill inside the vectorized step.
- Frontier checkpointing primitive: Craftax state is a pytree, so "save" is a `jnp.where` select into a buffer and "restore" is a select back. No serialization needed.
- **Benchmark:** frames per second for random actions and for a PPO-sized forward pass at 512, 1024 and 2048 envs, on an A5000 and on a Quadro RTX. Update the budget numbers in §3.
- **Check:** unit tests show AbstractState matches the raw env state across 10k random steps, and a save/restore round-trip is bit-exact.

### Phase 2: LLM stages and the skill library (3–4 days)
- Skill schema, following the paper's Appendix E.2:
  ```json
  {
    "skill_name": "make_stone_pickaxe",
    "description": "Craft a stone pickaxe at a crafting table.",
    "requirements": {"wood": "lambda n: 1*n", "stone": "lambda n: 1*n", "wood_pickaxe": "lambda n: 1"},
    "consumption":  {"wood": "lambda n: 1*n", "stone": "lambda n: 1*n"},
    "gain": {"stone_pickaxe": {"type": "inventory", "expression": "lambda n: 1"}},
    "ephemeral_requirements": ["place_table"],
    "ephemeral": false
  }
  ```
  *(The values above show the format only. They are not claimed to be the true recipe.)*
- Prompts, adapted from Appendix E. Each one returns strict JSON and is checked against the schema, with one retry that includes the validation error:
  1. **extract**: rulebook + interface spec → skills with `gain` only (no prerequisites yet).
  2. **prereqs**: one skill + rulebook + the other skills' gains → `requirements` (a superset of consumption; direct prerequisites only; tools never consumed) and `ephemeral`.
  3. **reward_design** → sparse term + dense shaping term (coefficient ≤ 0.01).
  4. **reward_code** → JAX source for `is_done` and `reward`. Rules: no Python `if` on traced values (use `jnp.where`), no state kept between calls, and only the interface-spec fields. Combined reward = `sparse + (sparse == 0) * dense`.
- `codegen.py`: `exec` the generated code into a namespace containing only `jnp` and the interface types, then `jax.jit` it.
- `validate.py` (the gate before any RL):
  - it parses, jits, and returns the right shapes and dtypes;
  - over 10k random-policy steps: no NaN or Inf, `is_done` is not constantly true, and the reward stays within bounds;
  - **sanity check against scripted states**: e.g. for `collect_wood`, a state where wood went up must give `is_done = True`.
  - On failure, regenerate up to N times, including the error message in the prompt.
- **Model selection:** run Phase 2 end to end with 2–3 candidate open models. Choose by validation pass rate and by how many generated skills match `oracle.py`. Record the results in `docs/llm_selection.md`.
- **Check:** with the stand-in rulebook, the chosen model produces a library whose reward code passes validation for every skill on the diamond path.

### Phase 3: Planner and oracle library (2 days, can overlap Phase 2)
- `oracle.py`: hand-written true skills (correct quantities, from the Craftax source) with matching reward code. Used **only** for tests, for debugging RL, and as an upper-bound baseline.
- Planner:
  - a dependency graph from `gain` keys to the skills that provide them;
  - count-aware backward chaining from `collect_diamond`: add up consumption over the chain (e.g. wood used for the table, then for the pickaxe), expand ephemeral requirements once per placement, and skip tools already owned;
  - output: an ordered list of `(skill, repetitions n)`;
  - **feasibility**: every requirement can be traced back to skills with no requirements (breadth-first search). **Novelty**: a newly proposed skill's gain isn't already provided by a validated skill;
  - handle cycles and unsatisfiable requirements with a clear error, which routes to failure analysis.
- **Check:** on the oracle library, `plan("collect_diamond")` gives the correct ordered chain and counts (golden test). On an LLM-generated library it produces some chain, or a readable error.

### Phase 4: RL core (4–6 days, can overlap Phase 2)
- Network: an MLP trunk (first 512-unit layer shared across skills) plus 3-layer actor-critic heads for each skill. All heads are computed in one batched call and indexed by the active skill id, so the code stays jittable. Up to `max_skills` heads are pre-allocated.
- Executor: each env tracks `(active_skill, plan_position, executions_count)`. When the active skill's `is_done` fires, the env moves to the next skill in the chain. The episode ends when the target skill finishes, on death, or at the time limit.
- PPO on target-skill steps (the paper's hyperparameters: lr 2e-4 annealed linearly, clip 0.2, entropy 0.01, value coef 0.5, grad norm 1.0, 4 epochs, 8 minibatches, γ 0.99, λ 0.8, 64-step rollouts). Prerequisite-skill steps also update their own heads, so prerequisites keep improving instead of being frozen.
- Graduation: rolling success rate of the target skill ≥ `grad_threshold`. The paper gives both 30% and 80%; start at 30% for intermediate skills and use 80%+ for the goal, both set in config.
- `rollout_log.py`: keep the last M episodes' abstract-state sequences (z₀…z_T, actions, skill switches) on the host for analysis.
- **Check (oracle library, no LLM):** training along the oracle plan reaches diamond success > 0 and improving. This **separates RL bugs from LLM errors** and must work before Phase 5.

### Phase 5: Full loop and trajectory analysis (3–4 days)
- `loop.py` as a resumable state machine with stages `EXTRACT → PREREQS → REWARDS → PLAN → TRAIN(skill) → ANALYZE(skill) → …`. State is saved after every stage and every N PPO updates, so a job killed at walltime resumes where it stopped.
- Success analysis (triggered at the first nonzero success, once per skill):
  - `summarize.py` takes K=10 successful trajectories and produces, for each, the start state, the end state, action counts, and the timesteps where inventory, vitals or achievements changed.
  - The LLM returns a revised `requirements`/`consumption`/`gain`. `revise.py` diffs it against the current spec. If they differ: write library version k+1, re-plan, **reset that skill's head**, and retrain.
- Failure analysis (success < 2% after the budget, or no success at all; set in config):
  - send failure summaries plus the other skills' gain keys; the LLM adds missing prerequisites. Rule from the paper: when the agent dies of starvation, thirst or exhaustion, add item prerequisites, not achievement prerequisites;
  - limit the number of revisions per skill, then fall back to a flagged human-review state.
- Frontier checkpointing: save state when the target skill's preconditions first hold during the prerequisite chain, and on target termination restore from the buffer with p=0.9. Advance the frontier buffer when the skill graduates.
- **Check:** one full run from the stand-in rulebook reaches the goal skill, and the run directory shows the spec revisions in its library versions.

### Phase 6: Evaluation and experiments (ongoing)
- `eval.py`: diamond success rate over 256 episodes (the paper's metric), success rate for each skill on the plan, per-achievement rates, frames spent per skill, number of spec revisions, LLM token totals, and videos.
- Experiment matrix (3 seeds minimum, 5 if compute allows):

  | Run | Purpose |
  |---|---|
  | PPO baseline, standard Crafter reward | standard reference |
  | SCALAR + oracle library | upper bound (perfect knowledge) |
  | SCALAR + Crafter paper rulebook | main stand-in result |
  | ...without trajectory analysis | how much self-correction matters |
  | ...without frontier checkpointing | sample-efficiency ablation |
  | SCALAR + VLM rulebook (later) | the project's main result |

- Optional: evaluate the trained policy on the original `crafter` package through a symbolic-obs adapter.

---

## 6. Interface with the future VLM rulebook

- A rulebook is **plain text (Markdown)**. SCALAR imposes no structure on it.
- The interface spec is a **separate input**, so the VLM can use any wording. The `extract` prompt maps the rulebook's terms onto the interface vocabulary, e.g. "timber" → `wood`. If the VLM coins concepts that aren't in the spec (e.g. "night"), the skill is dropped at validation and logged. Those logs are useful feedback for the VLM side.
- Every run records the rulebook's hash, so results can be traced to the exact rulebook version.
- Number of revisions and frames spent on revisions per run measure **rulebook quality**: a better rulebook should need fewer corrections. This gives the VLM work an evaluation signal beyond final diamond success.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Open 24 GB models write broken or wrong JAX reward code | Strict validator plus a regenerate loop with error feedback; model chosen by measured pass rate; oracle comparison report |
| 24 GB GPUs are too slow for the paper's budgets | Measure in Phase 1; 3e7 frames per skill with early stop; frontier checkpointing focuses frames on the target skill |
| Unknown OSCAR walltime limits or job interruptions | Resumable state machine; frequent checkpoints; staged job mode |
| Stand-in rulebook lacks quantities, so wrong prerequisites | This is what trajectory analysis is for. Cap revisions and flag skills for review |
| RL bugs get mistaken for LLM mistakes | Phase 4 must pass on the oracle library before the full loop |
| Paper ambiguities (graduation threshold, failure trigger, planner details) | All are config options; choices recorded in `docs/decisions.md` |

---

## 8. Testing as we go

We do **not** wait for the full pipeline before testing. Each layer is tested on its own, mostly on a laptop CPU (JAX CPU backend, few envs). After that, a reduced end-to-end "walking skeleton" runs long before the diamond run.

**Test layers**

| Layer | How it is tested | Where |
|---|---|---|
| Abstract state / wrappers | Unit tests against raw `EnvState` over random rollouts; save/restore is bit-exact | laptop (pytest) |
| Skill schema, codegen, validator | Oracle reward code must pass; a set of **deliberately broken** snippets (Python `if` on traced values, NaN, always-done, unknown field) must each be rejected with the right error | laptop |
| LLM stages | (1) **Fake LLM**: a scripted client returns fixed JSON, which tests parsing, retries and schema checks deterministically; (2) **replay cache**: real responses recorded once, then replayed in CI; (3) real model via any OpenAI-compatible server (vLLM on OSCAR, or a small local model) | laptop / OSCAR |
| Planner | Golden test: the oracle library must give the exact diamond chain and counts. Property tests: cycles, missing providers, tool reuse | laptop |
| RL core | **Learning tests** with oracle skills: `collect_wood` must reach ≥ X% success within a small frame budget (minutes on CPU). Longer chains run on OSCAR | laptop → OSCAR |
| Trajectory analysis | **Fault injection**: start from the oracle library with wrong quantities (e.g. iron pickaxe needs 5 iron) or a missing prerequisite, and check the analysis stage corrects it. Run with the fake LLM first, then the real one | laptop → OSCAR |
| Frontier checkpointing | Measure the fraction of frames spent on the target skill with p=0 vs p=0.9 (should rise sharply) | OSCAR |

**Milestones, in order**
1. **M1, oracle skill on CPU:** `collect_wood` learned from oracle reward code. (Phases 1 and 4 core)
2. **M2, short oracle chain:** goal `make_wood_pickaxe` (wood → table → pickaxe) using the planner and executor. No LLM.
3. **M3, walking skeleton with the LLM:** goal `make_wood_pickaxe` from the **Crafter-paper rulebook** through every LLM stage. This is the first real end-to-end test, on a short chain.
4. **M4, fault-injection loop:** a corrupted oracle library is fixed by trajectory analysis.
5. **M5, oracle diamond:** SCALAR with the oracle library reaches diamond on OSCAR (the upper bound).
6. **M6, full run:** diamond from the Crafter-paper rulebook. Then ablations and seeds.

The goal skill is a config option, so M3 → M6 uses the same code with a longer chain.

## 9. Resolved questions
- **Compute:** priority and limits are sufficient. Co-located mode (vLLM and JAX in one job) is the default. Staged mode is still implemented for robustness, but it isn't urgent.
- **LLM serving on compute nodes:** allowed. Weights go in project storage.
- **Timeline:** as soon as possible, with full scope. Nothing is dropped.

## References
- SCALAR: [arXiv 2603.09036](https://arxiv.org/abs/2603.09036) (Appendix D: implementation; Appendix E: prompts)
- Craftax: [github.com/MichaelTMatthews/Craftax](https://github.com/MichaelTMatthews/Craftax); baselines: [Craftax_Baselines](https://github.com/MichaelTMatthews/Craftax_Baselines)
- Crafter: Hafner 2021 ([arXiv 2109.06780](https://arxiv.org/abs/2109.06780)); `World_Model/crafter-main/`
- OSCAR docs: [System hardware](https://docs.ccv.brown.edu/oscar/system-overview), [Slurm partitions](https://docs.ccv.brown.edu/oscar/submitting-jobs/slurm), [GPU jobs](https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu)
