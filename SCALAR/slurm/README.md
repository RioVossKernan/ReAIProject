# Running SCALAR on OSCAR

SCALAR's jobs use the team's OSCAR setup ([`oscar/README.md`](../../oscar/README.md)) for paths, Slurm account/partition and `~/.reai_oscar.env`. They differ in two ways:
- **SCALAR's own venv** (`$SCALAR_VENV`, JAX 0.10 + CUDA 12). The team container pins `jax==0.4.33` / `numpy<2` for DreamerV3, which SCALAR can't use.
- **vLLM's official container** for the open-weight LLM (`$SCALAR_VLLM_SIF`).

> These scripts have been syntax-checked and dry-run locally but **not yet run on OSCAR**. Expect small fixes on first use.

## Using the Claude API (default since 2026-12-03)
SCALAR's LLM calls go to the Claude API (`configs/anthropic.yaml`, model `claude-sonnet-5-5`); no vLLM
server or model weights are needed. One-time, on a login node:
```bash
echo 'export ANTHROPIC_API_KEY=<your key>' >> ~/.reai_oscar.env && chmod 600 ~/.reai_oscar.env
SCALAR/slurm/setup_oscar.sh --no-model     # or just: ~/.local/bin/uv pip install --python ~/reai/scalar-venv/bin/python anthropic==2.16.0
```
Then use mode `api` (1 GPU) wherever the steps below say `run`:  `SCALAR/slurm/submit.sh api -n skeleton -- run.goal_key=wood_pickaxe`.
The sections below describe the self-hosted vLLM path.

## One-time setup
1. Complete the team setup in `oscar/README.md` (SSH alias, repo checkout, `oscar/setup_user.sh`).
2. On a login node, from the repo checkout:
   ```bash
   SCALAR/slurm/setup_oscar.sh
   ```
   This creates the venv, pulls `docker://vllm/vllm-openai` (the version is recorded in `~/reai/images/vllm-version.txt`) and downloads the chosen model, **`Qwen/Qwen3-14B-AWQ`** (~10 GB; see [`docs/llm_selection.md`](../docs/llm_selection.md)).
3. Put the weights on project storage (scratch is purged after 30 days unused). Do this **before** step 2, in `~/.reai_oscar.env`:
   ```bash
   SCALAR_HF_HOME=/oscar/data/<group>/hf
   REAI_HF_HOME=/oscar/data/<group>/hf   # same cache for the team's VLM scripts
   ```
   Model defaults (`SCALAR_LLM_MODEL`, `SCALAR_LLM_MAX_LEN=32768`, `SCALAR_LLM_EXTRA=--enable-prefix-caching`) are in `common.sh`. Override them here only to try another model.

**Which model?** The `gpu` partition mixes 24 GB cards (RTX 3090, A5000, Quadro RTX 6000) and 48 GB cards (A40, RTX A6000, L40S; request one with `--gpu-type`). The weights plus a 16k-token KV cache must fit on the single GPU vLLM gets:

| GPU memory | Fits (weights + 16k context) |
|---|---|
| 24 GB | ≤ ~8B at BF16, ~14B at FP8, or ~30B at 4-bit (AWQ/GPTQ) |
| 48 GB | ~30B at FP8, or ~70B at 4-bit (tight: lower `SCALAR_LLM_MAX_LEN` if vLLM reports too little KV-cache memory) |

Prefer strong coding/reasoning models: SCALAR's hardest output is branch-free JAX code. Check Hugging Face for current options and licences, compare 2–3 candidates with `llmbench` (below), and record the choice in `SCALAR/docs/llm_selection.md`.

## Jobs, in milestone order
```bash
S=SCALAR/slurm/submit.sh
$S bench -t 00:30:00 --gpu-type nvidia_rtx_a5000      # 1. throughput -> update budgets in SCALAR_PLAN.md §3
$S llmbench -n bench-qwen3-14b-awq --gpu-type nvidia_rtx_a5000  # 2. -> llm_bench.json; record in docs/llm_selection.md
$S rl -n oracle-diamond -- run.library=oracle         # 3. M5: oracle skills, no LLM needed
$S run -n skeleton -- run.goal_key=wood_pickaxe       # 4. M3: rulebook + real LLM, short chain
$S run -n diamond-s0 -- run.seed=0                    # 5. M6: full run
```
Options: `-c <config>`, `-t`, `--gpu-type`, `-A`, `-p`, `--cpus`, `--mem`, `--dry-run`. See `submit.sh --help`.

**Modes:**
| Mode | GPUs | What it does | Follow-up it submits |
|---|---|---|---|
| `api` | 1 | loop with the Claude API (`configs/anthropic.yaml`) | `api` again on walltime; `eval` when done |
| `run` | 2 | vLLM on GPU 0, loop on GPU 1 (co-located) | `run` again on walltime; `eval` when done |
| `rl` | 1 | loop without an LLM | `llm` on an LLM cache miss (staged mode); `rl` on walltime; `eval` when done |
| `llm` | 1 | vLLM + loop (JAX on CPU) until the next training stage | `rl` |
| `bench` / `llmbench` / `eval` | 1 | one-off | — |

Every run lives in `$SCALAR_RUNS_ROOT/<name>_<time>_<rand>/` (default `/oscar/scratch/$USER/reai/runs/scalar/`). Overrides given after `--` are saved in `overrides.txt`, and Slurm options in `submit_opts.sh`, so follow-up jobs continue the same run. To resume by hand: `$S run --run-dir <dir>`.

## Monitoring
- `tail -f <run>/slurm-*.out`: progress lines per skill (success rate, fps)
- `<run>/logs/events.jsonl`: every decision (plans, revisions with diffs, proposals, stuck reasons)
- `<run>/logs/metrics.jsonl`: training metrics; `<run>/library/v*.json`: every skill-library version
- `<run>/vllm-<job>.log`: the LLM server log
- When a run is worth citing: `~/reai/scalar-venv/bin/python -m scalar.tools.archive_run <run> <name>` copies its small files into `SCALAR/results/<name>/` (see `results/README.md`)
- Loop exit codes: `0` done · `2` stuck (read `state.json` → `stuck_reason`) · `3` LLM needed (staged) · `4` stopped for walltime · `5` reached the stop stage (staged)

Walltime: jobs request `--signal=B:USR1@600`, so 10 minutes before the limit SCALAR checkpoints and the job resubmits itself (capped by `SCALAR_MAX_RESUBMITS`, default 30). With a free account's `gpu` limits (2 GPUs, 5760 GPU-min of running jobs), run one `run` job at a time, or `rl` jobs in parallel.
