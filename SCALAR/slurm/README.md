# Running SCALAR on OSCAR

SCALAR's jobs use the team's OSCAR setup ([`oscar/README.md`](../../oscar/README.md)) for paths, Slurm account/partition and `~/.reai_oscar.env`. They differ in two ways:
- **SCALAR's own venv** (`$SCALAR_VENV`, JAX 0.10 + CUDA 12). The team container pins `jax==0.4.33` / `numpy<2` for DreamerV3, which SCALAR can't use.
- **vLLM's official container** for the open-weight LLM (`$SCALAR_VLLM_SIF`).

> These scripts have been syntax-checked and dry-run locally but **not yet run on OSCAR**. Expect small fixes on first use.

## One-time setup
1. Complete the team setup in `oscar/README.md` (SSH alias, repo checkout, `oscar/setup_user.sh`).
2. On a login node, from the repo checkout:
   ```bash
   SCALAR/slurm/setup_oscar.sh --model <hf-model-id>
   ```
   This creates the venv, pulls `docker://vllm/vllm-openai` (the version is recorded in `~/reai/images/vllm-version.txt`) and downloads the weights.
3. Add to `~/.reai_oscar.env`:
   ```bash
   SCALAR_LLM_MODEL=<hf-model-id>        # what vLLM serves
   SCALAR_HF_HOME=/oscar/data/<group>/hf # weights on project storage (scratch is purged after 30 days)
   SCALAR_LLM_EXTRA="--quantization awq" # if the model needs it; any extra `vllm serve` flags
   ```

**Which model?** Every `gpu`-partition card has 24 GB, so one GPU fits either a 4-bit (AWQ/GPTQ) build of a ~30B coder model or a ≤14B model in FP16/FP8. Check Hugging Face for current options and compare 2–3 candidates with `llmbench` (below). Record the choice in `SCALAR/docs/llm_selection.md`.

## Jobs, in milestone order
```bash
S=SCALAR/slurm/submit.sh
$S bench -t 00:30:00 --gpu-type nvidia_rtx_a5000      # 1. throughput -> update budgets in SCALAR_PLAN.md §3
$S llmbench -n bench-<model>                          # 2. per candidate model -> llm_bench.json
$S rl -n oracle-diamond -- run.library=oracle         # 3. M5: oracle skills, no LLM needed
$S run -n skeleton -- run.goal_key=wood_pickaxe       # 4. M3: rulebook + real LLM, short chain
$S run -n diamond-s0 -- run.seed=0                    # 5. M6: full run
```
Options: `-c <config>`, `-t`, `--gpu-type`, `-A`, `-p`, `--cpus`, `--mem`, `--dry-run`. See `submit.sh --help`.

**Modes:**
| Mode | GPUs | What it does | Follow-up it submits |
|---|---|---|---|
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
- Loop exit codes: `0` done · `2` stuck (read `state.json` → `stuck_reason`) · `3` LLM needed (staged) · `4` stopped for walltime · `5` reached the stop stage (staged)

Walltime: jobs request `--signal=B:USR1@600`, so 10 minutes before the limit SCALAR checkpoints and the job resubmits itself (capped by `SCALAR_MAX_RESUBMITS`, default 30). With a free account's `gpu` limits (2 GPUs, 5760 GPU-min of running jobs), run one `run` job at a time, or `rl` jobs in parallel.
