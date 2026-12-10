# Archived Crafter evidence comparisons

The runner changes what the VLM sees and delegates skill generation, planning, training, and evaluation to the shared SCALAR implementation. The archive videos show Crafter. SCALAR trains and evaluates in Craftax-Classic.

## Setup

Use an updated checkout containing `World_Model/clipstore/` and the SCALAR loop and evaluator, or run the clip-store commands from a separate updated checkout and pass its `SCALAR/` directory using `--scalar-root`.

```bash
python -m pip install -r Comparison_Conditions/requirements.txt -r SCALAR/requirements.txt
python -m unittest -v Comparison_Conditions.test_comparison
```

For clip-store access install its documented Psycopg and AWS dependencies and use the existing private environment file. Neon holds the clip index. S3 holds the videos. The cached manifest and selected videos are enough to run evidence preparation offline.

## Archive and evidence

```bash
config=Comparison_Conditions/configs/smoke.json
experiment=Comparison_Conditions/runs/pilot
mkdir -p "$experiment"
python -m World_Model.clipstore export --split train --out "$experiment/archive.jsonl" \
  --source sampled_state_rollout --source policy_rollout --source world_model_dream
python -m Comparison_Conditions select --config "$config" --out "$experiment" \
  --archive "$experiment/archive.jsonl"
python -m World_Model.clipstore fetch "$experiment/selected.jsonl" --cache "$experiment/videos"
python -m Comparison_Conditions run --config "$config" --out "$experiment" \
  --cache "$experiment/videos" --stage evidence
```

Export the public manifest without private ground truth. The runner freezes selection in `selection.json` and writes a smaller manifest for the existing fetch command. The experiment refuses to change its config or selection on resume.

At each configured frame budget it prepares real video, shuffled stills with exactly the real condition's pixels, ordinary dreams, and a balanced mix. The mixed condition uses the first half of the real-only clip set and fills the remainder with dreams whose real twins are absent from that half. Archived pair IDs enforce this exclusion where available. The exported metadata cannot establish whether unpaired clips contain overlapping or visually similar situations. The separate matched experiment uses reciprocal real–dream pairs with identical action metadata, source frame count, and frame rate. Held-action and real-game probes are deferred.

Each video input is represented by ordered PNG frames sampled across a decoded clip; still inputs are separate PNGs with shuffled order. Public manifests include image paths and sequence grouping. Clip IDs, source labels, archive URLs, frame offsets, and pair links stay private. The runner verifies the decoded frame count against the archive. Budgets are exact numbers of prepared frames, must be multiples of twice the per-clip frame count, and fail explicitly when the selected split lacks enough clips. The full config is a proposed larger sweep and requires more ordinary dream clips and matched pairs than the pilot archive.

## Shared inference and SCALAR

The bundled `team_rulebook` adapter calls the shared VLM client with the observation and rulebook prompts from `VLM_Model/write_rulebook.py`. Use a checkout containing that script. Set `VLM_BASE_URL` and `VLM_MODEL` for the running VLM server, and configure `scalar.llm` separately for the SCALAR text server. Video examples use the shared observation prompt. Independent stills replace its opening sentence with the input format. Both use the same observation questions and consolidation prompt. The alternate clip-summary-to-Qwen rulebook pipeline would need its own adapter if selected for the paper. The callable receives keyword arguments `examples` (the public `examples.json` path) and `settings` (the shared inference settings). It returns a nonempty `rulebook` string, a nonempty `calls` list containing the prompts and responses, and integer `frames_consumed` confirmed from actual VLM inputs. The adapter must preserve the supplied order within video examples, present stills independently, use the same model and prompt protocol in each condition, and avoid internal truncation or resampling that changes the frame budget.

```bash
python -m Comparison_Conditions run --config "$config" --out "$experiment" --stage rulebook
python -m Comparison_Conditions run --config "$config" --out "$experiment" \
  --stage scalar --scalar-root /path/to/updated/SCALAR
```

Use `--condition mixed --frames 8` to run one cell. Submit the same command and experiment directory to resume. Training uses one native run per condition, VLM frame budget, and seed, targeting diamond. The supplied configs retain the prior shared settings with frontier resets, survival interrupts, and trajectory revisions disabled. Native graduation and stall behavior stay in effect. The existing achievement filter keeps privileged flags out of proposal prompts and generated rewards.

The checkpoint hook captures policies at configured **cumulative environment steps** aligned to the native PPO batch size. It uses SCALAR's existing evaluator on each checkpoint. Final or stalled policies are evaluated at their actual step count when a checkpoint is available. Failed proposals without policies and missing later checkpoints are recorded separately. Native logs, skill libraries, and resume checkpoints remain in each seed directory.

For the full sweep, use the existing OSCAR submission workflow. The example assumes the selection and video cache were prepared in a directory visible inside the job and the shared services are reachable.

```bash
oscar/submit.sh -n comparison-mixed -g 1 -c 4 -m 24G -t 24:00:00 --run-dir "$COMPARISON_OSCAR_RUN" -- \
  bash -c 'python -m Comparison_Conditions run \
    --config Comparison_Conditions/configs/full.json --out "$REAI_RUN_DIR/experiment" \
    --cache "$REAI_RUN_DIR/experiment/videos" --condition mixed'
```

## Figures and tables

```bash
python -m Comparison_Conditions report --out "$experiment" --line-frames 4 --line-frames 8
```

Everything appears under `<experiment>/analysis/`. The report writes main and matched panels separately:

- Heatmaps at scheduled RL checkpoints across VLM frame counts, for mean achievements and the percentage of held-out games that collect wood, stone, iron, or diamond.
- Line graphs at selected VLM frame counts, or the largest configured count by default. Open markers indicate incomplete seed coverage. Crosses indicate results at an unscheduled final step. Error bars are the sample standard deviation across training seeds.
- PDF, SVG, and PNG figures, CSVs containing all plotted values, and LaTeX line-graph tables. `seed_status.csv` includes terminal reasons and early stopping. Missing evaluations stay blank.

Mean achievements is the sum of SCALAR's per-achievement unlock rates expressed as fractions. This equals the mean number unlocked per evaluation episode. Milestone percentages use held-out episodes within each training seed and are then averaged across seeds. Heatmaps show only common scheduled steps. Unscheduled final observations retain their actual RL step in the line data and tables.

### Full-resolution real archive run

Set `evidence.frame_budgets` to `["all"]` and `evidence.conditions` to
`["real"]` to keep every decoded frame in every selected real clip. For a
fixed clip/frame budget, `evidence.consecutive_frames: true` takes consecutive
frames starting at the first frame of each selected clip.

An archive rulebook profile separates the `describe` and `rulebook` stages.
Descriptions preserve order within each clip and use configurable consecutive
chunks. Each response is saved before the next request. The rulebook stage
invokes the upstream open-weight writer on bounded batches and keeps each
batch’s inputs and structured result. It uses a conservative input byte budget
and a separate output token limit. It stops with an error if the batches cannot
be consolidated. Run the native SCALAR stage after the final rulebook exists.
When trajectory revisions are enabled, the adapter keeps achievement flags out
of the trajectory summaries as well as prompts and reward code.

Run the prepared bundle’s two-clip OSCAR preflight before submitting all clips.
It validates that the served models can process the configured image chunks and
write a rulebook. The full bundle publishes `rulebook.md` before the dependent
SCALAR job runs.

## Two-worker 2-7B caption backfill on OSCAR

Run one launcher per person from the same version of the comparison code.
The launchers share `caption_300_plan.json`, a frozen training-split assignment.
They alternate entries within each category. Keep the plan file identical across
both accounts, including when retrying.

| Archive category | Already stored | Worker 1 | Worker 2 | Total after both jobs |
|---|---:|---:|---:|---:|
| Sampled real state rollouts | 347 | 0 | 0 | 347 |
| Real policy rollouts | 87 | 107 | 106 | 300 |
| World-model dreams | 0 | 150 | 150 | 300 |
| World-model probes | 0 | 150 | 150 | 300 |

The plan preserves existing work, prioritizes higher native resolution within
each category, and uses a fixed clip-ID hash to sample within a resolution.
All new real clips are native 576×576. Dreams include all 83 available native
144×144 training clips plus 217 native 64×64 clips. The selected probes are
native 64×64. The VLM preprocessing and caption settings match the existing
2-7B export.

```bash
# Person 1, from the repository root on OSCAR
bash Comparison_Conditions/caption_worker_1.sh --check
bash Comparison_Conditions/caption_worker_1.sh

# Person 2, from their copy of the same repository and plan on OSCAR
bash Comparison_Conditions/caption_worker_2.sh --check
bash Comparison_Conditions/caption_worker_2.sh
```

The launchers serve only `llava-hf/llava-onevision-qwen2-7b-ov-hf`. They check
for the existing Python environment, required packages, pinned vLLM image,
and LLaVA weights. If anything is missing, the launcher submits a CPU setup
job to install or download it in scratch. The GPU job waits for setup to
succeed. `--check` reports what is missing without submitting either job.
If the runtime is ready, it also checks database and S3 access.

The comparison runtime defaults to
`/oscar/scratch/$USER/reai/comparison-runtime`. `PILOT_RUNTIME`,
`CAPTION_HF_HOME` and `CAPTION_VLLM_SIF` can point to compatible existing
assets. A fresh setup needs scratch space for the vLLM image and the 7B
weights. The checkout also needs the shared VLM and OSCAR helpers from
`main`. The launcher can use the previously deployed native576 bundle via
`CAPTION_NATIVE_BUNDLE`.

Each user can set `REAI_ENV_FILE` to their own credential file. The default
search checks `/oscar/scratch/$USER/reai/private/.reai.env` and then
`$HOME/.reai.env`. The file needs Neon read/insert credentials and S3 read
credentials. The read-only preflight checks the clip IDs, PostgreSQL insert
privilege and S3 access to the first missing clip.

Both launchers save one caption per clip under the `2-7B` label as soon as
the clip is processed. Existing rows are skipped, and retries can use
summaries already saved on scratch if the database write failed. Use the same
worker launcher to resume. For a one-clip run, pass `--limit 1`.
Job logs and JSON summaries are stored under
`/oscar/scratch/$USER/reai/caption-300/worker-1` or `worker-2`.
`CAPTION_WORK_ROOT` overrides the parent directory. The default is one L40S
GPU per person for up to 12 hours. `CAPTION_GPU_TYPE` and `CAPTION_TIME`
override those settings.

## Generate rulebooks from stored captions with Claude

Use a checkout containing the comparison code and
`SCALAR_Rulebook_Generation/generate_scalar_rulebook.py` from `main`.
This runs on a machine with database and API access. It does not require an
OSCAR GPU or rerun captioning.

```bash
python -m pip install 'psycopg[binary]>=3.2,<4' anthropic
config=Comparison_Conditions/configs/summary_rulebooks.json
out=Comparison_Conditions/runs/summary-rulebooks

python -m Comparison_Conditions.summary_rulebooks prepare \
  --config "$config" --out "$out" --env-file .env

# Set ANTHROPIC_API_KEY in your environment before this command.
python -m Comparison_Conditions.summary_rulebooks generate \
  --config "$config" --out "$out"
```

The example config selects 600 training captions labeled `2-7B` for each
condition. Real uses 300 sampled-state and 300 policy clips. World model uses
300 dreams and 300 probes. Mixed uses 150 from each category, drawn as subsets
of the pure conditions. Edit the quotas and seed in the JSON to change the
selection. The prepare command freezes the exact clip IDs and summary text.
Use a fresh output directory when changing settings or drawing a new sample.

Generation uses Claude Sonnet 5.5 at high effort. It checks each complete
prompt with Claude's token-count API and reserves space for the response
and a token margin. If any condition exceeds that budget, it chooses a
common number of balanced batches that fits all conditions. Each condition
uses only its own summaries and, if needed, its own intermediate rulebooks.
If a merge does not fit, all conditions use another common merge level when
it can reduce the number of batches. The run stops if further consolidation
cannot reduce them. Completed requests are reused when rerunning the same
command with the same configuration.

Find the prompt and JSON response for each batch under
`$out/<condition>/batches/`, token counts and clip IDs in
`$out/batch_plan.json`, and the final SCALAR-ready rulebook in
`$out/<condition>/rulebook.md`. The JSON sidecar retains structured rules and
citations. Merged rules cite intermediate batch identifiers that can be traced
through the batch plan and intermediate JSON.

The Claude path uses the repository's stock system and user prompt text,
including its state-name vocabulary. To inspect that same prompt or use the
existing open-weight writer, give the upstream command one of the prepared
summary files. The open-weight model must have enough context for the file
you pass to it.

```bash
python SCALAR_Rulebook_Generation/generate_scalar_rulebook.py \
  --summaries "$out/real/summaries.json" --print_prompt
```

## Run SCALAR on the three committed 600-clip rulebooks

This example starts from the three finished rulebooks already in the repository:

- `Comparison_Conditions/rulebooks/claude-sonnet-5-5/real/rulebook.md`
- `Comparison_Conditions/rulebooks/claude-sonnet-5-5/world_model/rulebook.md`
- `Comparison_Conditions/rulebooks/claude-sonnet-5-5/mixed/rulebook.md`

Each was generated by Claude from 600 clip summaries. The benchmark reads
their Markdown and the committed `selection.json` for clip counts. You can
start here without a database connection or a rulebook generation step.

From the repository root, activate your SCALAR Python environment and set
`ANTHROPIC_API_KEY` in your environment. Use a checkout containing these
rulebooks, the comparison code, and `SCALAR/configs/anthropic.yaml`.

```bash
out=Comparison_Conditions/runs/claude-rulebook-benchmark
python -m Comparison_Conditions.scalar_rulebooks --out "$out" prepare \
  --config Comparison_Conditions/configs/scalar_rulebooks.json \
  --rulebooks Comparison_Conditions/rulebooks/claude-sonnet-5-5

for condition in real world_model mixed; do
  for seed in 0 1 2; do
    python -m Comparison_Conditions.scalar_rulebooks --out "$out" run \
      --condition "$condition" --seed "$seed" || exit
  done
done
```

The loop runs nine training jobs serially on the machine where you launch it.
You can also run individual condition and seed commands on separate GPUs.
SCALAR calls Claude for skill proposals and reward generation. The experiment
loads SCALAR's defaults and `configs/anthropic.yaml`, then applies the team's
diamond goal and 300 million extra goal frames. The native achievement
prompts and rewards, trajectory analysis, frontier restores, and survival
interrupts are active. The wrapper adds evaluation snapshots at common
environment-step counts. Checkpoints and training seeds are configurable in
`configs/scalar_rulebooks.json`. If you change the seed list, use those same
seeds in the loop.

The native evaluator runs from fresh worlds with sampled actions, 256 episodes,
a 10,000-step cap and evaluation seed 123. Stalled runs keep their last
evaluable policy and the reason they stopped. A checkpoint with no evaluable
goal plan or a run that stopped before a scheduled checkpoint leaves that
point blank. Rerunning the same condition and seed resumes from the existing run directory.

Generate the report when results are available:

```bash
python -m Comparison_Conditions report --out "$out"
```

If the SCALAR environment lacks Matplotlib, generate the report with a
Python environment containing the packages in
`Comparison_Conditions/requirements.txt`.

The `analysis/` directory contains six line plots and six matching heatmaps.
The line plots overlay real-only, world-model-only, and mixed rulebooks
against RL environment steps. They show mean achievements per evaluation
episode, success rates for collecting wood, stone, iron and diamond, and
SCALAR's goal-plan completion rate. Error bars show standard deviation
across training seeds. With these rulebooks the heatmaps have one row per
condition panel, labeled **600 rulebook input clips**. The line plots show
the same fixed-budget trends more directly. Figures are saved as PDF, SVG
and PNG, with CSV and LaTeX tables for the line plots and a CSV for each
heatmap. The seed status CSV lists runs that ended early or had no evaluable
plan at a saved checkpoint.
