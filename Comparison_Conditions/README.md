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
