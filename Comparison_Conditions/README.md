# Crafter comparison conditions

From the repository root, use Python 3.11–3.13. Crafter is loaded from the vendored source in `World_Model/crafter-main`. The runner uses the same Crafter version for evidence, training and evaluation.

```bash
python3.11 -m venv Comparison_Conditions/.venv
source Comparison_Conditions/.venv/bin/activate
python -m pip install -r Comparison_Conditions/requirements.txt
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -m Comparison_Conditions check
python -m unittest -v Comparison_Conditions.test_comparison
```

Copy the smoke or full JSON configuration and set the shared VLM adapter, model and inference settings, and the SCALAR text model and OpenAI-compatible server URL. Set the API key in the configured environment variable if needed. Keep the same resolved settings for every condition. The templates keep the VLM entry point as a stub until the rulebook integration is available. The smoke budget checks plumbing. The full configuration defines three training seeds, 20 held-out episodes per training seed and three checkpoints.

## Local runs

```bash
config=Comparison_Conditions/configs/smoke.json
runs=Comparison_Conditions/runs
python -m Comparison_Conditions run --config "$config" --out "$runs/static" --condition static
python -m Comparison_Conditions run --config "$config" --out "$runs/recorded" --condition recorded
python -m Comparison_Conditions run --config "$config" --out "$runs/real-probes" --condition real-probes
```

To debug one stage, append `--stage evidence`, `--stage rulebook`, `--stage proposals` or `--stage train`. Each stage reads upstream artifacts from the same run directory. Resubmit the same command to reuse finished stages and recover from the most recent training checkpoint. A partially completed VLM call is recoverable only if the adapter implements its own caching. The SCALAR client uses a per-run response cache.

```bash
python -m Comparison_Conditions run --config "$config" --out "$runs/real-probes" \
  --condition real-probes --stage evidence
python -m Comparison_Conditions run --config "$config" --out "$runs/static" --condition static \
  --stage evaluate --seed 201 --checkpoint "$runs/static/seed-201/steps-32.pt"
python -m Comparison_Conditions compare "$runs/static" "$runs/recorded" "$runs/real-probes"
```

After the exporter has written predictions, set `evidence.real_probe_manifest` to the matching real-probe manifest in your shared config before starting the runs. The preset points at the local command's default path.

```bash
python -m Comparison_Conditions run --config "$config" --out "$runs/world-model" \
  --condition world-model --world-model-input "$runs/export"
python -m Comparison_Conditions compare "$runs/static" "$runs/recorded" "$runs/real-probes" "$runs/world-model"
```

## OSCAR

Reuse the team SIF and `oscar/submit.sh`. The image supplies Crafter and PyTorch on CPU. Create a persistent overlay of Python packages in the run directory with a virtual environment. Use a fixed run directory for setup, training and resume. If compute nodes lack package access, stage a Linux wheelhouse and add `--no-index --find-links /path/to/wheelhouse` to pip. The rulebook provider and text inference server must be reachable from the job. A text server running on a different compute node needs its reachable address in the resolved config.

```bash
# Run at the repository root with your already built team SIF.
# Set COMPARISON_OSCAR_RUN to a writable, persistent OSCAR path.
export PYTHONHASHSEED=0
oscar/submit.sh -n comparison-check -g 0 -c 2 -m 12G -t 00:30:00 \
  --run-dir "$COMPARISON_OSCAR_RUN" -- bash -c '
    set -e
    python -m venv --system-site-packages "$REAI_RUN_DIR/comparison-env"
    py="$REAI_RUN_DIR/comparison-env/bin/python"
    "$py" -m pip install -r Comparison_Conditions/requirements.txt
    export MPLCONFIGDIR="$REAI_RUN_DIR/mpl"
    "$py" -m Comparison_Conditions check
    "$py" -m unittest -v Comparison_Conditions.test_comparison
  '
```

After the check job succeeds and the shared adapters are configured, submit the run below. The checkout is mounted at `/app`. Place the resolved configuration in a path visible inside the job. The loop submits each condition to a distinct experiment directory. Use the same submission and `--run-dir` to resume.

```bash
for condition in static recorded real-probes; do
  oscar/submit.sh -n "comparison-$condition" -g 0 -c 2 -m 12G -t 24:00:00 \
    --run-dir "$COMPARISON_OSCAR_RUN" -- bash -c '
      export MPLCONFIGDIR="$REAI_RUN_DIR/mpl"
      "$REAI_RUN_DIR/comparison-env/bin/python" -m Comparison_Conditions run \
        --condition "$1" --config Comparison_Conditions/configs/full.json \
        --out "$REAI_RUN_DIR/$1"
    ' bash "$condition"
done
```

For the four-way OSCAR comparison, set `evidence.real_probe_manifest` in the shared config to the job-visible `$REAI_RUN_DIR/real-probes/evidence/manifest.json` path, expanded to its actual absolute value. Copy or bind the exporter output to a job-visible path. This example uses the persistent run directory. The comparison command requires only Python and access to the four output directories.

```bash
oscar/submit.sh -n comparison-world-model -g 0 -c 2 -m 12G -t 24:00:00 \
  --run-dir "$COMPARISON_OSCAR_RUN" -- bash -c '
    export MPLCONFIGDIR="$REAI_RUN_DIR/mpl"
    "$REAI_RUN_DIR/comparison-env/bin/python" -m Comparison_Conditions run \
      --condition world-model --config Comparison_Conditions/configs/full.json \
      --out "$REAI_RUN_DIR/world-model" --world-model-input "$REAI_RUN_DIR/export"
  '
python3 -m Comparison_Conditions compare \
  "$COMPARISON_OSCAR_RUN/static" "$COMPARISON_OSCAR_RUN/recorded" \
  "$COMPARISON_OSCAR_RUN/real-probes" "$COMPARISON_OSCAR_RUN/world-model"
```

## Contributor interfaces

The rulebook adapter is a Python callable configured as `module:function`. It receives keyword arguments `examples` (the path to the public `examples.json`) and `settings` (the shared inference settings). It returns `{"rulebook": "...", "calls": [{"prompt": ..., "response": ...}], "usage": {...}}`. Include the actual model ID, usage and request settings when the service exposes them. Provide the same inference and consolidation code for every input format. Adapt only the formatting instructions. Read images relative to the supplied manifest. Supply evidence-derived observations without injecting external game rules or privileged achievement labels. The existing VLM training and skill proposer scripts do not supply this contract. This runner calls inference only.

The public manifest is a JSON list. A static entry contains `image` only. A recorded entry contains `frames` and `actions` with one more frame than actions. Action `i` takes frame `i` to frame `i+1`. A probe entry contains `before` and `outcomes`, where each outcome has `action` and `after`. Action labels are the official Crafter labels.

The private real-probe manifest links each public index to an evidence seed, anchor step and hashed history NPZ. Each NPZ has `observations` from reset through the anchor, `actions` taken between them and `candidate_actions`. Feed each history to the world model, predict each candidate independently and export examples in public-index order with the same action labels and branch order. Under the export directory, write `public/examples.json` and its 64×64 RGB PNGs, and `provenance.json` with `anchor_manifest_sha256` (SHA-256 of the real-probe manifest) and `model_checkpoint` (stable checkpoint identifier). Use the actual final history frame as `before`. The runner checks the contract and re-encodes the images. The adapter should send the image content and action labels without including host paths. The exporter owns prediction correctness.

## Experimental protocol and outputs

- Evidence starts use a seeded uniform-action exploration policy and an identical anchor selection procedure in all three real conditions. Static order is shuffled and its PNGs have no history or per-frame metadata. A recorded clip ends at an actual terminal transition or the clip limit. These presets may yield few observations of advanced crafting. The runner does not use the existing Dreamer clip exporter because its clip format records equally many actions and observations within a clip and does not retain complete recoverable simulator state.
- Real probes deep-copy live Crafter including its world, entities, clock and shared RNG. Each candidate uses a separate restored copy. The collector repeats branches in reverse order and checks against an actual continuation of the source game. Chunk balancing uses stable object insertion order to avoid process-specific ordering of identity-hashed objects. This is a local determinism adjustment to Crafter used for every condition. Exported histories give the world model its starting context.
- A SCALAR skill is a model-generated description of what the agent gains, needs and consumes. SCALAR extracts skills, infers prerequisites and proposes rewards. Its explicit backward-chaining planner orders the skills to achieve an inventory or placement goal. The original SCALAR trainer uses a JAX Craftax-Classic environment and its prompts and reward interface expose achievements. The adapter replaces that vocabulary and validates scalar reward expressions against Crafter observations. Crafter's existing PPO update trains one pixel-observing policy per target skill. Trajectory-based proposal revisions are disabled for all conditions.
- A skill attempt starts from a fresh seeded game and runs its planned prerequisites with current policies. There are no snapshot-assisted training starts. PPO updates only the target policy and charges all real steps, including failed prerequisite attempts, to the same per-goal allocation. Attempts reset at terminal, completion, horizon or budget, and PPO treats these boundaries as terminal. Training saves policies, optimizer state and random state at attempt boundaries. A restart redoes any attempts since the last durable checkpoint.
- Per-skill evaluation reports both success across all fresh starts and success conditional on reaching the target through the plan prefix. Chain evaluation starts from fresh held-out games, runs the generated stone plan, and checks for wood collection, table placement, wood pickaxe crafting and stone collection in order using private Crafter counters. Model-generated reward and termination drive training and plan execution. The environment's achievement reward is disabled. The first measured checkpoint to hit the chain threshold is recorded, with a null value if none does. Training always runs the fixed budget schedule.
- The run directory contains the resolved settings, revision and source fingerprint, runtime versions, evidence manifests and histories, actual prompts/responses and rulebook, proposed skills, generated reward source and plans, validation diagnostics, PPO checkpoints and per-seed results. Proposal failures stop training and are recorded. Unusable proposals are a possible outcome. Record failure rates alongside policy success when comparing conditions. The collector reports real evidence interactions, probe interactions, verification interactions and presented frames separately.
- The rulebook semantic-accuracy and world-model effect-agreement analyses require the corresponding contributor outputs and annotations. They are outside this runner's policy evaluation. OSCAR commands use the repository workflow and have not been submitted from this workspace.

## Paper figures and tables

Run this command after the comparison jobs have saved evaluations. It reads existing run directories and needs Matplotlib. It can run locally against outputs copied from OSCAR.

```bash
python -m Comparison_Conditions.paper --out "$runs/paper" \
  "$runs/static" "$runs/recorded" "$runs/real-probes" "$runs/world-model"
```

- `full_chain.pdf` and `full_chain.svg` are vector figures. `full_chain.png` is a 300 DPI preview. The curve shows held-out full-chain success versus real Crafter training steps.
- `skill_success.tex` is a LaTeX table containing the four skills and the full-chain result at the final scheduled budget. Pass `--table-budget 400000`, for example, to choose an earlier scheduled total budget. Use `\input{path/to/skill_success.tex}` to include the table.
- `success_by_budget.csv` contains all plotted and tabulated values plus conditional per-skill success after reaching prerequisites. Rates are fractions from 0 to 1. `seed_status.csv` records missing checkpoints, threshold attainment, evaluation cost, and prerequisite training steps by seed and budget. A blank threshold means the recorded checkpoints never reached it.
- `report.json` records the inputs, selected budget, and a figure caption. Means weight each training seed equally. Uncertainty is the sample standard deviation across training seeds. The plot clips error bars to 0–100% and uses open markers when some expected seeds are missing. Single-seed results have no error bars. Missing scores are blank in CSV and shown as dashes in LaTeX.

This report covers policy outcomes. Rule accuracy, proposed-skill coverage, and predicted action-effect agreement can be added as separate exports once their scoring data is available.
