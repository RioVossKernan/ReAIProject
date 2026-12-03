# Crafter evidence comparisons with SCALAR

The comparison runner prepares evidence and calls the shared VLM rulebook adapter. It then hands the rulebook to SCALAR's existing skill generation, planner, reinforcement-learning loop, checkpointing, and evaluator. The same procedure runs for static frames, recorded play, real-game probes, and imported world-model probes.

Evidence comes from **Crafter**. Training and evaluation use **Craftax-Classic**, the simulator supported by SCALAR. Report these as transfer experiments from Crafter evidence to Craftax-Classic policy learning. The games share a crafting progression, and differences in mechanics can affect how a rulebook transfers.

## Setup

Run from the repository root with Python 3.11–3.13. The SCALAR checkout must contain `scalar/loop.py` and `scalar/eval.py`. These are available on the fetched `origin/main` at `ddd2c14`. Either bring that main revision into your branch or use a separate checkout and pass `--scalar-root /path/to/checkout/SCALAR`.

```bash
python3.11 -m venv Comparison_Conditions/.venv
source Comparison_Conditions/.venv/bin/activate
python -m pip install -r Comparison_Conditions/requirements.txt -r SCALAR/requirements.txt
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -m Comparison_Conditions check
python -m unittest -v Comparison_Conditions.test_comparison Comparison_Conditions.paper.test_report
```

With a separate SCALAR checkout, install its requirements file instead. Configure the shared VLM adapter and model and the SCALAR text endpoint in a copy of `configs/smoke.json` or `configs/full.json`. The VLM adapter in the supplied configs is a contributor-integration stub.

## Run and resume

```bash
config=Comparison_Conditions/configs/smoke.json
runs=Comparison_Conditions/runs
for condition in static recorded real-probes; do
  python -m Comparison_Conditions run --config "$config" \
    --out "$runs/$condition" --condition "$condition"
done
```

Pass `--stage evidence` or `--stage rulebook` to run those stages independently. Use `--stage proposals` to ask the native SCALAR loop to stop before training, or `--stage train` to continue from the saved SCALAR state. Resubmit the same command after an interruption. Each condition, training seed, and frame cap owns its own native SCALAR run directory and checkpoint. Previously saved comparison-run metadata and PyTorch checkpoints belong to the earlier Crafter trainer. Use fresh output directories for the SCALAR backend.

```bash
python -m Comparison_Conditions run --config "$config" --out "$runs/static" \
  --condition static --stage evaluate --seed 201 --budget 8
```

For a world-model run, set `evidence.real_probe_manifest` to the real-probe manifest before starting the compared runs, then pass the predictions directory.

```bash
python -m Comparison_Conditions run --config "$config" --out "$runs/world-model" \
  --condition world-model --world-model-input "$runs/export"
python -m Comparison_Conditions compare "$runs/static" "$runs/recorded" "$runs/real-probes" "$runs/world-model"
```

## OSCAR

Reuse the team SIF and `oscar/submit.sh`. Install both requirements files into a persistent virtual environment accessible from the job, and use the same SCALAR source and dependency versions across all conditions. Inside the container the repo is mounted at `/app`. The following example assumes `$REAI_RUN_DIR/comparison-env` contains the dependencies and the checkout has the loop and evaluator. If SCALAR is in another checkout, bind it and pass `--scalar-root`. SCALAR's native OSCAR serving scripts can provide the text endpoint.

```bash
export PYTHONHASHSEED=0
for condition in static recorded real-probes; do
  oscar/submit.sh -n "comparison-$condition" -g 0 -c 4 -m 16G -t 24:00:00 \
    --run-dir "$COMPARISON_OSCAR_RUN" -- bash -c '
      "$REAI_RUN_DIR/comparison-env/bin/python" -m Comparison_Conditions run \
        --condition "$1" --config Comparison_Conditions/configs/full.json \
        --out "$REAI_RUN_DIR/$1"
    ' bash "$condition"
done
```

For world-model evidence on OSCAR, point `evidence.real_probe_manifest` to the job-visible absolute path and pass the job-visible `--world-model-input` directory. Use the same job directory on resume.

## Contributor interfaces

The rulebook adapter is a Python callable configured as `module:function`. It receives keyword arguments `examples` (the path to the public `examples.json`) and `settings` (the shared inference settings). It returns `{"rulebook": "...", "calls": [{"prompt": ..., "response": ...}], "usage": {...}}`. Include the actual model ID, usage and request settings when the service exposes them. Provide the same inference and consolidation code for every input format. Adapt only the formatting instructions. Read images relative to the supplied manifest. Supply evidence-derived observations without injecting external game rules or privileged achievement labels. The existing VLM training and skill proposer scripts do not supply this contract. This runner calls inference only.

The public manifest is a JSON list. A static entry contains `image` only. A recorded entry contains `frames` and `actions` with one more frame than actions. Action `i` takes frame `i` to frame `i+1`. A probe entry contains `before` and `outcomes`, where each outcome has `action` and `after`. Action labels are the official Crafter labels.

The private real-probe manifest links each public index to an evidence seed, anchor step and hashed history NPZ. Each NPZ has `observations` from reset through the anchor, `actions` taken between them and `candidate_actions`. Feed each history to the world model, predict each candidate independently and export examples in public-index order with the same action labels and branch order. Under the export directory, write `public/examples.json` and its 64×64 RGB PNGs, and `provenance.json` with `anchor_manifest_sha256` (SHA-256 of the real-probe manifest) and `model_checkpoint` (stable checkpoint identifier). Use the actual final history frame as `before`. The runner checks the contract and re-encodes the images. The adapter should send the image content and action labels without including host paths. The exporter owns prediction correctness.

## Experimental controls and paper outputs

- The three real evidence conditions use shared seeds and uniformly random real actions to select starting observations. Probe branches copy the full state and RNG, and copy-based continuations are checked against the live game. Recorded clips preserve episode boundaries. The world-model importer checks that candidate branches start from the corresponding real observation and use the same action labels.
- SCALAR learns a plan for the same target, stone, in every condition. Its policy observes its native Craftax-Classic symbolic inputs. The wrapper withholds achievement flags from SCALAR prompts and generated rewards while keeping native skill validation and reward compilation. Trajectory-based revisions, survival interrupts, and assisted frontier resets are disabled uniformly. SCALAR can still invoke its native proposal repair when planning fails.
- The configured training caps apply **per skill**. Each plotted point comes from an independent native run at that cap. Identical model requests reuse the condition’s shared SCALAR cache across seeds and caps. SCALAR can graduate a skill early or stop when a skill fails to graduate, and different proposals can lead to plans with different numbers of skills. The CSV records actual native training frames alongside the cap. These points are budget sweeps, rather than checkpoints on a single continued learning curve.
- SCALAR evaluates the generated stone plan from fresh worlds. The headline result is completion of that plan according to SCALAR's native evaluator. The four milestone columns report the fraction of those same episodes that unlocked each achievement. Native evaluation exposes marginal unlock rates, so the report cannot infer the fraction that unlocked all four milestones in order or isolated per-skill success.
- Native SCALAR artifacts live at `seed-<seed>/cap-<frames>/`. The comparison adds `comparison_result.json`, including SCALAR's exit stage and available evaluation data. The runner retains stuck runs in the exported seed status.

```bash
python -m Comparison_Conditions.paper --out "$runs/paper" \
  "$runs/static" "$runs/recorded" "$runs/real-probes" "$runs/world-model"
```

The export writes `stone_plan.pdf`, `stone_plan.svg`, and `stone_plan.png`, with the per-skill frame cap on the horizontal axis. The table `skill_success.tex` presents the four milestone rates and stone-plan success at the largest cap by default. Use `--table-budget` to choose an earlier cap. `success_by_budget.csv` holds means and sample standard deviations across training seeds, and `seed_status.csv` has per-seed run status, available evaluation counts, and actual training frames. Missing evaluations remain blank.
