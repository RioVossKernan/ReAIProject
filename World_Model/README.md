A Reinforcement Learning and World Model Training Project for the Crafter environment using DreamerV3 architecture.

## Overview

This project combines multiple AI/ML components:
- **Crafter Environment**: A 2D survival game benchmark for evaluating agent capabilities
- **DreamerV3 World Models**: State-space models for learning environment dynamics from visual observations
- **Lightweight Implementations**: GPU/CPU-optimized training variants for resource-constrained environments

## Project Structure

```
Reintegrating_Project_PX/
├── crafter-main/                    # Official Crafter environment package
├── dreamerv3-main/                  # Official DreamerV3 implementation
├── configs/                         # Configuration files
├── checkpoints/                     # Saved model weights
├── logdir/                          # Training logs
└── [Training Scripts]               # Main entry points (see below)
```

## File Descriptions

### Main Training Scripts

| File | Description |
|------|-------------|
| `run_training.py` | Quick-start wrapper script with sensible defaults |
| `train_crafter_lite.py` | GPU-accelerated lightweight training (recommended for modern hardware) |
| `train_crafter_world_model.py` | Full DreamerV3 world model training on Crafter |
| `finetune_dreamerv3_crafter.py` | Official DreamerV3 finetuning with JAX backend |
| `train_crafter.bat` | Windows batch script for training |

### Model Architecture

| File | Description |
|------|-------------|
| `dreamerv3_world_model.py` | Full DreamerV3 implementation with encoder/decoder/RSSM (~14M params) |
| `crafter_world_model_lite.py` | Lightweight variant (~2.7M params) for faster training |

### Data Management

| File | Description |
|------|-------------|
| `crafter_dataset.py` | Dataset loading from replay buffers, NPZ files, or live collection |
| `replay_buffer.py` | Episode/trajectory storage and sequence sampling |

### Configuration

| File | Description |
|------|-------------|
| `configs/cpu_lite.yaml` | Lightweight CPU/GPU training configuration |

### Crafter Environment (`crafter-main/`)

| File | Description |
|------|-------------|
| `crafter/engine.py` | Core game engine |
| `crafter/env.py` | OpenAI Gym interface |
| `crafter/objects.py` | Game objects and entities |
| `crafter/worldgen.py` | Procedural world generation |
| `crafter/run_gui.py` | Interactive GUI runner |

## Installation

### Requirements

Install base dependencies:
```bash
pip install -r requirements.txt
```

For DreamerV3 with JAX backend:
```bash
pip install -r requirements_dreamerv3.txt
```

### Dependencies

**Base Requirements:**
- torch >= 2.0.0
- numpy >= 1.24.0
- tqdm >= 4.65.0
- crafter >= 1.8.0

## How to Run

### Option 1: Quick Start (Recommended)
```bash
python run_training.py
```
Uses default settings: 1M steps with automatic device detection.

### Option 2: Lightweight Training
```bash
# With configuration file
python train_crafter_lite.py --config configs/cpu_lite.yaml

# With custom parameters
python train_crafter_lite.py --num_updates 10000 --batch_size 16 --device cuda
```

### Option 3: Full DreamerV3 Training (PyTorch)
```bash
python train_crafter_world_model.py --total_steps 1000000 --save_path dreamerv3_crafter.pt
```

### Option 4: Official DreamerV3 with JAX
```bash
python finetune_dreamerv3_crafter.py
```

### Option 5: Windows Batch Script
```bash
train_crafter.bat
```

### Play Crafter Manually
```bash
cd crafter-main
python -m crafter.run_gui
```

## Recording Clips for the VLM

| Script | Clips start | Frames |
|---|---|---|
| `record_clips.py` | where a DreamerV3 policy takes the game, from each episode's start | real |
| `record_state_clips.py` | in a uniformly sampled game state (below) | real |
| `dream_clips.py` | at real states, then imagined by the world model | dreamed |

`record_state_clips.py` covers the whole game evenly instead of only what a
policy reaches. Each clip starts in a state drawn by `crafter_states.py`,
uniform over progress stage (bare hands to diamonds), vitals, time of day,
terrain in view (forest, lake, cave, visible iron/diamond/lava, ...), nearby
table/furnace and creature. The state is built by editing Crafter at a real
matching spot in a generated world, so terrain is never painted. A random
policy (or `--policy=dreamer`) then plays for 2 seconds.

```bash
python World_Model/record_state_clips.py --out=state_clips --clips=2000 --seed=0
```

`clips/` holds the public MP4s and action sidecars. `private/` holds each
clip's sampled state and per-frame inventory, position and achievements: ground
truth for checking, never for the VLM. `coverage.json` counts every factor
value. Use a different `--seed` per parallel job. Tests:
`python -m pytest -q World_Model/tests`.

### Storing clips: S3 + Neon (`clipstore/`)

Every recorder writes `batch.json` (a batch ID plus args, seed, git commit, host
and Slurm job) next to its clips. `clipstore ingest` uploads a finished folder
to S3 and indexes it in Neon Postgres. It is safe to re-run: stored clips are
skipped, so an interrupted ingest just continues.

| Neon table | One row per | Holds |
|---|---|---|
| `clip_batches` | recording run | recorder, args, seed, policy, checkpoint, git commit, action names |
| `clips` | clip | S3 keys of the MP4, sidecar and ground truth; size, sha256, fps, frames, actions, dream/real pairing, `split` |
| `clip_states` | sampled-state clip | private ground truth: stage, vitals, scene, daytime, stations, creature, achievements |
| `clip_captions` | clip and captioning setup | the VLM's notes, the drafts it voted on, the setup (model, frames, prompt flags) |

S3 layout (`clip_id` is a UUID, the same in Neon, S3 and the sidecar):
```
clips/v1/<source>/<batch_id>/<clip_id>.mp4 and .json   public: VLM input
ground-truth/v1/<batch_id>/<clip_id>.json              private: never VLM input
batches/v1/<batch_id>/batch.json, coverage.json
```
`split` (90/5/5 train/val/test) is fixed by the world a clip came from, so
clips from one world, or a dream and its real twin, never straddle splits.

Settings come from the environment or the repo's `.env`: `DATABASE_URL`,
`S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`. The
bucket's real region is detected automatically.

```bash
python -m World_Model.clipstore check        # database + S3 upload rights
python -m World_Model.clipstore init-db      # create tables (safe to re-run)
python -m World_Model.clipstore ingest state_clips/ [--delete-local]
python -m World_Model.clipstore export --split train --out train.jsonl \
    [--source sampled_state_rollout] [--where "s.stage = 'diamond'"] [--presign 86400]
python -m World_Model.clipstore fetch train.jsonl --cache videos/
```
Each `export` line is VLM-ready: `clip_id`, `video` (s3:// or presigned https),
`actions`, `action_names`, `fps`, `n_frames`, size, split and pairing.
`--with-ground-truth` adds the private state for evaluation only.

**Captions.** `clip_captions` holds one caption per clip per captioning setup
(`captions.CAPTIONER`, the Qwen3-VL-32B `sprites-vote` setup of
`.claude/skills/caption-clips`). `oscar/caption_clips.sh` captions every clip
that has none (guide: [`VLM_Model/CAPTIONING.md`](../VLM_Model/CAPTIONING.md)); the commands it
uses also work alone:
```bash
python -m World_Model.clipstore caption-status                  # captioned / pending per source
python -m World_Model.clipstore caption-prepare work/ [--shard-size 100] [--source S] [--limit N]
python -m World_Model.clipstore caption-store work/shards       # every *.notes.json under it
python -m World_Model.clipstore caption-export --out summaries.json [--source policy_rollout]
```
`caption-store` refuses notes made with another setup, and a clip keeps its
first caption, so storing again is harmless. `caption-export` writes the
`--summaries` input of `SCALAR_Rulebook_Generation/generate_scalar_rulebook.py`
(hedged lines dropped). Notes named by recording name instead of `clip_id` (the
files in `VLM_Model/eval/captions/`) are stored with `--batch <batch_id>`.

At scale on OSCAR: submit CPU jobs with distinct seeds, each recording into its
run dir and ingesting at the end (credentials via `REAI_ENV_FILE`, see
`oscar/README.md`):
```bash
for seed in $(seq 0 19); do
  oscar/submit.sh -n clips-$seed -g 0 -c 2 -m 8G -t 04:00:00 -- bash -c "
    python World_Model/record_state_clips.py --out=\$REAI_RUN_DIR/clips \
        --clips=5000 --seed=$seed &&
    python -m World_Model.clipstore ingest \$REAI_RUN_DIR/clips --delete-local"
done
```
`requirements.txt` now includes `av`, `boto3` and `psycopg`; rebuild the team
image (`oscar/build_image.sh`) before the first OSCAR run.

## Configuration Options

The `configs/cpu_lite.yaml` provides these settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| batch_size | 8 | Training batch size |
| sequence_length | 16 | Sequence length for training |
| learning_rate | 3e-4 | Optimizer learning rate |
| max_updates | 100,000 | Maximum training updates |
| prefill_steps | 10,000 | Initial random data collection |

### Model Architecture (Lightweight)
- Encoder depth: 16 (vs 32 for full DreamerV3)
- Deterministic state: 256 (vs 512)
- Stochastic state: 16x16 classes (vs 32x32)
- Total parameters: ~2.7M (vs ~14M)

## Training Time Estimates

| Updates | Approximate Time (4-core CPU) |
|---------|-------------------------------|
| 10,000 | 1-2 hours |
| 100,000 | 10-15 hours |
| 500,000 | 2-3 days |

GPU training is significantly faster.

## Output

- **Checkpoints**: Saved to `checkpoints/crafter_lite/`
- **Logs**: Saved to `logdir/` in JSON format
- **Metrics**: Loss components, episode rewards, achievement rates, training speed

## Key Components

### Crafter Environment
- 2D survival game with 17 possible actions
- 64x64x3 RGB observations
- 22 achievements to unlock (sparse reward structure)

### DreamerV3 Architecture
- **Encoder**: CNN converting images to latent vectors
- **RSSM**: Recurrent State-Space Model for predicting future states
- **Decoder**: Reconstructs observations from latents
- **Reward Predictor**: Predicts rewards
- **Continue Predictor**: Predicts episode termination

## License

See individual component directories for their respective licenses.
