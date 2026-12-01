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
