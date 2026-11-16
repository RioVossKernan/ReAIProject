# Crafter World Model Video Generation

Generate synthetic gameplay videos using the trained Crafter v3 world model. The world model "imagines" gameplay by rolling out its learned dynamics without interacting with the actual environment.

## Prerequisites

### Dependencies

```bash
pip install torch numpy imageio imageio-ffmpeg opencv-python crafter
```

### Required Files

- **World Model Checkpoint**: `checkpoints/crafter_lite/model_final.pt` (~35 MB)
- **PPO Policy Checkpoint** (optional): `checkpoints/ppo_crafter_checkpoint_*.pt`

## Quick Start

Generate 5 videos with 100 frames each using the biased exploration policy:

```bash
python generate_world_model_videos.py --num_videos 5 --horizon 100
```

Output videos are saved to `generated_videos/` directory.

## Usage

### Basic Generation

```bash
# Default: 5 videos, 100 frames, biased policy
python generate_world_model_videos.py

# Custom number of videos and frames
python generate_world_model_videos.py --num_videos 10 --horizon 200
```

### Policy Options

The script supports three action selection policies:

| Policy | Description | Use Case |
|--------|-------------|----------|
| `biased` | Favors movement and interaction actions | Default, visually interesting |
| `random` | Uniform random actions | Baseline comparison |
| `ppo` | Trained PPO policy | Intelligent gameplay |

```bash
# Random policy
python generate_world_model_videos.py --policy random

# Biased exploration (default)
python generate_world_model_videos.py --policy biased

# Trained PPO policy
python generate_world_model_videos.py --policy ppo --ppo_checkpoint checkpoints/ppo_crafter_checkpoint_780.pt
```

### Output Settings

```bash
# Custom output directory and filename prefix
python generate_world_model_videos.py --output_dir my_videos --prefix experiment1

# Adjust frame rate and resolution
python generate_world_model_videos.py --fps 15 --frame_size 512
```

### Full Example

```bash
python generate_world_model_videos.py \
    --num_videos 10 \
    --horizon 150 \
    --policy ppo \
    --ppo_checkpoint checkpoints/ppo_crafter_checkpoint_780.pt \
    --output_dir s3_upload_videos \
    --prefix crafter_v3 \
    --fps 10 \
    --frame_size 256 \
    --seed 42
```

## Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | `checkpoints/crafter_lite/model_final.pt` | Path to world model checkpoint |
| `--device` | `auto` | Device: `auto`, `cpu`, or `cuda` |
| `--num_videos` | `5` | Number of videos to generate |
| `--horizon` | `100` | Frames per video |
| `--fps` | `10` | Output video frame rate |
| `--frame_size` | `256` | Output frame size (square) |
| `--policy` | `biased` | Policy type: `random`, `biased`, `ppo` |
| `--ppo_checkpoint` | `checkpoints/ppo_crafter_checkpoint_780.pt` | PPO checkpoint path |
| `--deterministic` | `False` | Use deterministic action selection |
| `--output_dir` | `generated_videos` | Output directory |
| `--prefix` | `crafter_imagined` | Filename prefix |
| `--seed` | `42` | Random seed |
| `--use_env_seed` | `False` | Use real Crafter observation as seed |

## Uploading to Amazon S3

### Prerequisites

1. Install AWS CLI:
   ```bash
   pip install awscli
   ```

2. Configure AWS credentials:
   ```bash
   aws configure
   ```
   Enter your AWS Access Key ID, Secret Access Key, and preferred region.

### Upload Commands

```bash
# Upload all videos to S3 bucket
aws s3 cp generated_videos/ s3://your-bucket-name/crafter-videos/ --recursive

# Upload with specific prefix
aws s3 cp generated_videos/ s3://your-bucket-name/experiments/run1/ --recursive

# Sync (only upload new/changed files)
aws s3 sync generated_videos/ s3://your-bucket-name/crafter-videos/

# Upload with public read access
aws s3 cp generated_videos/ s3://your-bucket-name/public-videos/ --recursive --acl public-read
```

### Verify Upload

```bash
# List uploaded files
aws s3 ls s3://your-bucket-name/crafter-videos/

# Get file count and total size
aws s3 ls s3://your-bucket-name/crafter-videos/ --recursive --summarize
```

### Generate Pre-signed URLs (for sharing)

```bash
# Generate URL valid for 1 hour
aws s3 presign s3://your-bucket-name/crafter-videos/video.mp4 --expires-in 3600
```

## Output File Naming

Videos are named with the following pattern:
```
{prefix}_{timestamp}_vid{index}_h{horizon}.mp4
```

Example: `crafter_imagined_20261116T120144_vid000_h100.mp4`

- `prefix`: Custom prefix (default: `crafter_imagined`)
- `timestamp`: Generation time (YYYYMMDDTHHMMSS)
- `index`: Video index (000, 001, ...)
- `horizon`: Number of frames

## Technical Details

### World Model Architecture

The Crafter v3 world model (~2.97M parameters) consists of:

| Component | Parameters | Description |
|-----------|------------|-------------|
| Encoder | ~0.5M | CNN: 64x64 RGB to 2048-dim embedding |
| RSSM | ~1.5M | Recurrent state-space model (256 deter, 16x16 stoch) |
| Decoder | ~0.5M | Transposed CNN: latent to 64x64 RGB |
| Heads | ~0.2M | Reward and continuation prediction |

### Video Generation Process

1. Initialize RSSM state (zero or from encoded observation)
2. For each frame:
   - Get action from policy based on current latent state
   - Predict next state using RSSM dynamics (imagination)
   - Decode latent state to RGB observation
3. Save frames as MP4 using imageio-ffmpeg

### Performance

- **CPU**: ~1-2 seconds per frame
- **GPU (CUDA)**: ~0.1-0.2 seconds per frame

For large batches, use GPU acceleration:
```bash
python generate_world_model_videos.py --device cuda --num_videos 100
```

## Troubleshooting

### "Model checkpoint not found"

Ensure the world model is trained and saved:
```bash
python train_crafter_lite.py --num_updates 1000 --save_path checkpoints/crafter_lite
```

### "imageio-ffmpeg not found"

Install the ffmpeg plugin:
```bash
pip install imageio-ffmpeg
```

### "CUDA out of memory"

Reduce batch size or use CPU:
```bash
python generate_world_model_videos.py --device cpu
```

### Videos look blurry or static

The world model may need more training. Check the training loss and try:
- Training for more updates
- Using a different random seed
- Using the PPO policy for more coherent actions

## License

This project is part of the Crafter World Model research. See the main project LICENSE for details.
