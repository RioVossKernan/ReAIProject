# SLURM Training Scripts for Brown University Oscar CCV

This directory contains SLURM job scripts for training PPO agents on Brown University's Oscar CCV cluster.

## Quick Start

### 1. Setup Environment (First Time Only)

```bash
# SSH to Oscar
ssh your_username@ssh.ccv.brown.edu

# Navigate to project directory
cd ~/Reintegrating_Project_PX

# Run setup script
chmod +x slurm/setup_oscar_env.sh
./slurm/setup_oscar_env.sh
```

### 2. Configure Email Notifications

Edit the SLURM scripts to add your email:
```bash
#SBATCH --mail-user=your_email@brown.edu
```

### 3. Submit Training Jobs

```bash
# Activate environment
source ~/activate_crafter.sh

# Navigate to project
cd ~/Reintegrating_Project_PX

# Submit jobs
sbatch slurm/train_cnn_oscar.sh           # Single GPU CNN
sbatch slurm/train_dino_oscar.sh          # Single GPU DINO
sbatch slurm/train_cnn_multigpu_oscar.sh  # Multi-GPU CNN
sbatch slurm/train_dino_multigpu_oscar.sh # Multi-GPU DINO
```

## Available Scripts

| Script | Description | GPUs | Approx. Time |
|--------|-------------|------|--------------|
| `train_cnn_oscar.sh` | PPO with CNN backbone | 1 | 4-6 hours |
| `train_cnn_multigpu_oscar.sh` | PPO with CNN (distributed) | 4 | 2-3 hours |
| `train_dino_oscar.sh` | PPO with DINO ViT | 1 | 12-24 hours |
| `train_dino_multigpu_oscar.sh` | PPO with DINO ViT (distributed) | 4 | 6-12 hours |

## GPU Partitions on Oscar

| Partition | GPU Types | VRAM | Use Case |
|-----------|-----------|------|----------|
| `gpu` | V100, RTX 8000 | 16-32 GB | CNN training |
| `gpu-he` | A100 | 40-80 GB | DINO training (recommended) |

## Monitoring Jobs

```bash
# Check job status
squeue -u $USER

# View job details
scontrol show job <job_id>

# Cancel a job
scancel <job_id>

# View job output in real-time
tail -f logs/ppo_cnn_<job_id>.out

# Check GPU utilization (on compute node)
nvidia-smi
```

## Customizing Training

### CNN Training Parameters

Edit `train_cnn_oscar.sh`:

```bash
TOTAL_TIMESTEPS=1000000  # Total training steps
LEARNING_RATE=2.5e-4     # Learning rate
N_STEPS=256              # Steps per rollout
N_ENVS=8                 # Parallel environments
BATCH_SIZE=256           # Batch size
```

### DINO Training Parameters

Edit `train_dino_oscar.sh`:

```bash
DINO_MODEL="dino_vits16"  # Model: dino_vits16, dino_vits8, dino_vitb16, dino_vitb8
FREEZE_BACKBONE=true      # Freeze pretrained weights initially
UNFREEZE_AFTER=200000     # Steps before fine-tuning backbone
```

### DINO Model Variants

| Model | Dimensions | VRAM Required | Speed |
|-------|------------|---------------|-------|
| `dino_vits16` | 384 | ~8 GB | Fastest |
| `dino_vits8` | 384 | ~12 GB | Fast |
| `dino_vitb16` | 768 | ~16 GB | Slow |
| `dino_vitb8` | 768 | ~24 GB | Slowest |

## Resource Requests

### For CNN Training
```bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
```

### For DINO Training
```bash
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
```

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size or number of environments:
```bash
N_ENVS=4        # Reduce from 8
BATCH_SIZE=128  # Reduce from 256
```

For DINO, enable gradient checkpointing (default) or use smaller model:
```bash
DINO_MODEL="dino_vits16"  # Use smallest variant
```

### Job Not Starting

Check queue status:
```bash
squeue -u $USER
showq -o
```

Try a different partition:
```bash
#SBATCH --partition=gpu  # Instead of gpu-he
```

### CUDA Errors

Ensure modules are loaded:
```bash
module load cuda/12.1.1
module load cudnn/8.9.1
```

### DINO Download Fails

Pre-download weights before submitting job:
```bash
source ~/activate_crafter.sh
python -c "import torch; torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True)"
```

## Output Files

Training outputs are saved to:
```
checkpoints/
├── <experiment_name>/
│   ├── <experiment_name>_update_100.pt
│   ├── <experiment_name>_update_200.pt
│   ├── <experiment_name>_final.pt
│   ├── <experiment_name>_curves.png
│   └── <experiment_name>_history.json
```

Logs are saved to:
```
logs/
├── ppo_cnn_<job_id>.out
├── ppo_cnn_<job_id>.err
├── ppo_dino_<job_id>.out
└── ppo_dino_<job_id>.err
```

## Oscar Documentation

- [Oscar User Guide](https://docs.ccv.brown.edu/oscar/)
- [SLURM Documentation](https://docs.ccv.brown.edu/oscar/submitting-jobs/batch)
- [GPU Resources](https://docs.ccv.brown.edu/oscar/gpu-computing/)
