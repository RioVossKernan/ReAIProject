#!/bin/bash
#=============================================================================
# SLURM Job Script: Multi-GPU PPO DINO Training on Brown University Oscar CCV
#=============================================================================
#
# Multi-GPU training for DINO Vision Transformer.
# Recommended for larger models (ViT-B) or faster training.
#
# Submit with: sbatch train_dino_multigpu_oscar.sh
#
#=============================================================================

#SBATCH --job-name=ppo_dino_multigpu
#SBATCH --output=logs/ppo_dino_multigpu_%j.out
#SBATCH --error=logs/ppo_dino_multigpu_%j.err

# Request multiple high-end GPUs
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:4
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G

# Time limit
#SBATCH --time=16:00:00

# Email notifications
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@brown.edu

#=============================================================================
# Environment Setup
#=============================================================================

echo "=============================================="
echo "Multi-GPU DINO Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Start Time: $(date)"
echo "=============================================="

mkdir -p logs

# Load modules
module purge
module load python/3.11.0
module load cuda/12.1.1
module load cudnn/8.9.1
module load openmpi/4.1.4

# Activate environment
source ~/envs/crafter_env/bin/activate

# Environment variables
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=1
export TORCH_HOME="${HOME}/.cache/torch"

# NCCL settings
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=^lo,docker0

# Distributed training settings
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500

# Print GPU info
nvidia-smi
echo ""

#=============================================================================
# Training
#=============================================================================

PROJECT_DIR="${HOME}/Reintegrating_Project_PX"
cd $PROJECT_DIR

EXPERIMENT_NAME="ppo_dino_multigpu_${SLURM_JOB_ID}"
CHECKPOINT_DIR="checkpoints/${EXPERIMENT_NAME}"
mkdir -p $CHECKPOINT_DIR

NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "Training with $NUM_GPUS GPUs"

# Use ViT-B for multi-GPU (more capacity)
DINO_MODEL="dino_vitb16"

# Pre-download model
python -c "
import torch
print('Pre-downloading DINO model: $DINO_MODEL')
model = torch.hub.load('facebookresearch/dino:main', '$DINO_MODEL', pretrained=True)
print('Done!')
"

# Launch distributed training
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=$NUM_GPUS \
    ppo_crafter_dino_gpu.py \
    --total-timesteps 2000000 \
    --learning-rate 1e-4 \
    --n-steps 128 \
    --n-envs 4 \
    --n-epochs 4 \
    --dino-model $DINO_MODEL \
    --freeze-backbone \
    --unfreeze-after 300000 \
    --checkpoint-dir $CHECKPOINT_DIR \
    --experiment-name $EXPERIMENT_NAME \
    --log-interval 10 \
    --save-interval 100 \
    --seed $SLURM_JOB_ID

EXIT_CODE=$?

echo ""
echo "=============================================="
echo "Training completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=============================================="

exit $EXIT_CODE
