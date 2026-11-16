#!/bin/bash
#=============================================================================
# SLURM Job Script: PPO DINO Training on Brown University Oscar CCV
#=============================================================================
#
# DINO (Vision Transformer) requires more GPU memory than CNN.
# Recommended: V100 (32GB) or A100 (40GB/80GB)
#
# Submit with: sbatch train_dino_oscar.sh
#
#=============================================================================

#SBATCH --job-name=ppo_dino_crafter
#SBATCH --output=logs/ppo_dino_%j.out
#SBATCH --error=logs/ppo_dino_%j.err

# Use high-end GPU partition for more VRAM
# Options: gpu, gpu-he (for A100s)
#SBATCH --partition=gpu-he

# Request GPU with sufficient memory
# DINO ViT-S: ~8GB VRAM
# DINO ViT-B: ~16GB VRAM
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100

# CPU and Memory (DINO needs more)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G

# Time limit (DINO is slower than CNN)
#SBATCH --time=24:00:00

# Email notifications
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@brown.edu

#=============================================================================
# Environment Setup
#=============================================================================

echo "=============================================="
echo "DINO Vision Transformer Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=============================================="

mkdir -p logs

# Load modules
module purge
module load python/3.11.0
module load cuda/12.1.1
module load cudnn/8.9.1

# Activate environment
source ~/envs/crafter_env/bin/activate

# Environment variables
export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=1

# Cache directory for DINO model weights
export TORCH_HOME="${HOME}/.cache/torch"
mkdir -p $TORCH_HOME

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi
echo ""
echo "GPU Memory:"
nvidia-smi --query-gpu=memory.total,memory.free --format=csv
echo ""

# Print environment info
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda)')"
echo ""

#=============================================================================
# Training Configuration
#=============================================================================

PROJECT_DIR="${HOME}/Reintegrating_Project_PX"
cd $PROJECT_DIR

EXPERIMENT_NAME="ppo_dino_crafter_oscar_${SLURM_JOB_ID}"
CHECKPOINT_DIR="checkpoints/${EXPERIMENT_NAME}"
mkdir -p $CHECKPOINT_DIR

# DINO Model selection
# Options: dino_vits16, dino_vits8, dino_vitb16, dino_vitb8
# vits16: Fastest, least memory (~8GB)
# vitb8: Most accurate, most memory (~24GB)
DINO_MODEL="dino_vits16"

# Training hyperparameters (adjusted for DINO)
TOTAL_TIMESTEPS=1000000
LEARNING_RATE=1e-4
N_STEPS=128  # Smaller due to memory
N_ENVS=4     # Fewer envs due to memory
N_EPOCHS=4

# Backbone fine-tuning schedule
FREEZE_BACKBONE=true
UNFREEZE_AFTER=200000  # Unfreeze after 200k steps

echo "=============================================="
echo "Training Configuration:"
echo "  DINO Model: $DINO_MODEL"
echo "  Total Timesteps: $TOTAL_TIMESTEPS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  N Steps: $N_STEPS"
echo "  N Envs: $N_ENVS"
echo "  Freeze Backbone: $FREEZE_BACKBONE"
echo "  Unfreeze After: $UNFREEZE_AFTER steps"
echo "=============================================="
echo ""

#=============================================================================
# Pre-download DINO Weights
#=============================================================================

echo "Pre-downloading DINO model weights..."
python -c "
import torch
print('Downloading DINO model: $DINO_MODEL')
model = torch.hub.load('facebookresearch/dino:main', '$DINO_MODEL', pretrained=True)
print('DINO model downloaded successfully!')
"
echo ""

#=============================================================================
# Run Training
#=============================================================================

echo "Starting DINO training..."
echo ""

FREEZE_FLAG=""
if [ "$FREEZE_BACKBONE" = true ]; then
    FREEZE_FLAG="--freeze-backbone"
fi

python ppo_crafter_dino_gpu.py \
    --total-timesteps $TOTAL_TIMESTEPS \
    --learning-rate $LEARNING_RATE \
    --n-steps $N_STEPS \
    --n-envs $N_ENVS \
    --n-epochs $N_EPOCHS \
    --dino-model $DINO_MODEL \
    $FREEZE_FLAG \
    --unfreeze-after $UNFREEZE_AFTER \
    --checkpoint-dir $CHECKPOINT_DIR \
    --experiment-name $EXPERIMENT_NAME \
    --log-interval 10 \
    --save-interval 100 \
    --seed $SLURM_JOB_ID

EXIT_CODE=$?

#=============================================================================
# Post-Training
#=============================================================================

echo ""
echo "=============================================="
echo "Training completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo ""
echo "Results saved to: $CHECKPOINT_DIR"
echo "=============================================="

# Print final GPU utilization stats
nvidia-smi

exit $EXIT_CODE
