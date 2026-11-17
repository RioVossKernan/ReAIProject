#!/bin/bash
#=============================================================================
# SLURM Job Script: PPO CNN Training on Brown University Oscar CCV
#=============================================================================
#
# Submit this job with: sbatch train_cnn_oscar.sh
# Check job status with: squeue -u $USER
# Cancel job with: scancel <job_id>
#
#=============================================================================

#SBATCH --job-name=ppo_cnn_crafter
#SBATCH --output=logs/ppo_cnn_%j.out
#SBATCH --error=logs/ppo_cnn_%j.err

# Partition selection (choose one based on availability and needs)
# gpu: Standard GPU partition
# gpu-he: High-end GPU partition (A100s, etc.)
#SBATCH --partition=gpu

# GPU resources
# Request 1 GPU (can increase for multi-GPU training)
#SBATCH --gres=gpu:1

# CPU and Memory
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# Time limit (HH:MM:SS)
# Adjust based on total_timesteps (1M steps ~4-6 hours on V100)
#SBATCH --time=12:00:00

# Email notifications (optional)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@brown.edu

#=============================================================================
# Environment Setup
#=============================================================================

echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=============================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Load required modules on Oscar
module purge
module load python/3.11.0
module load cuda/12.1.1
module load cudnn/8.9.1

# Activate virtual environment
# Option 1: If using conda
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate crafter_env

# Option 2: If using virtualenv
source ~/envs/crafter_env/bin/activate

# Set environment variables for optimal GPU performance
export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Disable tokenizers parallelism warning
export TOKENIZERS_PARALLELISM=false

# Enable TF32 for better performance on Ampere GPUs
export NVIDIA_TF32_OVERRIDE=1

# Print GPU information
echo ""
echo "GPU Information:"
nvidia-smi
echo ""

# Print Python and PyTorch info
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "CUDA Version: $(python -c 'import torch; print(torch.version.cuda)')"
echo "GPU Count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo ""

#=============================================================================
# Training Configuration
#=============================================================================

# Working directory (change to your project path)
PROJECT_DIR="${HOME}/Reintegrating_Project_PX"
cd $PROJECT_DIR

# Experiment configuration
EXPERIMENT_NAME="ppo_cnn_crafter_oscar_${SLURM_JOB_ID}"
CHECKPOINT_DIR="checkpoints/${EXPERIMENT_NAME}"
mkdir -p $CHECKPOINT_DIR

# Training hyperparameters
TOTAL_TIMESTEPS=1000000
LEARNING_RATE=2.5e-4
N_STEPS=256
N_ENVS=8
BATCH_SIZE=256
N_EPOCHS=4

# Log configuration
echo "=============================================="
echo "Training Configuration:"
echo "  Experiment: $EXPERIMENT_NAME"
echo "  Total Timesteps: $TOTAL_TIMESTEPS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  N Steps: $N_STEPS"
echo "  N Envs: $N_ENVS"
echo "  Batch Size: $BATCH_SIZE"
echo "  N Epochs: $N_EPOCHS"
echo "=============================================="
echo ""

#=============================================================================
# Run Training
#=============================================================================

echo "Starting training..."
echo ""

python ppo_crafter_gpu.py \
    --total-timesteps $TOTAL_TIMESTEPS \
    --learning-rate $LEARNING_RATE \
    --n-steps $N_STEPS \
    --n-envs $N_ENVS \
    --batch-size $BATCH_SIZE \
    --n-epochs $N_EPOCHS \
    --checkpoint-dir $CHECKPOINT_DIR \
    --experiment-name $EXPERIMENT_NAME \
    --log-interval 10 \
    --save-interval 100 \
    --seed $SLURM_JOB_ID

# Capture exit code
EXIT_CODE=$?

#=============================================================================
# Post-Training
#=============================================================================

echo ""
echo "=============================================="
echo "Training completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=============================================="

# Copy results to permanent storage if needed
# cp -r $CHECKPOINT_DIR ~/results/

exit $EXIT_CODE
