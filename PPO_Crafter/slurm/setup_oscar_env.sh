#!/bin/bash
#=============================================================================
# Environment Setup Script for Brown University Oscar CCV
#=============================================================================
#
# This script sets up the Python environment for training on Oscar.
# Run this script once before submitting SLURM jobs.
#
# Usage:
#   chmod +x setup_oscar_env.sh
#   ./setup_oscar_env.sh
#
#=============================================================================

set -e  # Exit on error

echo "=============================================="
echo "Oscar CCV Environment Setup"
echo "=============================================="
echo ""

#=============================================================================
# Configuration
#=============================================================================

ENV_NAME="crafter_env"
ENV_PATH="$HOME/envs/$ENV_NAME"
PROJECT_DIR="$HOME/Reintegrating_Project_PX"
PYTHON_VERSION="3.11"

#=============================================================================
# Load Required Modules
#=============================================================================

echo "Loading modules..."
module purge
module load python/${PYTHON_VERSION}.0
module load cuda/12.1.1
module load cudnn/8.9.1
module load git/2.40.0

echo "Loaded modules:"
module list
echo ""

#=============================================================================
# Create Virtual Environment
#=============================================================================

echo "Creating virtual environment at $ENV_PATH..."

# Create envs directory if it doesn't exist
mkdir -p $HOME/envs

# Remove existing environment if present
if [ -d "$ENV_PATH" ]; then
    echo "Removing existing environment..."
    rm -rf $ENV_PATH
fi

# Create new virtual environment
python -m venv $ENV_PATH

# Activate environment
source $ENV_PATH/bin/activate

echo "Virtual environment created and activated."
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo ""

#=============================================================================
# Upgrade pip and Install Core Packages
#=============================================================================

echo "Upgrading pip and installing core packages..."
pip install --upgrade pip setuptools wheel
echo ""

#=============================================================================
# Install PyTorch with CUDA Support
#=============================================================================

echo "Installing PyTorch with CUDA 12.1 support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
echo ""

# Verify PyTorch installation
echo "Verifying PyTorch installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"
echo ""

#=============================================================================
# Install Project Dependencies
#=============================================================================

echo "Installing project dependencies..."

# Core scientific packages
pip install numpy scipy matplotlib

# Crafter game environment
pip install crafter

# Additional ML packages
pip install tqdm tensorboard

# For distributed training
pip install torch-distributed

echo ""

#=============================================================================
# Create Project Directory Structure
#=============================================================================

echo "Setting up project directory structure..."

mkdir -p $PROJECT_DIR/{checkpoints,logs,results,slurm}

# Copy SLURM scripts if they exist
if [ -f "$PROJECT_DIR/slurm/train_cnn_oscar.sh" ]; then
    chmod +x $PROJECT_DIR/slurm/*.sh
    echo "Made SLURM scripts executable."
fi

echo ""

#=============================================================================
# Download DINO Model Weights (Optional but Recommended)
#=============================================================================

echo "Pre-downloading DINO model weights..."
python -c "
import torch
print('Downloading DINO ViT-S/16...')
model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True)
print('DINO ViT-S/16 downloaded!')
print('')
print('Downloading DINO ViT-B/16...')
model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', pretrained=True)
print('DINO ViT-B/16 downloaded!')
"
echo ""

#=============================================================================
# Create Activation Script
#=============================================================================

echo "Creating activation script..."
cat > $HOME/activate_crafter.sh << 'EOF'
#!/bin/bash
# Quick activation script for Crafter environment on Oscar

module purge
module load python/3.11.0
module load cuda/12.1.1
module load cudnn/8.9.1

source $HOME/envs/crafter_env/bin/activate

echo "Crafter environment activated!"
echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
EOF

chmod +x $HOME/activate_crafter.sh
echo "Created: $HOME/activate_crafter.sh"
echo ""

#=============================================================================
# Print Summary
#=============================================================================

echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "Environment: $ENV_PATH"
echo "Project: $PROJECT_DIR"
echo ""
echo "To activate the environment:"
echo "  source $HOME/activate_crafter.sh"
echo ""
echo "To submit training jobs:"
echo "  cd $PROJECT_DIR"
echo "  sbatch slurm/train_cnn_oscar.sh      # Single GPU CNN"
echo "  sbatch slurm/train_dino_oscar.sh     # Single GPU DINO"
echo "  sbatch slurm/train_cnn_multigpu_oscar.sh   # Multi-GPU CNN"
echo "  sbatch slurm/train_dino_multigpu_oscar.sh  # Multi-GPU DINO"
echo ""
echo "To check job status:"
echo "  squeue -u \$USER"
echo ""
echo "=============================================="
