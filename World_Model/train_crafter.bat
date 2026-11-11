@echo off
REM DreamerV3 Crafter Training Script for Windows
REM Usage: train_crafter.bat [additional arguments]

echo ============================================================
echo DreamerV3 Crafter Training
echo ============================================================

REM Set default environment variables
set XLA_PYTHON_CLIENT_PREALLOCATE=false
set XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

REM Run the finetuning script
python finetune_dreamerv3_crafter.py %*

echo ============================================================
echo Training finished!
echo ============================================================
pause
