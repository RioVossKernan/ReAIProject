#!/usr/bin/env python
"""
Quick-start script for training DreamerV3 world model on Crafter.

This script provides sensible defaults for long-horizon training.

Usage:
    python run_training.py                    # Default: 1M steps
    python run_training.py --steps 5000000    # 5M steps
    python run_training.py --quick            # Quick test (10K steps)
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_crafter_world_model import main as train_main
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train DreamerV3 on Crafter")

    parser.add_argument('--steps', type=int, default=1_000_000,
                        help='Total training steps (default: 1M)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test mode (10K steps)')
    parser.add_argument('--output', type=str, default='dreamerv3_crafter_world_model.pt',
                        help='Output model path')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto/cpu/cuda)')

    args = parser.parse_args()

    # Build command line arguments for main training script
    train_args = [
        '--total_steps', str(10000 if args.quick else args.steps),
        '--save_path', args.output,
        '--device', args.device,
    ]

    if args.quick:
        # Reduce prefill and training for quick test
        train_args.extend([
            '--prefill_steps', '1000',
            '--collect_interval', '1000',
            '--updates_per_collect', '100',
            '--save_interval', '5000',
        ])

    # Override sys.argv
    sys.argv = ['train_crafter_world_model.py'] + train_args

    # Run training
    print("="*60)
    print("DreamerV3 World Model Training on Crafter")
    print("="*60)
    print(f"Steps: {10000 if args.quick else args.steps:,}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print("="*60)
    print()

    train_main()


if __name__ == "__main__":
    main()
