"""
Train Lightweight Crafter World Model - GPU Accelerated

Optimized training script with GPU acceleration and mixed precision.

Key optimizations:
- GPU acceleration with CUDA
- Mixed precision training (AMP) for 2x speedup
- torch.compile for PyTorch 2.0+ graph optimization
- Gradient accumulation for effective larger batches
- Efficient checkpointing

Usage:
    python train_crafter_lite.py --config configs/cpu_lite.yaml
    python train_crafter_lite.py --num_updates 10000 --batch_size 16 --device cuda
"""

import argparse
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from crafter_world_model_lite import CrafterWorldModelLite
from crafter_dataset import (
    CrafterDataset, CrafterDataLoader, CrafterConfig,
    collect_random_data, create_dataset_from_buffer
)


def load_config(config_path: Optional[str]) -> Dict:
    """Load configuration from YAML file."""
    default_config = {
        # Model
        'encoder_depth': 16,
        'deter_size': 256,
        'stoch_size': 16,
        'num_classes': 16,
        'hidden_size': 256,
        'action_embed_dim': 64,

        # Training
        'batch_size': 16,  # Larger batch for GPU
        'sequence_length': 16,
        'gradient_accumulation': 2,  # Reduced since GPU handles larger batches
        'learning_rate': 3e-4,
        'weight_decay': 1e-5,
        'max_grad_norm': 100.0,
        'num_updates': 1000,

        # Data
        'prefill_steps': 10000,
        'collect_interval': 5000,

        # Logging & Saving
        'log_interval': 100,
        'save_interval': 10000,
        'save_path': 'checkpoints/crafter_lite',

        # Device & Optimizations
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_threads': 4,
        'use_compile': True,  # Enable by default for PyTorch 2.0+
        'use_amp': True,  # Mixed precision training
    }

    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            user_config = yaml.safe_load(f)
        default_config.update(user_config)

    return default_config


class GPUAcceleratedTrainer:
    """
    GPU-accelerated training for Crafter world model.

    Features:
    - GPU acceleration with CUDA
    - Mixed precision training (AMP) for ~2x speedup
    - Gradient accumulation for effective larger batches
    - Efficient memory management
    - Progress tracking and checkpointing
    """

    def __init__(
        self,
        model: CrafterWorldModelLite,
        dataset: CrafterDataset,
        config: Dict,
    ):
        self.config = config
        self.dataset = dataset

        # Device setup
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        print(f"Using device: {self.device}")

        # Move model to device
        self.model = model.to(self.device)

        # Mixed precision setup
        self.use_amp = config.get('use_amp', True) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        if self.use_amp:
            print("Mixed precision training (AMP) enabled")

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            eps=1e-5,
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config.get('scheduler_period', 10000),
            T_mult=2,
        )

        # Data loader with device
        self.loader = CrafterDataLoader(
            dataset,
            batch_size=config['batch_size'],
            sequence_length=config['sequence_length'],
            device=self.device,
        )

        # Training state
        self.update_count = 0
        self.accumulated_losses = defaultdict(float)
        self.best_loss = float('inf')

    def train_step(self) -> Dict[str, float]:
        """
        Single training step with gradient accumulation and AMP.

        Returns:
            Dictionary of average losses
        """
        self.model.train()

        total_losses = defaultdict(float)
        accum_steps = self.config['gradient_accumulation']

        for _ in range(accum_steps):
            batch = self.loader.sample()

            # Mixed precision forward pass
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    losses = self.model.compute_loss(
                        obs=batch['obs'],
                        action=batch['action'],
                        reward=batch['reward'],
                        is_first=batch['is_first'],
                        is_terminal=batch['is_terminal'],
                    )
                    loss = losses['total'] / accum_steps

                # Scaled backward pass
                self.scaler.scale(loss).backward()
            else:
                losses = self.model.compute_loss(
                    obs=batch['obs'],
                    action=batch['action'],
                    reward=batch['reward'],
                    is_first=batch['is_first'],
                    is_terminal=batch['is_terminal'],
                )
                loss = losses['total'] / accum_steps
                loss.backward()

            for k, v in losses.items():
                total_losses[k] += v.item() / accum_steps

        # Gradient clipping and optimizer step
        if self.use_amp:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['max_grad_norm']
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['max_grad_norm']
            )
            self.optimizer.step()

        self.optimizer.zero_grad()
        self.scheduler.step()

        self.update_count += 1
        return dict(total_losses)

    def train(
        self,
        num_updates: int,
        log_interval: int = 100,
        save_interval: int = 1000,
        save_path: str = 'checkpoints',
        callback=None,
    ) -> Dict[str, float]:
        """
        Main training loop.

        Args:
            num_updates: Total gradient updates
            log_interval: Log every N updates
            save_interval: Save checkpoint every N updates
            save_path: Directory for checkpoints
            callback: Optional callback function(update, losses)

        Returns:
            Final loss dictionary
        """
        os.makedirs(save_path, exist_ok=True)

        start_time = time.time()
        running_losses = defaultdict(float)

        progress = tqdm(range(num_updates), desc="Training")

        for update in progress:
            losses = self.train_step()

            for k, v in losses.items():
                running_losses[k] += v

            # Logging
            if (update + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                updates_per_sec = (update + 1) / elapsed

                avg_losses = {k: v / log_interval for k, v in running_losses.items()}

                # Update progress bar
                progress.set_postfix({
                    'loss': f"{avg_losses['total']:.4f}",
                    'recon': f"{avg_losses['recon']:.4f}",
                    'kl': f"{avg_losses['kl']:.4f}",
                    'speed': f"{updates_per_sec:.1f}/s",
                })

                # Optional callback
                if callback:
                    callback(update + 1, avg_losses)

                running_losses = defaultdict(float)

            # Checkpointing
            if (update + 1) % save_interval == 0:
                checkpoint_path = os.path.join(save_path, f'model_{update + 1}.pt')
                self.save_checkpoint(checkpoint_path)

                # Track best model
                if losses['total'] < self.best_loss:
                    self.best_loss = losses['total']
                    best_path = os.path.join(save_path, 'model_best.pt')
                    self.save_checkpoint(best_path)

        # Final save
        final_path = os.path.join(save_path, 'model_final.pt')
        self.save_checkpoint(final_path)

        return dict(losses)

    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'update_count': self.update_count,
            'best_loss': self.best_loss,
            'config': self.config,
        }
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.update_count = checkpoint.get('update_count', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        print(f"Loaded checkpoint from {path} (update {self.update_count})")


def main():
    parser = argparse.ArgumentParser(
        description="Train Lightweight Crafter World Model on CPU"
    )

    # Config
    parser.add_argument('--config', type=str, default=None,
                        help='Path to YAML config file')

    # Model (override config)
    parser.add_argument('--deter_size', type=int, default=None)
    parser.add_argument('--stoch_size', type=int, default=None)
    parser.add_argument('--num_classes', type=int, default=None)

    # Training (override config)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--sequence_length', type=int, default=None)
    parser.add_argument('--gradient_accumulation', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--num_updates', type=int, default=None)

    # Data
    parser.add_argument('--buffer_path', type=str, default=None,
                        help='Path to existing replay buffer')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Path to existing dataset')
    parser.add_argument('--prefill_steps', type=int, default=None,
                        help='Steps to collect before training')

    # Saving
    parser.add_argument('--save_path', type=str, default=None)
    parser.add_argument('--save_interval', type=int, default=None)
    parser.add_argument('--log_interval', type=int, default=None)

    # Device & Optimizations
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda, cpu)')
    parser.add_argument('--num_threads', type=int, default=None)
    parser.add_argument('--use_compile', action='store_true',
                        help='Use torch.compile (PyTorch 2.0+)')
    parser.add_argument('--no_compile', action='store_true',
                        help='Disable torch.compile')
    parser.add_argument('--use_amp', action='store_true',
                        help='Enable mixed precision training (default: True for CUDA)')
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable mixed precision training')

    # Resume
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Override with command line arguments
    for key in ['deter_size', 'stoch_size', 'num_classes', 'batch_size',
                'sequence_length', 'gradient_accumulation', 'learning_rate',
                'num_updates', 'save_path', 'save_interval', 'log_interval',
                'num_threads', 'prefill_steps', 'device']:
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)

    if args.use_compile:
        config['use_compile'] = True
    if args.no_compile:
        config['use_compile'] = False
    if args.use_amp:
        config['use_amp'] = True
    if args.no_amp:
        config['use_amp'] = False

    # Set CPU threads (for CPU fallback or data loading)
    torch.set_num_threads(config['num_threads'])

    # Determine device
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print(f"Using {config['num_threads']} CPU threads")

    # Print configuration
    print("\n" + "="*60)
    print("Configuration:")
    print("="*60)
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")
    print("="*60 + "\n")

    # Create/load dataset
    print("Setting up dataset...")
    if args.dataset_path and os.path.exists(args.dataset_path):
        dataset = CrafterDataset()
        dataset.load(args.dataset_path)
    elif args.buffer_path and os.path.exists(args.buffer_path):
        dataset = create_dataset_from_buffer(args.buffer_path)
    else:
        print(f"Collecting random data ({config['prefill_steps']} steps)...")
        dataset = collect_random_data(num_steps=config['prefill_steps'])

    print(f"Dataset: {dataset.num_trajectories} trajectories, {len(dataset)} steps")

    # Create model
    print("\nCreating model...")
    model = CrafterWorldModelLite(
        obs_shape=(64, 64, 3),
        action_size=17,
        encoder_depth=config['encoder_depth'],
        deter_size=config['deter_size'],
        stoch_size=config['stoch_size'],
        num_classes=config['num_classes'],
        hidden_size=config['hidden_size'],
        action_embed_dim=config['action_embed_dim'],
    )

    # Print parameter counts
    param_counts = model.count_parameters()
    print("\nParameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    # Optional torch.compile (before moving to GPU for better compilation)
    if config.get('use_compile', True):
        try:
            print("\nCompiling model with torch.compile...")
            model = torch.compile(model, mode='reduce-overhead')
            print("Model compiled successfully")
        except Exception as e:
            print(f"torch.compile not available: {e}")

    # Create trainer (handles device placement and AMP)
    trainer = GPUAcceleratedTrainer(model, dataset, config)

    # Resume from checkpoint
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    print("\n" + "="*60)
    print(f"Starting training for {config['num_updates']:,} updates")
    print(f"Effective batch size: {config['batch_size'] * config['gradient_accumulation']}")
    print(f"Device: {trainer.device}")
    print(f"Mixed Precision (AMP): {'Enabled' if trainer.use_amp else 'Disabled'}")
    print("="*60 + "\n")

    try:
        final_losses = trainer.train(
            num_updates=config['num_updates'],
            log_interval=config['log_interval'],
            save_interval=config['save_interval'],
            save_path=config['save_path'],
        )

        print("\n" + "="*60)
        print("Training complete!")
        print("="*60)
        print(f"Final losses:")
        for k, v in final_losses.items():
            print(f"  {k}: {v:.4f}")
        print(f"\nModel saved to: {config['save_path']}/model_final.pt")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted. Saving checkpoint...")
        trainer.save_checkpoint(os.path.join(config['save_path'], 'model_interrupted.pt'))
        print(f"Checkpoint saved to: {config['save_path']}/model_interrupted.pt")


if __name__ == "__main__":
    main()
