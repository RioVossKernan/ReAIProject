"""
Train DreamerV3 World Model on Crafter Environment

This script:
1. Observes an agent playing the Crafter game over a long time horizon
2. Collects transitions (observations, actions, rewards) into a replay buffer
3. Trains a DreamerV3 world model on the collected data
4. Saves the trained world model to a .pt file

Usage:
    python train_crafter_world_model.py --total_steps 1000000 --save_path dreamerv3_crafter.pt
"""

import argparse
import os
import time
from typing import Dict, Optional
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

try:
    import crafter
except ImportError:
    print("Crafter not installed. Install with: pip install crafter")
    print("Continuing with random environment for testing...")
    crafter = None

from dreamerv3_world_model import DreamerV3WorldModel
from replay_buffer import ReplayBuffer


class CrafterEnv:
    """Wrapper for Crafter environment."""

    def __init__(self, size: tuple = (64, 64), seed: Optional[int] = None):
        """
        Initialize Crafter environment.

        Args:
            size: Observation size (height, width)
            seed: Random seed
        """
        if crafter is not None:
            self.env = crafter.Env(size=size, seed=seed)
            self.action_names = self.env.action_names
        else:
            # Fallback random environment for testing
            self.env = None
            self.action_names = [f'action_{i}' for i in range(17)]

        self.size = size
        self.action_size = 17
        self.obs_shape = (*size, 3)
        self._seed = seed

    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation."""
        if self.env is not None:
            obs = self.env.reset()
        else:
            obs = np.random.randint(0, 256, (*self.size, 3), dtype=np.uint8)
        return obs

    def step(self, action: int):
        """
        Take a step in the environment.

        Args:
            action: Action index (0-16)

        Returns:
            Tuple of (obs, reward, done, info)
        """
        if self.env is not None:
            obs, reward, done, info = self.env.step(action)
        else:
            # Random environment for testing
            obs = np.random.randint(0, 256, (*self.size, 3), dtype=np.uint8)
            reward = np.random.randn() * 0.1
            done = np.random.random() < 0.01
            info = {}
        return obs, reward, done, info

    def close(self):
        """Close environment."""
        if self.env is not None:
            self.env.close()


class RandomAgent:
    """Agent that takes random actions."""

    def __init__(self, action_size: int):
        self.action_size = action_size

    def act(self, obs: np.ndarray) -> int:
        """Select a random action."""
        return np.random.randint(self.action_size)


class ExplorationAgent:
    """
    Agent with simple exploration heuristics.

    Uses a combination of:
    - Random actions for exploration
    - Bias towards movement actions
    """

    def __init__(self, action_size: int, movement_bias: float = 0.3):
        self.action_size = action_size
        self.movement_bias = movement_bias
        # In Crafter: actions 1-4 are movement (left, right, up, down)
        self.movement_actions = [1, 2, 3, 4]

    def act(self, obs: np.ndarray) -> int:
        """Select an action with exploration bias."""
        if np.random.random() < self.movement_bias:
            return np.random.choice(self.movement_actions)
        return np.random.randint(self.action_size)


def collect_data(
    env: CrafterEnv,
    agent,
    buffer: ReplayBuffer,
    num_steps: int,
    progress_bar: bool = True,
) -> Dict[str, float]:
    """
    Collect transitions by having agent interact with environment.

    Args:
        env: Crafter environment
        agent: Agent that selects actions
        buffer: Replay buffer to store transitions
        num_steps: Number of steps to collect
        progress_bar: Whether to show progress bar

    Returns:
        Dictionary of statistics
    """
    obs = env.reset()
    is_first = True
    episode_reward = 0
    episode_length = 0
    episode_rewards = []
    episode_lengths = []

    iterator = range(num_steps)
    if progress_bar:
        iterator = tqdm(iterator, desc="Collecting data")

    for _ in iterator:
        # Select action
        action_idx = agent.act(obs)

        # One-hot encode action
        action_onehot = np.zeros(env.action_size, dtype=np.float32)
        action_onehot[action_idx] = 1.0

        # Step environment
        next_obs, reward, done, info = env.step(action_idx)

        # Store transition
        buffer.add(
            obs=obs,
            action=action_onehot,
            reward=reward,
            is_first=is_first,
            is_terminal=done,
        )

        # Update statistics
        episode_reward += reward
        episode_length += 1

        if done:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_reward = 0
            episode_length = 0
            obs = env.reset()
            is_first = True
        else:
            obs = next_obs
            is_first = False

    return {
        'mean_reward': np.mean(episode_rewards) if episode_rewards else 0,
        'mean_length': np.mean(episode_lengths) if episode_lengths else 0,
        'num_episodes': len(episode_rewards),
        'buffer_size': len(buffer),
    }


def train_world_model(
    model: DreamerV3WorldModel,
    buffer: ReplayBuffer,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    num_updates: int,
    device: torch.device,
    log_interval: int = 100,
) -> Dict[str, float]:
    """
    Train world model on collected data.

    Args:
        model: DreamerV3 world model
        buffer: Replay buffer with collected data
        optimizer: Optimizer
        batch_size: Batch size for training
        num_updates: Number of gradient updates
        device: Device to train on
        log_interval: How often to log

    Returns:
        Dictionary of training statistics
    """
    model.train()

    total_losses = {
        'total': 0, 'recon': 0, 'kl': 0, 'reward': 0, 'continue': 0
    }
    num_logs = 0

    for update in tqdm(range(num_updates), desc="Training world model"):
        # Sample batch
        batch = buffer.sample(batch_size, device)

        # Compute loss
        losses = model.compute_loss(
            obs=batch['obs'],
            action=batch['action'],
            reward=batch['reward'],
            is_first=batch['is_first'],
            is_terminal=batch['is_terminal'],
        )

        # Gradient update
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()

        # Accumulate losses
        for k in total_losses:
            total_losses[k] += losses[k].item()

        # Log
        if (update + 1) % log_interval == 0:
            num_logs += 1
            avg_losses = {k: v / log_interval for k, v in total_losses.items()}
            print(f"Update {update + 1}: " +
                  " | ".join(f"{k}={v:.4f}" for k, v in avg_losses.items()))
            total_losses = {k: 0 for k in total_losses}

    return avg_losses if num_logs > 0 else {k: v / num_updates for k, v in total_losses.items()}


def main():
    parser = argparse.ArgumentParser(description="Train DreamerV3 World Model on Crafter")

    # Data collection
    parser.add_argument('--total_steps', type=int, default=1_000_000,
                        help='Total environment steps to collect')
    parser.add_argument('--collect_interval', type=int, default=10000,
                        help='Steps between training phases')
    parser.add_argument('--prefill_steps', type=int, default=50000,
                        help='Steps to collect before training starts')

    # Training
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--sequence_length', type=int, default=64,
                        help='Sequence length for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--train_ratio', type=float, default=0.5,
                        help='Ratio of training steps to environment steps')
    parser.add_argument('--updates_per_collect', type=int, default=1000,
                        help='Number of gradient updates per collection phase')

    # Model architecture
    parser.add_argument('--deter_size', type=int, default=512,
                        help='Deterministic state size')
    parser.add_argument('--stoch_size', type=int, default=32,
                        help='Number of stochastic categorical variables')
    parser.add_argument('--num_classes', type=int, default=32,
                        help='Number of classes per categorical variable')
    parser.add_argument('--hidden_size', type=int, default=512,
                        help='Hidden layer size')

    # Environment
    parser.add_argument('--obs_size', type=int, default=64,
                        help='Observation size (height and width)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')

    # Saving
    parser.add_argument('--save_path', type=str, default='dreamerv3_crafter_world_model.pt',
                        help='Path to save the trained model')
    parser.add_argument('--save_interval', type=int, default=100000,
                        help='Save model every N steps')
    parser.add_argument('--buffer_path', type=str, default='replay_buffer.pkl',
                        help='Path to save/load replay buffer')
    parser.add_argument('--load_buffer', action='store_true',
                        help='Load existing replay buffer')

    # Misc
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--log_interval', type=int, default=100,
                        help='Log every N updates')

    args = parser.parse_args()

    # Set random seeds
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Create environment
    print("Creating Crafter environment...")
    env = CrafterEnv(size=(args.obs_size, args.obs_size), seed=args.seed)
    obs_shape = env.obs_shape
    action_size = env.action_size
    print(f"Observation shape: {obs_shape}")
    print(f"Action space size: {action_size}")
    print(f"Actions: {env.action_names}")

    # Create agent
    agent = ExplorationAgent(action_size)

    # Create replay buffer
    buffer = ReplayBuffer(
        capacity=args.total_steps,
        obs_shape=obs_shape,
        action_size=action_size,
        sequence_length=args.sequence_length,
    )

    # Load existing buffer if specified
    if args.load_buffer and os.path.exists(args.buffer_path):
        buffer.load(args.buffer_path)

    # Create world model
    print("Creating DreamerV3 world model...")
    model = DreamerV3WorldModel(
        obs_shape=obs_shape,
        action_size=action_size,
        deter_size=args.deter_size,
        stoch_size=args.stoch_size,
        num_classes=args.num_classes,
        hidden_size=args.hidden_size,
    ).to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5)

    # Training loop
    print(f"\n{'='*60}")
    print(f"Starting training for {args.total_steps:,} environment steps")
    print(f"{'='*60}\n")

    total_steps = 0
    last_save_step = 0

    # Prefill buffer
    if len(buffer) < args.prefill_steps:
        print(f"Prefilling buffer with {args.prefill_steps} steps...")
        stats = collect_data(
            env, agent, buffer,
            num_steps=args.prefill_steps - len(buffer),
            progress_bar=True,
        )
        total_steps = len(buffer)
        print(f"Prefill complete. Buffer size: {len(buffer)}")
        print(f"Episodes: {stats['num_episodes']}, "
              f"Mean reward: {stats['mean_reward']:.2f}, "
              f"Mean length: {stats['mean_length']:.1f}")

    # Main training loop
    while total_steps < args.total_steps:
        # Collect data
        collect_steps = min(args.collect_interval, args.total_steps - total_steps)
        print(f"\n[Step {total_steps:,}] Collecting {collect_steps} steps...")

        stats = collect_data(
            env, agent, buffer,
            num_steps=collect_steps,
            progress_bar=True,
        )
        total_steps = len(buffer)

        print(f"Buffer size: {len(buffer)}, "
              f"Episodes: {stats['num_episodes']}, "
              f"Mean reward: {stats['mean_reward']:.2f}")

        # Train world model
        if len(buffer) >= args.batch_size * args.sequence_length:
            print(f"Training world model for {args.updates_per_collect} updates...")
            train_stats = train_world_model(
                model=model,
                buffer=buffer,
                optimizer=optimizer,
                batch_size=args.batch_size,
                num_updates=args.updates_per_collect,
                device=device,
                log_interval=args.log_interval,
            )

        # Save checkpoint
        if total_steps - last_save_step >= args.save_interval:
            checkpoint_path = args.save_path.replace('.pt', f'_step{total_steps}.pt')
            model.save(checkpoint_path)
            buffer.save(args.buffer_path)
            last_save_step = total_steps
            print(f"Checkpoint saved at step {total_steps}")

    # Final save
    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"{'='*60}\n")

    model.save(args.save_path)
    buffer.save(args.buffer_path)

    print(f"Final model saved to: {args.save_path}")
    print(f"Replay buffer saved to: {args.buffer_path}")
    print(f"Total steps: {total_steps:,}")

    # Cleanup
    env.close()


if __name__ == "__main__":
    main()
