"""
Proximal Policy Optimization (PPO) for Crafter Game
=====================================================

This module implements a standard Reinforcement Learning framework for the Crafter game
using Proximal Policy Optimization (PPO).

State Space:
- RGB images of shape (64, 64, 3) representing the game view
- Processed to (3, 64, 64) for CNN input with normalization to [0, 1]

Action Space:
- Discrete action space with 17 actions:
  0: noop, 1-4: movement, 5: do, 6: sleep, 7-10: place actions, 11-16: make actions

Rewards:
- Crafter provides sparse rewards for achievements (collecting resources, crafting items, etc.)
- Each unique achievement gives +1 reward
- We also add a small time penalty to encourage efficiency

Termination:
- Episode ends when player health reaches 0 (death)
- Or after a maximum number of steps (10000 by default)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from collections import deque
import time
from typing import Tuple, List, Dict, Optional
import crafter


# =============================================================================
# Configuration
# =============================================================================

class PPOConfig:
    """Configuration for PPO training."""
    # Environment
    env_name: str = "Crafter"
    max_episode_steps: int = 10000

    # Training
    total_timesteps: int = 500_000
    learning_rate: float = 2.5e-4
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda

    # PPO specific
    clip_epsilon: float = 0.2  # PPO clip parameter
    entropy_coef: float = 0.01  # Entropy bonus coefficient
    value_coef: float = 0.5  # Value loss coefficient
    max_grad_norm: float = 0.5  # Gradient clipping

    # Rollout
    n_steps: int = 128  # Steps per rollout
    n_envs: int = 1  # Number of parallel environments
    batch_size: int = 64  # Minibatch size
    n_epochs: int = 4  # Number of epochs per update

    # Logging
    log_interval: int = 10  # Log every N updates
    save_interval: int = 50  # Save model every N updates

    # Reward shaping
    time_penalty: float = -0.001  # Small penalty per step to encourage efficiency

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Neural Network Architecture
# =============================================================================

class CNNFeatureExtractor(nn.Module):
    """
    CNN-based feature extractor for processing image observations.
    Converts (3, 64, 64) images to feature vectors.
    """

    def __init__(self, observation_shape: Tuple[int, ...], features_dim: int = 256):
        super().__init__()

        n_channels = observation_shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            sample = torch.zeros(1, *observation_shape)
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

        self.features_dim = features_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(x))


class ActorCritic(nn.Module):
    """
    Actor-Critic network for PPO.
    Uses shared CNN backbone with separate heads for policy (actor) and value (critic).
    """

    def __init__(self, observation_shape: Tuple[int, ...], n_actions: int, features_dim: int = 256):
        super().__init__()

        self.features_extractor = CNNFeatureExtractor(observation_shape, features_dim)

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Special initialization for actor output (smaller scale)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        # Special initialization for critic output
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning action logits and value estimate.
        """
        features = self.features_extractor(obs)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value.squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        """
        Get action, log probability, entropy, and value.
        If action is provided, compute log prob for that action.
        """
        logits, value = self.forward(obs)
        probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get value estimate only."""
        features = self.features_extractor(obs)
        return self.critic(features).squeeze(-1)


# =============================================================================
# Rollout Buffer
# =============================================================================

class RolloutBuffer:
    """
    Buffer for storing rollout data for PPO updates.
    """

    def __init__(self, buffer_size: int, observation_shape: Tuple[int, ...], device: str):
        self.buffer_size = buffer_size
        self.device = device
        self.pos = 0
        self.full = False

        # Pre-allocate memory
        self.observations = np.zeros((buffer_size, *observation_shape), dtype=np.float32)
        self.actions = np.zeros(buffer_size, dtype=np.int64)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)

    def add(self, obs, action, reward, done, value, log_prob):
        """Add a transition to the buffer."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(self, last_value: float, gamma: float, gae_lambda: float):
        """
        Compute returns and advantages using Generalized Advantage Estimation (GAE).
        """
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]

            delta = self.rewards[step] + gamma * next_value * next_non_terminal - self.values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values

    def get_samples(self, batch_size: int):
        """Generate random minibatches for training."""
        indices = np.random.permutation(self.buffer_size)

        for start in range(0, self.buffer_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]

            yield (
                torch.tensor(self.observations[batch_indices], device=self.device),
                torch.tensor(self.actions[batch_indices], device=self.device),
                torch.tensor(self.log_probs[batch_indices], device=self.device),
                torch.tensor(self.advantages[batch_indices], device=self.device),
                torch.tensor(self.returns[batch_indices], device=self.device),
            )

    def reset(self):
        """Reset the buffer."""
        self.pos = 0
        self.full = False


# =============================================================================
# Crafter Environment Wrapper
# =============================================================================

class CrafterEnvWrapper:
    """
    Wrapper for Crafter environment with proper state preprocessing.

    State Space Processing:
    - Input: (64, 64, 3) uint8 RGB image
    - Output: (3, 64, 64) float32 normalized to [0, 1]

    Reward Processing:
    - Base: Crafter achievement rewards (+1 per unique achievement)
    - Added: Small time penalty to encourage efficiency
    """

    def __init__(self, config: PPOConfig):
        self.env = crafter.Env()
        self.config = config
        self.episode_step = 0
        self.episode_reward = 0
        self.achievements_unlocked = set()

        # Action and observation spaces
        self.n_actions = self.env.action_space.n
        self.observation_shape = (3, 64, 64)  # CHW format

        # Action names for logging
        self.action_names = self.env.action_names

    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation."""
        obs = self.env.reset()
        self.episode_step = 0
        self.episode_reward = 0
        self.achievements_unlocked = set()
        return self._preprocess_obs(obs)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.

        Returns:
            obs: Preprocessed observation
            reward: Shaped reward
            done: Whether episode is finished
            info: Additional information
        """
        obs, reward, done, info = self.env.step(action)
        self.episode_step += 1

        # Track achievements
        if 'achievements' in info:
            for achievement, unlocked in info['achievements'].items():
                if unlocked and achievement not in self.achievements_unlocked:
                    self.achievements_unlocked.add(achievement)

        # Shape reward
        shaped_reward = reward + self.config.time_penalty
        self.episode_reward += shaped_reward

        # Check for max steps
        if self.episode_step >= self.config.max_episode_steps:
            done = True

        info['episode_step'] = self.episode_step
        info['episode_reward'] = self.episode_reward
        info['achievements_count'] = len(self.achievements_unlocked)

        return self._preprocess_obs(obs), shaped_reward, done, info

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Preprocess observation:
        - Convert from HWC to CHW format
        - Normalize to [0, 1]
        """
        # Transpose from (H, W, C) to (C, H, W)
        obs = np.transpose(obs, (2, 0, 1))
        # Normalize to [0, 1]
        obs = obs.astype(np.float32) / 255.0
        return obs

    def close(self):
        """Close the environment."""
        pass  # Crafter doesn't require explicit closing


# =============================================================================
# PPO Agent
# =============================================================================

class PPOAgent:
    """
    Proximal Policy Optimization agent for Crafter.
    """

    def __init__(self, config: PPOConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Create environment
        self.env = CrafterEnvWrapper(config)

        # Create policy network
        self.policy = ActorCritic(
            observation_shape=self.env.observation_shape,
            n_actions=self.env.n_actions,
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.learning_rate, eps=1e-5)

        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=config.n_steps,
            observation_shape=self.env.observation_shape,
            device=self.device,
        )

        # Training stats
        self.total_timesteps = 0
        self.episode_count = 0
        self.training_history = {
            'timesteps': [],
            'episode_rewards': [],
            'episode_lengths': [],
            'achievements': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'mean_reward_100': [],
        }

        # Recent episodes for running average
        self.recent_rewards = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.recent_achievements = deque(maxlen=100)

    def collect_rollouts(self) -> Tuple[float, int, int]:
        """
        Collect rollouts for training.

        Returns:
            last_value: Value estimate at the end of rollout
            ep_reward: Episode reward if episode ended, else None
            ep_length: Episode length if episode ended, else None
        """
        self.buffer.reset()
        obs = self._last_obs

        ep_rewards = []
        ep_lengths = []
        ep_achievements = []

        for _ in range(self.config.n_steps):
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, device=self.device).unsqueeze(0)
                action, log_prob, _, value = self.policy.get_action_and_value(obs_tensor)
                action = action.cpu().numpy()[0]
                log_prob = log_prob.cpu().numpy()[0]
                value = value.cpu().numpy()[0]

            # Step environment
            next_obs, reward, done, info = self.env.step(action)
            self.total_timesteps += 1

            # Store transition
            self.buffer.add(obs, action, reward, done, value, log_prob)

            obs = next_obs

            if done:
                ep_rewards.append(info['episode_reward'])
                ep_lengths.append(info['episode_step'])
                ep_achievements.append(info['achievements_count'])
                self.recent_rewards.append(info['episode_reward'])
                self.recent_lengths.append(info['episode_step'])
                self.recent_achievements.append(info['achievements_count'])
                self.episode_count += 1
                obs = self.env.reset()

        self._last_obs = obs

        # Compute last value for bootstrapping
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, device=self.device).unsqueeze(0)
            last_value = self.policy.get_value(obs_tensor).cpu().numpy()[0]

        # Compute returns and advantages
        self.buffer.compute_returns_and_advantages(
            last_value, self.config.gamma, self.config.gae_lambda
        )

        return ep_rewards, ep_lengths, ep_achievements

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update.

        Returns:
            Dict with loss statistics
        """
        # Normalize advantages
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages

        # Training statistics
        policy_losses = []
        value_losses = []
        entropies = []

        for epoch in range(self.config.n_epochs):
            for batch in self.buffer.get_samples(self.config.batch_size):
                obs, actions, old_log_probs, advantages, returns = batch

                # Get current policy outputs
                _, new_log_probs, entropy, values = self.policy.get_action_and_value(obs, actions)

                # Compute ratio
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)

                # Clipped surrogate objective
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(values, returns)

                # Entropy loss (negative because we want to maximize entropy)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                # Record losses
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(-entropy_loss.item())

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
        }

    def train(self, total_timesteps: Optional[int] = None):
        """
        Train the agent.

        Args:
            total_timesteps: Total timesteps to train for (overrides config)
        """
        if total_timesteps is None:
            total_timesteps = self.config.total_timesteps

        # Initialize
        self._last_obs = self.env.reset()
        num_updates = total_timesteps // self.config.n_steps

        print("=" * 60)
        print("PPO Training for Crafter")
        print("=" * 60)
        print(f"Total timesteps: {total_timesteps}")
        print(f"Device: {self.device}")
        print(f"Number of updates: {num_updates}")
        print("=" * 60)

        start_time = time.time()

        for update in range(1, num_updates + 1):
            # Collect rollouts
            ep_rewards, ep_lengths, ep_achievements = self.collect_rollouts()

            # Update policy
            loss_stats = self.update()

            # Log training progress
            if ep_rewards:
                for r, l, a in zip(ep_rewards, ep_lengths, ep_achievements):
                    self.training_history['timesteps'].append(self.total_timesteps)
                    self.training_history['episode_rewards'].append(r)
                    self.training_history['episode_lengths'].append(l)
                    self.training_history['achievements'].append(a)

            self.training_history['policy_loss'].append(loss_stats['policy_loss'])
            self.training_history['value_loss'].append(loss_stats['value_loss'])
            self.training_history['entropy'].append(loss_stats['entropy'])

            if len(self.recent_rewards) > 0:
                self.training_history['mean_reward_100'].append(np.mean(self.recent_rewards))

            # Print progress
            if update % self.config.log_interval == 0:
                elapsed = time.time() - start_time
                fps = self.total_timesteps / elapsed

                mean_reward = np.mean(self.recent_rewards) if self.recent_rewards else 0
                mean_length = np.mean(self.recent_lengths) if self.recent_lengths else 0
                mean_achievements = np.mean(self.recent_achievements) if self.recent_achievements else 0

                print(f"Update {update}/{num_updates}")
                print(f"  Timesteps: {self.total_timesteps}, FPS: {fps:.0f}")
                print(f"  Episodes: {self.episode_count}")
                print(f"  Mean reward (100 ep): {mean_reward:.2f}")
                print(f"  Mean length (100 ep): {mean_length:.0f}")
                print(f"  Mean achievements: {mean_achievements:.1f}")
                print(f"  Policy loss: {loss_stats['policy_loss']:.4f}")
                print(f"  Value loss: {loss_stats['value_loss']:.4f}")
                print(f"  Entropy: {loss_stats['entropy']:.4f}")
                print("-" * 40)

            # Save checkpoint
            if update % self.config.save_interval == 0:
                self.save(f"checkpoints/ppo_crafter_checkpoint_{update}.pt")

        print("=" * 60)
        print("Training completed!")
        print(f"Total time: {(time.time() - start_time) / 60:.2f} minutes")
        print(f"Total episodes: {self.episode_count}")
        print("=" * 60)

    def save(self, path: str):
        """Save the model."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': vars(self.config),
            'total_timesteps': self.total_timesteps,
            'episode_count': self.episode_count,
            'training_history': self.training_history,
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load a saved model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_timesteps = checkpoint['total_timesteps']
        self.episode_count = checkpoint['episode_count']
        self.training_history = checkpoint['training_history']
        print(f"Model loaded from {path}")


# =============================================================================
# Visualization
# =============================================================================

def plot_training_curves(history: Dict, save_path: str = "training_curves.png"):
    """
    Plot and save training curves.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("PPO Training Curves - Crafter", fontsize=14, fontweight='bold')

    # Episode Rewards
    ax = axes[0, 0]
    if history['episode_rewards']:
        ax.plot(history['timesteps'], history['episode_rewards'], alpha=0.3, color='blue', label='Episode Reward')
        # Smoothed curve
        window = min(50, len(history['episode_rewards']))
        if window > 1:
            smoothed = np.convolve(history['episode_rewards'], np.ones(window)/window, mode='valid')
            ax.plot(history['timesteps'][window-1:], smoothed, color='darkblue', linewidth=2, label='Smoothed (50 ep)')
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Episode Reward')
        ax.set_title('Episode Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Episode Lengths
    ax = axes[0, 1]
    if history['episode_lengths']:
        ax.plot(history['timesteps'], history['episode_lengths'], alpha=0.3, color='green')
        window = min(50, len(history['episode_lengths']))
        if window > 1:
            smoothed = np.convolve(history['episode_lengths'], np.ones(window)/window, mode='valid')
            ax.plot(history['timesteps'][window-1:], smoothed, color='darkgreen', linewidth=2)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Episode Length')
        ax.set_title('Episode Lengths')
        ax.grid(True, alpha=0.3)

    # Achievements
    ax = axes[0, 2]
    if history['achievements']:
        ax.plot(history['timesteps'], history['achievements'], alpha=0.3, color='purple')
        window = min(50, len(history['achievements']))
        if window > 1:
            smoothed = np.convolve(history['achievements'], np.ones(window)/window, mode='valid')
            ax.plot(history['timesteps'][window-1:], smoothed, color='darkviolet', linewidth=2)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Achievements Unlocked')
        ax.set_title('Achievements per Episode')
        ax.grid(True, alpha=0.3)

    # Policy Loss
    ax = axes[1, 0]
    if history['policy_loss']:
        ax.plot(history['policy_loss'], color='red', alpha=0.7)
        ax.set_xlabel('Updates')
        ax.set_ylabel('Policy Loss')
        ax.set_title('Policy Loss')
        ax.grid(True, alpha=0.3)

    # Value Loss
    ax = axes[1, 1]
    if history['value_loss']:
        ax.plot(history['value_loss'], color='orange', alpha=0.7)
        ax.set_xlabel('Updates')
        ax.set_ylabel('Value Loss')
        ax.set_title('Value Loss')
        ax.grid(True, alpha=0.3)

    # Entropy
    ax = axes[1, 2]
    if history['entropy']:
        ax.plot(history['entropy'], color='cyan', alpha=0.7)
        ax.set_xlabel('Updates')
        ax.set_ylabel('Entropy')
        ax.set_title('Policy Entropy')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_reward_analysis(history: Dict, save_path: str = "reward_analysis.png"):
    """
    Plot detailed reward analysis.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Reward Analysis - Crafter PPO", fontsize=14, fontweight='bold')

    # Reward Distribution Over Time
    ax = axes[0, 0]
    if history['episode_rewards']:
        rewards = np.array(history['episode_rewards'])
        timesteps = np.array(history['timesteps'])

        # Divide into chunks
        n_chunks = min(10, len(rewards))
        chunk_size = len(rewards) // n_chunks

        positions = []
        data = []
        labels = []

        for i in range(n_chunks):
            start = i * chunk_size
            end = start + chunk_size if i < n_chunks - 1 else len(rewards)
            chunk_rewards = rewards[start:end]
            if len(chunk_rewards) > 0:
                positions.append(i + 1)
                data.append(chunk_rewards)
                labels.append(f"{timesteps[start]//1000}k")

        if data:
            bp = ax.boxplot(data, positions=positions, widths=0.6)
            ax.set_xticklabels(labels)
            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Reward')
            ax.set_title('Reward Distribution Over Training')
            ax.grid(True, alpha=0.3)

    # Running Mean Reward
    ax = axes[0, 1]
    if history['mean_reward_100']:
        ax.plot(history['mean_reward_100'], color='blue', linewidth=2)
        ax.set_xlabel('Updates')
        ax.set_ylabel('Mean Reward (100 episodes)')
        ax.set_title('Running Average Reward')
        ax.grid(True, alpha=0.3)

        # Add trend line
        if len(history['mean_reward_100']) > 10:
            x = np.arange(len(history['mean_reward_100']))
            z = np.polyfit(x, history['mean_reward_100'], 1)
            p = np.poly1d(z)
            ax.plot(x, p(x), '--', color='red', alpha=0.7, label=f'Trend (slope: {z[0]:.4f})')
            ax.legend()

    # Reward vs Episode Length
    ax = axes[1, 0]
    if history['episode_rewards'] and history['episode_lengths']:
        ax.scatter(history['episode_lengths'], history['episode_rewards'], alpha=0.3, s=10)
        ax.set_xlabel('Episode Length')
        ax.set_ylabel('Episode Reward')
        ax.set_title('Reward vs Episode Length')
        ax.grid(True, alpha=0.3)

    # Cumulative Reward
    ax = axes[1, 1]
    if history['episode_rewards']:
        cumulative = np.cumsum(history['episode_rewards'])
        ax.plot(history['timesteps'], cumulative, color='green', linewidth=2)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel('Cumulative Reward')
        ax.set_title('Cumulative Reward Over Training')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Reward analysis saved to {save_path}")


# =============================================================================
# Main Training Script
# =============================================================================

def main():
    """Main training function."""
    # Create configuration
    config = PPOConfig()

    # Adjust for demonstration (reduce training time)
    # For full training, use defaults or increase total_timesteps
    config.total_timesteps = 100_000  # Reduced for faster demo
    config.log_interval = 5
    config.save_interval = 20

    print("\n" + "=" * 60)
    print("CRAFTER PPO TRAINING")
    print("=" * 60)
    print("\nConfiguration:")
    print(f"  Total timesteps: {config.total_timesteps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Gamma (discount): {config.gamma}")
    print(f"  GAE lambda: {config.gae_lambda}")
    print(f"  PPO clip epsilon: {config.clip_epsilon}")
    print(f"  Steps per rollout: {config.n_steps}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Epochs per update: {config.n_epochs}")
    print(f"  Device: {config.device}")
    print("=" * 60 + "\n")

    # Create agent
    agent = PPOAgent(config)

    # Train
    agent.train()

    # Save final model
    final_model_path = "ppo_crafter_final.pt"
    agent.save(final_model_path)

    # Plot and save training curves
    plot_training_curves(agent.training_history, "training_curves.png")
    plot_reward_analysis(agent.training_history, "reward_analysis.png")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved to: {final_model_path}")
    print("Plots saved to: training_curves.png, reward_analysis.png")
    print("=" * 60)

    return agent


if __name__ == "__main__":
    main()
