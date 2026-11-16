"""
PPO with DINO Vision Transformer for Crafter Game
===================================================

This module implements PPO using a pretrained DINO (Self-Distillation with No Labels)
Vision Transformer as the feature extractor for the Crafter game.

DINO provides powerful visual representations learned through self-supervised learning,
which can capture semantic features that may be beneficial for RL tasks.

Key Improvements over CNN baseline:
- Pretrained visual representations from DINO
- Attention-based feature extraction (global context)
- Option to freeze backbone or fine-tune with lower learning rate
- Better generalization from pretrained features

State Space:
- Input: (64, 64, 3) RGB images from Crafter
- Preprocessing: Resize to 224x224, ImageNet normalization
- Features: DINO ViT-S/16 outputs 384-dim CLS token features

Action Space:
- Discrete(17): noop, movement (4), do, sleep, place (4), make (6)

Architecture:
- DINO ViT-S/16 backbone (pretrained, optionally frozen)
- Projection layer: 384 -> 256
- Actor head: 256 -> 64 -> 17 (policy)
- Critic head: 256 -> 64 -> 1 (value)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

class PPODINOConfig:
    """Configuration for PPO with DINO training."""
    # Environment
    env_name: str = "Crafter"
    max_episode_steps: int = 10000

    # Training
    total_timesteps: int = 500_000
    learning_rate: float = 2.5e-4
    backbone_lr_multiplier: float = 0.1  # Lower LR for pretrained backbone
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # PPO specific
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Rollout
    n_steps: int = 128
    n_envs: int = 1
    batch_size: int = 32  # Smaller batch due to larger model
    n_epochs: int = 4

    # Logging
    log_interval: int = 10
    save_interval: int = 50

    # Reward shaping
    time_penalty: float = -0.001

    # DINO specific
    dino_model: str = "dino_vits16"  # Options: dino_vits16, dino_vits8, dino_vitb16, dino_vitb8
    freeze_backbone: bool = True  # Freeze DINO weights initially
    unfreeze_after_steps: int = 50_000  # Unfreeze backbone after N steps (0 = never)
    dino_input_size: int = 224  # DINO expected input size
    features_dim: int = 256  # Projection dimension

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# DINO Feature Extractor
# =============================================================================

class DINOFeatureExtractor(nn.Module):
    """
    DINO Vision Transformer feature extractor.

    Uses pretrained DINO model to extract visual features from observations.
    DINO learns powerful visual representations through self-distillation
    without labels, capturing semantic information useful for RL.

    Architecture:
    - DINO ViT backbone (pretrained)
    - CLS token extraction (384 or 768 dim depending on model)
    - Projection to features_dim
    """

    # DINO model output dimensions
    DINO_DIMS = {
        'dino_vits16': 384,
        'dino_vits8': 384,
        'dino_vitb16': 768,
        'dino_vitb8': 768,
    }

    # ImageNet normalization constants
    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])

    def __init__(
        self,
        model_name: str = "dino_vits16",
        features_dim: int = 256,
        input_size: int = 224,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.model_name = model_name
        self.input_size = input_size
        self.features_dim = features_dim

        # Load pretrained DINO model
        print(f"Loading pretrained DINO model: {model_name}...")
        self.backbone = torch.hub.load(
            'facebookresearch/dino:main',
            model_name,
            pretrained=True,
        )
        print(f"DINO model loaded successfully!")

        # Get backbone output dimension
        self.backbone_dim = self.DINO_DIMS.get(model_name, 384)

        # Freeze backbone if specified
        self._frozen = freeze_backbone
        if freeze_backbone:
            self._freeze_backbone()

        # Projection layer from DINO features to desired dimension
        self.projection = nn.Sequential(
            nn.Linear(self.backbone_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

        # Initialize projection weights
        nn.init.orthogonal_(self.projection[0].weight, gain=np.sqrt(2))
        nn.init.zeros_(self.projection[0].bias)

        # Register buffers for normalization (will be moved to correct device)
        self.register_buffer('img_mean', self.IMAGENET_MEAN.view(1, 3, 1, 1))
        self.register_buffer('img_std', self.IMAGENET_STD.view(1, 3, 1, 1))

    def _freeze_backbone(self):
        """Freeze DINO backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._frozen = True
        print("DINO backbone frozen")

    def _unfreeze_backbone(self):
        """Unfreeze DINO backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._frozen = False
        print("DINO backbone unfrozen")

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        Preprocess observations for DINO.

        Args:
            x: Input tensor of shape (B, C, H, W) with values in [0, 1]
               Expected input from Crafter: (B, 3, 64, 64)

        Returns:
            Preprocessed tensor of shape (B, C, 224, 224) with ImageNet normalization
        """
        # Resize to DINO input size (224x224)
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode='bilinear',
                align_corners=False,
            )

        # Apply ImageNet normalization
        x = (x - self.img_mean) / self.img_std

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features using DINO.

        Args:
            x: Input tensor of shape (B, C, H, W) with values in [0, 1]

        Returns:
            Feature tensor of shape (B, features_dim)
        """
        # Preprocess for DINO
        x = self.preprocess(x)

        # Extract features using DINO backbone
        # DINO returns the CLS token features
        with torch.set_grad_enabled(not self._frozen):
            features = self.backbone(x)

        # Project to desired dimension
        features = self.projection(features)

        return features


# =============================================================================
# Actor-Critic with DINO
# =============================================================================

class ActorCriticDINO(nn.Module):
    """
    Actor-Critic network using DINO Vision Transformer as backbone.

    Architecture:
    - DINO ViT feature extractor (pretrained)
    - Shared projection layer
    - Separate actor (policy) and critic (value) heads
    """

    def __init__(
        self,
        n_actions: int,
        config: PPODINOConfig,
    ):
        super().__init__()

        self.config = config

        # DINO feature extractor
        self.features_extractor = DINOFeatureExtractor(
            model_name=config.dino_model,
            features_dim=config.features_dim,
            input_size=config.dino_input_size,
            freeze_backbone=config.freeze_backbone,
        )

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(config.features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(config.features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Initialize heads
        self._init_heads()

    def _init_heads(self):
        """Initialize actor and critic heads."""
        for module in [self.actor, self.critic]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)

        # Smaller initialization for policy output
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action logits and value estimate."""
        features = self.features_extractor(obs)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value.squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        """Get action, log probability, entropy, and value."""
        logits, value = self.forward(obs)
        probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get value estimate only."""
        features = self.features_extractor(obs)
        return self.critic(features).squeeze(-1)

    def unfreeze_backbone(self):
        """Unfreeze DINO backbone for fine-tuning."""
        self.features_extractor._unfreeze_backbone()

    @property
    def backbone_frozen(self) -> bool:
        return self.features_extractor.is_frozen


# =============================================================================
# Rollout Buffer (same as before)
# =============================================================================

class RolloutBuffer:
    """Buffer for storing rollout data for PPO updates."""

    def __init__(self, buffer_size: int, observation_shape: Tuple[int, ...], device: str):
        self.buffer_size = buffer_size
        self.device = device
        self.pos = 0
        self.full = False

        self.observations = np.zeros((buffer_size, *observation_shape), dtype=np.float32)
        self.actions = np.zeros(buffer_size, dtype=np.int64)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)

    def add(self, obs, action, reward, done, value, log_prob):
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
        self.pos = 0
        self.full = False


# =============================================================================
# Crafter Environment Wrapper
# =============================================================================

class CrafterEnvWrapper:
    """Wrapper for Crafter environment with proper state preprocessing."""

    def __init__(self, config: PPODINOConfig):
        self.env = crafter.Env()
        self.config = config
        self.episode_step = 0
        self.episode_reward = 0
        self.achievements_unlocked = set()

        self.n_actions = self.env.action_space.n
        self.observation_shape = (3, 64, 64)
        self.action_names = self.env.action_names

    def reset(self) -> np.ndarray:
        obs = self.env.reset()
        self.episode_step = 0
        self.episode_reward = 0
        self.achievements_unlocked = set()
        return self._preprocess_obs(obs)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        obs, reward, done, info = self.env.step(action)
        self.episode_step += 1

        if 'achievements' in info:
            for achievement, unlocked in info['achievements'].items():
                if unlocked and achievement not in self.achievements_unlocked:
                    self.achievements_unlocked.add(achievement)

        shaped_reward = reward + self.config.time_penalty
        self.episode_reward += shaped_reward

        if self.episode_step >= self.config.max_episode_steps:
            done = True

        info['episode_step'] = self.episode_step
        info['episode_reward'] = self.episode_reward
        info['achievements_count'] = len(self.achievements_unlocked)

        return self._preprocess_obs(obs), shaped_reward, done, info

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        """Preprocess observation to CHW format normalized to [0, 1]."""
        obs = np.transpose(obs, (2, 0, 1))
        obs = obs.astype(np.float32) / 255.0
        return obs

    def close(self):
        pass


# =============================================================================
# PPO Agent with DINO
# =============================================================================

class PPODINOAgent:
    """PPO Agent using DINO Vision Transformer for Crafter."""

    def __init__(self, config: PPODINOConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Create environment
        self.env = CrafterEnvWrapper(config)

        # Create policy network with DINO
        self.policy = ActorCriticDINO(
            n_actions=self.env.n_actions,
            config=config,
        ).to(self.device)

        # Setup optimizer with different learning rates
        self._setup_optimizer()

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
            'backbone_frozen': [],
        }

        self.recent_rewards = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.recent_achievements = deque(maxlen=100)

    def _setup_optimizer(self):
        """Setup optimizer with separate learning rates for backbone and heads."""
        # Separate parameters
        backbone_params = list(self.policy.features_extractor.backbone.parameters())
        projection_params = list(self.policy.features_extractor.projection.parameters())
        head_params = list(self.policy.actor.parameters()) + list(self.policy.critic.parameters())

        # Parameter groups with different learning rates
        param_groups = [
            {'params': backbone_params, 'lr': self.config.learning_rate * self.config.backbone_lr_multiplier},
            {'params': projection_params, 'lr': self.config.learning_rate},
            {'params': head_params, 'lr': self.config.learning_rate},
        ]

        self.optimizer = optim.Adam(param_groups, eps=1e-5)

    def collect_rollouts(self) -> Tuple[List, List, List]:
        """Collect rollouts for training."""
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

            next_obs, reward, done, info = self.env.step(action)
            self.total_timesteps += 1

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

        with torch.no_grad():
            obs_tensor = torch.tensor(obs, device=self.device).unsqueeze(0)
            last_value = self.policy.get_value(obs_tensor).cpu().numpy()[0]

        self.buffer.compute_returns_and_advantages(
            last_value, self.config.gamma, self.config.gae_lambda
        )

        return ep_rewards, ep_lengths, ep_achievements

    def update(self) -> Dict[str, float]:
        """Perform PPO update."""
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages

        policy_losses = []
        value_losses = []
        entropies = []

        for epoch in range(self.config.n_epochs):
            for batch in self.buffer.get_samples(self.config.batch_size):
                obs, actions, old_log_probs, advantages, returns = batch

                _, new_log_probs, entropy, values = self.policy.get_action_and_value(obs, actions)

                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                value_loss = F.mse_loss(values, returns)
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(-entropy_loss.item())

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
        }

    def train(self, total_timesteps: Optional[int] = None):
        """Train the agent."""
        if total_timesteps is None:
            total_timesteps = self.config.total_timesteps

        self._last_obs = self.env.reset()
        num_updates = total_timesteps // self.config.n_steps

        print("=" * 70)
        print("PPO + DINO Training for Crafter")
        print("=" * 70)
        print(f"DINO Model: {self.config.dino_model}")
        print(f"Backbone frozen: {self.policy.backbone_frozen}")
        print(f"Unfreeze after: {self.config.unfreeze_after_steps} steps")
        print(f"Total timesteps: {total_timesteps}")
        print(f"Device: {self.device}")
        print(f"Number of updates: {num_updates}")
        print("=" * 70)

        start_time = time.time()
        backbone_unfrozen = not self.config.freeze_backbone

        for update in range(1, num_updates + 1):
            # Check if we should unfreeze backbone
            if (not backbone_unfrozen
                and self.config.unfreeze_after_steps > 0
                and self.total_timesteps >= self.config.unfreeze_after_steps):
                self.policy.unfreeze_backbone()
                backbone_unfrozen = True
                print(f"\n*** Backbone unfrozen at timestep {self.total_timesteps} ***\n")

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
            self.training_history['backbone_frozen'].append(self.policy.backbone_frozen)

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
                print(f"  Backbone frozen: {self.policy.backbone_frozen}")
                print("-" * 50)

            # Save checkpoint
            if update % self.config.save_interval == 0:
                self.save(f"checkpoints/ppo_dino_crafter_checkpoint_{update}.pt")

        print("=" * 70)
        print("Training completed!")
        print(f"Total time: {(time.time() - start_time) / 60:.2f} minutes")
        print(f"Total episodes: {self.episode_count}")
        print("=" * 70)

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
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_timesteps = checkpoint['total_timesteps']
        self.episode_count = checkpoint['episode_count']
        self.training_history = checkpoint['training_history']
        print(f"Model loaded from {path}")


# =============================================================================
# Visualization
# =============================================================================

def plot_training_curves_dino(history: Dict, save_path: str = "training_curves_dino.png"):
    """Plot and save training curves for DINO-based PPO."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("PPO + DINO Training Curves - Crafter", fontsize=14, fontweight='bold')

    # Episode Rewards
    ax = axes[0, 0]
    if history['episode_rewards']:
        ax.plot(history['timesteps'], history['episode_rewards'], alpha=0.3, color='blue', label='Episode Reward')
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


def plot_reward_analysis_dino(history: Dict, save_path: str = "reward_analysis_dino.png"):
    """Plot detailed reward analysis for DINO-based PPO."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Reward Analysis - Crafter PPO + DINO", fontsize=14, fontweight='bold')

    # Reward Distribution Over Time
    ax = axes[0, 0]
    if history['episode_rewards']:
        rewards = np.array(history['episode_rewards'])
        timesteps = np.array(history['timesteps'])

        n_chunks = min(10, len(rewards))
        if n_chunks > 0:
            chunk_size = max(1, len(rewards) // n_chunks)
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
                ax.boxplot(data, positions=positions, widths=0.6)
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
    """Main training function for PPO with DINO."""
    # Create configuration
    config = PPODINOConfig()

    # Training settings
    config.total_timesteps = 100_000  # Reduced for demo
    config.log_interval = 5
    config.save_interval = 20

    # DINO settings
    config.dino_model = "dino_vits16"  # Small ViT for efficiency
    config.freeze_backbone = True  # Start with frozen backbone
    config.unfreeze_after_steps = 50_000  # Unfreeze halfway through

    print("\n" + "=" * 70)
    print("CRAFTER PPO + DINO TRAINING")
    print("=" * 70)
    print("\nConfiguration:")
    print(f"  DINO Model: {config.dino_model}")
    print(f"  Freeze backbone: {config.freeze_backbone}")
    print(f"  Unfreeze after: {config.unfreeze_after_steps} steps")
    print(f"  Total timesteps: {config.total_timesteps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Backbone LR multiplier: {config.backbone_lr_multiplier}")
    print(f"  Gamma (discount): {config.gamma}")
    print(f"  GAE lambda: {config.gae_lambda}")
    print(f"  PPO clip epsilon: {config.clip_epsilon}")
    print(f"  Steps per rollout: {config.n_steps}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Epochs per update: {config.n_epochs}")
    print(f"  Device: {config.device}")
    print("=" * 70 + "\n")

    # Create agent
    agent = PPODINOAgent(config)

    # Count parameters
    total_params = sum(p.numel() for p in agent.policy.parameters())
    trainable_params = sum(p.numel() for p in agent.policy.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 70 + "\n")

    # Train
    agent.train()

    # Save final model
    final_model_path = "ppo_dino_crafter_final.pt"
    agent.save(final_model_path)

    # Plot and save training curves
    plot_training_curves_dino(agent.training_history, "training_curves_dino.png")
    plot_reward_analysis_dino(agent.training_history, "reward_analysis_dino.png")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Model saved to: {final_model_path}")
    print("Plots saved to: training_curves_dino.png, reward_analysis_dino.png")
    print("=" * 70)

    return agent


if __name__ == "__main__":
    main()
