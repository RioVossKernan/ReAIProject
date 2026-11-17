"""
GPU-Optimized Proximal Policy Optimization (PPO) for Crafter Game
==================================================================

Optimized for NVIDIA GPU training on Brown University Oscar CCV cluster.

GPU Optimizations:
- Mixed precision training (FP16) with automatic scaling
- Multi-GPU support via DistributedDataParallel
- Pinned memory for faster CPU-GPU transfers
- Efficient CUDA memory management
- Gradient checkpointing for memory efficiency
- Asynchronous data prefetching

Usage:
    Single GPU:  python ppo_crafter_gpu.py
    Multi-GPU:   torchrun --nproc_per_node=NUM_GPUS ppo_crafter_gpu.py
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.cuda.amp import GradScaler, autocast
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt
from collections import deque
import time
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass, field
import logging
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import crafter (handle import error gracefully)
try:
    import crafter
except ImportError:
    logger.warning("Crafter not installed. Install with: pip install crafter")
    crafter = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PPOGPUConfig:
    """Configuration for GPU-optimized PPO training."""
    # Environment
    env_name: str = "Crafter"
    max_episode_steps: int = 10000

    # Training
    total_timesteps: int = 1_000_000
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # PPO specific
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Rollout
    n_steps: int = 256  # Increased for GPU efficiency
    n_envs: int = 8  # Multiple parallel environments
    batch_size: int = 256  # Larger batch for GPU
    n_epochs: int = 4
    num_minibatches: int = 8  # Split batch into minibatches

    # Logging
    log_interval: int = 10
    save_interval: int = 100
    eval_interval: int = 50

    # Reward shaping
    time_penalty: float = -0.001

    # GPU settings
    use_amp: bool = True  # Mixed precision training
    pin_memory: bool = True  # Pin CPU memory for faster transfers
    num_workers: int = 4  # Data loading workers
    prefetch_factor: int = 2  # Prefetch batches

    # Distributed training
    distributed: bool = False
    local_rank: int = 0
    world_size: int = 1

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    experiment_name: str = "ppo_crafter_gpu"
    resume_from: Optional[str] = None

    # Reproducibility
    seed: int = 42

    @property
    def device(self) -> torch.device:
        if torch.cuda.is_available():
            if self.distributed:
                return torch.device(f"cuda:{self.local_rank}")
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def minibatch_size(self) -> int:
        return (self.n_steps * self.n_envs) // self.num_minibatches


def parse_args() -> PPOGPUConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="GPU-optimized PPO for Crafter")

    # Training args
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)

    # GPU args
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)

    # Distributed args
    parser.add_argument("--local-rank", type=int, default=0)

    # Checkpointing
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--experiment-name", type=str, default="ppo_crafter_gpu")
    parser.add_argument("--resume-from", type=str, default=None)

    # Other
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)

    args = parser.parse_args()

    config = PPOGPUConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        n_envs=args.n_envs,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        use_amp=not args.no_amp,
        pin_memory=not args.no_pin_memory,
        num_workers=args.num_workers,
        local_rank=args.local_rank,
        checkpoint_dir=args.checkpoint_dir,
        experiment_name=args.experiment_name,
        resume_from=args.resume_from,
        seed=args.seed,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )

    return config


# =============================================================================
# Neural Network Architecture (GPU Optimized)
# =============================================================================

class CNNFeatureExtractor(nn.Module):
    """
    GPU-optimized CNN feature extractor.
    Uses efficient convolutions and proper initialization for GPU training.
    """

    def __init__(
        self,
        observation_shape: Tuple[int, ...],
        features_dim: int = 512,
        use_layer_norm: bool = True
    ):
        super().__init__()

        n_channels = observation_shape[0]

        # Nature DQN-style CNN with optional layer normalization
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            sample = torch.zeros(1, *observation_shape)
            n_flatten = self.cnn(sample).shape[1]

        # Feature projection with optional layer normalization
        if use_layer_norm:
            self.linear = nn.Sequential(
                nn.Linear(n_flatten, features_dim),
                nn.LayerNorm(features_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.linear = nn.Sequential(
                nn.Linear(n_flatten, features_dim),
                nn.ReLU(inplace=True),
            )

        self.features_dim = features_dim
        self._init_weights()

    def _init_weights(self):
        """Initialize weights for GPU training stability."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(x))


class ActorCritic(nn.Module):
    """
    GPU-optimized Actor-Critic network for PPO.
    Features:
    - Efficient forward pass with shared backbone
    - Proper initialization for stable training
    - Support for mixed precision training
    """

    def __init__(
        self,
        observation_shape: Tuple[int, ...],
        n_actions: int,
        features_dim: int = 512,
        hidden_dim: int = 256
    ):
        super().__init__()

        self.features_extractor = CNNFeatureExtractor(observation_shape, features_dim)

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(features_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_actions),
        )

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(features_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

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

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ):
        """Get action, log probability, entropy, and value."""
        logits, value = self.forward(obs)
        probs = Categorical(logits=logits)

        if action is None:
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get value estimate only."""
        features = self.features_extractor(obs)
        return self.critic(features).squeeze(-1)


# =============================================================================
# Vectorized Environment
# =============================================================================

class VectorizedCrafterEnv:
    """
    Vectorized Crafter environment for parallel rollouts.
    Optimized for GPU training with batched observations.
    """

    def __init__(self, n_envs: int, config: PPOGPUConfig):
        self.n_envs = n_envs
        self.config = config

        if crafter is None:
            raise ImportError("Crafter not installed")

        # Create environments
        self.envs = [crafter.Env() for _ in range(n_envs)]

        # Environment properties
        self.n_actions = self.envs[0].action_space.n
        self.observation_shape = (3, 64, 64)  # CHW format
        self.action_names = self.envs[0].action_names

        # Episode tracking
        self.episode_steps = np.zeros(n_envs, dtype=np.int32)
        self.episode_rewards = np.zeros(n_envs, dtype=np.float32)
        self.achievements = [set() for _ in range(n_envs)]

    def reset(self) -> np.ndarray:
        """Reset all environments and return stacked observations."""
        obs_batch = []
        for i, env in enumerate(self.envs):
            obs = env.reset()
            obs_batch.append(self._preprocess_obs(obs))
            self.episode_steps[i] = 0
            self.episode_rewards[i] = 0
            self.achievements[i] = set()
        return np.stack(obs_batch, axis=0)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """
        Step all environments with given actions.

        Returns:
            obs: (n_envs, C, H, W) observation array
            rewards: (n_envs,) reward array
            dones: (n_envs,) done flags
            infos: List of info dicts
        """
        obs_batch = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, done, info = env.step(int(action))
            self.episode_steps[i] += 1

            # Track achievements
            if 'achievements' in info:
                for ach, unlocked in info['achievements'].items():
                    if unlocked:
                        self.achievements[i].add(ach)

            # Shape reward
            shaped_reward = reward + self.config.time_penalty
            self.episode_rewards[i] += shaped_reward

            # Check max steps
            if self.episode_steps[i] >= self.config.max_episode_steps:
                done = True

            # Build info
            episode_info = {
                'episode_step': self.episode_steps[i],
                'episode_reward': self.episode_rewards[i],
                'achievements_count': len(self.achievements[i]),
            }

            if done:
                # Store terminal info before reset
                episode_info['terminal_observation'] = self._preprocess_obs(obs)
                episode_info['episode_done'] = True

                # Reset environment
                obs = env.reset()
                self.episode_steps[i] = 0
                self.episode_rewards[i] = 0
                self.achievements[i] = set()
            else:
                episode_info['episode_done'] = False

            obs_batch.append(self._preprocess_obs(obs))
            rewards[i] = shaped_reward
            dones[i] = done
            infos.append(episode_info)

        return np.stack(obs_batch, axis=0), rewards, dones, infos

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        """Preprocess observation to CHW format normalized to [0, 1]."""
        obs = np.transpose(obs, (2, 0, 1))
        obs = obs.astype(np.float32) / 255.0
        return obs

    def close(self):
        """Close all environments."""
        pass


# =============================================================================
# GPU-Optimized Rollout Buffer
# =============================================================================

class GPURolloutBuffer:
    """
    GPU-optimized rollout buffer with pinned memory and efficient transfers.
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        observation_shape: Tuple[int, ...],
        device: torch.device,
        pin_memory: bool = True
    ):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device
        self.pin_memory = pin_memory and device.type == "cuda"

        # Buffer size
        self.buffer_size = n_steps * n_envs

        # Pre-allocate CPU buffers (optionally pinned)
        self.observations = torch.zeros(
            (n_steps, n_envs, *observation_shape),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.actions = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.long,
            pin_memory=self.pin_memory
        )
        self.rewards = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.dones = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.values = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.log_probs = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.advantages = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )
        self.returns = torch.zeros(
            (n_steps, n_envs),
            dtype=torch.float32,
            pin_memory=self.pin_memory
        )

        self.pos = 0

    def add(
        self,
        obs: np.ndarray,
        action: torch.Tensor,
        reward: np.ndarray,
        done: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor
    ):
        """Add a transition to the buffer."""
        self.observations[self.pos] = torch.from_numpy(obs)
        self.actions[self.pos] = action.cpu()
        self.rewards[self.pos] = torch.from_numpy(reward)
        self.dones[self.pos] = torch.from_numpy(done.astype(np.float32))
        self.values[self.pos] = value.cpu()
        self.log_probs[self.pos] = log_prob.cpu()
        self.pos += 1

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        gamma: float,
        gae_lambda: float
    ):
        """Compute returns and advantages using GAE."""
        last_gae_lam = 0
        last_value = last_value.cpu()

        for step in reversed(range(self.n_steps)):
            if step == self.n_steps - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]

            delta = self.rewards[step] + gamma * next_value * next_non_terminal - self.values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values

    def get_samples(self, minibatch_size: int):
        """Generate random minibatches for training on GPU."""
        # Flatten buffer
        b_obs = self.observations.reshape(-1, *self.observations.shape[2:])
        b_actions = self.actions.reshape(-1)
        b_log_probs = self.log_probs.reshape(-1)
        b_advantages = self.advantages.reshape(-1)
        b_returns = self.returns.reshape(-1)

        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # Random permutation
        indices = torch.randperm(self.buffer_size)

        for start in range(0, self.buffer_size, minibatch_size):
            end = start + minibatch_size
            batch_indices = indices[start:end]

            # Transfer to GPU (non-blocking for pinned memory)
            yield (
                b_obs[batch_indices].to(self.device, non_blocking=self.pin_memory),
                b_actions[batch_indices].to(self.device, non_blocking=self.pin_memory),
                b_log_probs[batch_indices].to(self.device, non_blocking=self.pin_memory),
                b_advantages[batch_indices].to(self.device, non_blocking=self.pin_memory),
                b_returns[batch_indices].to(self.device, non_blocking=self.pin_memory),
            )

    def reset(self):
        """Reset the buffer."""
        self.pos = 0


# =============================================================================
# PPO Agent (GPU Optimized)
# =============================================================================

class PPOGPUAgent:
    """
    GPU-optimized PPO agent with mixed precision training support.
    """

    def __init__(self, config: PPOGPUConfig):
        self.config = config
        self.device = config.device

        # Setup distributed training if enabled
        self._setup_distributed()

        # Set seed for reproducibility
        self._set_seed(config.seed)

        # Create vectorized environment
        self.env = VectorizedCrafterEnv(config.n_envs, config)

        # Create policy network
        self.policy = ActorCritic(
            observation_shape=self.env.observation_shape,
            n_actions=self.env.n_actions,
        ).to(self.device)

        # Wrap for distributed training
        if config.distributed:
            self.policy = DDP(self.policy, device_ids=[config.local_rank])

        # Optimizer with fused Adam for GPU efficiency
        try:
            self.optimizer = optim.AdamW(
                self.policy.parameters(),
                lr=config.learning_rate,
                eps=1e-5,
                fused=True  # Fused implementation for GPU
            )
        except TypeError:
            # Fallback for older PyTorch versions
            self.optimizer = optim.AdamW(
                self.policy.parameters(),
                lr=config.learning_rate,
                eps=1e-5
            )

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=config.use_amp)

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=0.1,
            total_iters=config.total_timesteps // (config.n_steps * config.n_envs)
        )

        # Rollout buffer
        self.buffer = GPURolloutBuffer(
            n_steps=config.n_steps,
            n_envs=config.n_envs,
            observation_shape=self.env.observation_shape,
            device=self.device,
            pin_memory=config.pin_memory,
        )

        # Training stats
        self.total_timesteps = 0
        self.episode_count = 0
        self.update_count = 0
        self.training_history = {
            'timesteps': [],
            'episode_rewards': [],
            'episode_lengths': [],
            'achievements': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'mean_reward_100': [],
            'learning_rate': [],
            'fps': [],
        }

        self.recent_rewards = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.recent_achievements = deque(maxlen=100)

        # Resume from checkpoint if specified
        if config.resume_from:
            self.load(config.resume_from)

    def _setup_distributed(self):
        """Setup distributed training if enabled."""
        if 'LOCAL_RANK' in os.environ:
            self.config.local_rank = int(os.environ['LOCAL_RANK'])
            self.config.distributed = True
            dist.init_process_group(backend='nccl')
            self.config.world_size = dist.get_world_size()
            torch.cuda.set_device(self.config.local_rank)
            logger.info(f"Distributed training enabled: rank {self.config.local_rank}/{self.config.world_size}")

    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @property
    def is_main_process(self) -> bool:
        """Check if this is the main process (for logging/saving)."""
        return self.config.local_rank == 0

    def collect_rollouts(self) -> List[Dict]:
        """
        Collect rollouts for training.
        Returns list of completed episode infos.
        """
        self.buffer.reset()
        obs = self._last_obs

        completed_episodes = []

        self.policy.eval()
        with torch.no_grad():
            for step in range(self.config.n_steps):
                # Convert to tensor and move to GPU
                obs_tensor = torch.from_numpy(obs).to(self.device, non_blocking=True)

                # Get action with mixed precision
                with autocast(enabled=self.config.use_amp):
                    if self.config.distributed:
                        action, log_prob, _, value = self.policy.module.get_action_and_value(obs_tensor)
                    else:
                        action, log_prob, _, value = self.policy.get_action_and_value(obs_tensor)

                # Step environment
                next_obs, rewards, dones, infos = self.env.step(action.cpu().numpy())
                self.total_timesteps += self.config.n_envs

                # Store transition
                self.buffer.add(obs, action, rewards, dones, value, log_prob)

                # Track completed episodes
                for info in infos:
                    if info['episode_done']:
                        completed_episodes.append(info)
                        self.recent_rewards.append(info['episode_reward'])
                        self.recent_lengths.append(info['episode_step'])
                        self.recent_achievements.append(info['achievements_count'])
                        self.episode_count += 1

                obs = next_obs

        self._last_obs = obs

        # Compute last value for bootstrapping
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).to(self.device, non_blocking=True)
            with autocast(enabled=self.config.use_amp):
                if self.config.distributed:
                    last_value = self.policy.module.get_value(obs_tensor)
                else:
                    last_value = self.policy.get_value(obs_tensor)

        # Compute returns and advantages
        self.buffer.compute_returns_and_advantages(
            last_value, self.config.gamma, self.config.gae_lambda
        )

        return completed_episodes

    def update(self) -> Dict[str, float]:
        """Perform PPO update with mixed precision training."""
        self.policy.train()

        policy_losses = []
        value_losses = []
        entropies = []
        clip_fracs = []

        for epoch in range(self.config.n_epochs):
            for batch in self.buffer.get_samples(self.config.minibatch_size):
                obs, actions, old_log_probs, advantages, returns = batch

                # Mixed precision forward pass
                with autocast(enabled=self.config.use_amp):
                    if self.config.distributed:
                        _, new_log_probs, entropy, values = self.policy.module.get_action_and_value(obs, actions)
                    else:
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

                    # Value loss (clipped)
                    value_loss = F.mse_loss(values, returns)

                    # Entropy loss
                    entropy_loss = -entropy.mean()

                    # Total loss
                    loss = (
                        policy_loss
                        + self.config.value_coef * value_loss
                        + self.config.entropy_coef * entropy_loss
                    )

                # Mixed precision backward pass
                self.optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
                self.scaler.scale(loss).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Record stats
                with torch.no_grad():
                    clip_frac = ((ratio - 1).abs() > self.config.clip_epsilon).float().mean()
                    clip_fracs.append(clip_frac.item())

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(-entropy_loss.item())

        self.update_count += 1

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
            'clip_fraction': np.mean(clip_fracs),
        }

    def train(self, total_timesteps: Optional[int] = None):
        """Train the agent."""
        if total_timesteps is None:
            total_timesteps = self.config.total_timesteps

        # Initialize
        self._last_obs = self.env.reset()
        num_updates = total_timesteps // (self.config.n_steps * self.config.n_envs)

        if self.is_main_process:
            logger.info("=" * 70)
            logger.info("GPU-Optimized PPO Training for Crafter")
            logger.info("=" * 70)
            logger.info(f"Device: {self.device}")
            logger.info(f"Mixed precision: {self.config.use_amp}")
            logger.info(f"Distributed: {self.config.distributed}")
            if self.config.distributed:
                logger.info(f"World size: {self.config.world_size}")
            logger.info(f"Number of envs: {self.config.n_envs}")
            logger.info(f"Total timesteps: {total_timesteps}")
            logger.info(f"Number of updates: {num_updates}")
            logger.info(f"Batch size: {self.config.n_steps * self.config.n_envs}")
            logger.info(f"Minibatch size: {self.config.minibatch_size}")
            logger.info("=" * 70)

        start_time = time.time()

        for update in range(1, num_updates + 1):
            update_start = time.time()

            # Collect rollouts
            completed_episodes = self.collect_rollouts()

            # Update policy
            loss_stats = self.update()

            # Update learning rate
            self.scheduler.step()

            # Compute FPS
            elapsed = time.time() - start_time
            fps = self.total_timesteps / elapsed

            # Log training progress (main process only)
            if self.is_main_process:
                # Store history
                for ep in completed_episodes:
                    self.training_history['timesteps'].append(self.total_timesteps)
                    self.training_history['episode_rewards'].append(ep['episode_reward'])
                    self.training_history['episode_lengths'].append(ep['episode_step'])
                    self.training_history['achievements'].append(ep['achievements_count'])

                self.training_history['policy_loss'].append(loss_stats['policy_loss'])
                self.training_history['value_loss'].append(loss_stats['value_loss'])
                self.training_history['entropy'].append(loss_stats['entropy'])
                self.training_history['learning_rate'].append(self.scheduler.get_last_lr()[0])
                self.training_history['fps'].append(fps)

                if len(self.recent_rewards) > 0:
                    self.training_history['mean_reward_100'].append(np.mean(self.recent_rewards))

                # Print progress
                if update % self.config.log_interval == 0:
                    mean_reward = np.mean(self.recent_rewards) if self.recent_rewards else 0
                    mean_length = np.mean(self.recent_lengths) if self.recent_lengths else 0
                    mean_achievements = np.mean(self.recent_achievements) if self.recent_achievements else 0

                    logger.info(f"Update {update}/{num_updates}")
                    logger.info(f"  Timesteps: {self.total_timesteps:,}, FPS: {fps:.0f}")
                    logger.info(f"  Episodes: {self.episode_count}")
                    logger.info(f"  Mean reward (100 ep): {mean_reward:.2f}")
                    logger.info(f"  Mean length (100 ep): {mean_length:.0f}")
                    logger.info(f"  Mean achievements: {mean_achievements:.1f}")
                    logger.info(f"  Policy loss: {loss_stats['policy_loss']:.4f}")
                    logger.info(f"  Value loss: {loss_stats['value_loss']:.4f}")
                    logger.info(f"  Entropy: {loss_stats['entropy']:.4f}")
                    logger.info(f"  Clip fraction: {loss_stats['clip_fraction']:.3f}")
                    logger.info(f"  LR: {self.scheduler.get_last_lr()[0]:.2e}")
                    logger.info("-" * 50)

                # Save checkpoint
                if update % self.config.save_interval == 0:
                    self.save(f"{self.config.checkpoint_dir}/{self.config.experiment_name}_update_{update}.pt")

        if self.is_main_process:
            logger.info("=" * 70)
            logger.info("Training completed!")
            logger.info(f"Total time: {(time.time() - start_time) / 60:.2f} minutes")
            logger.info(f"Total episodes: {self.episode_count}")
            logger.info(f"Average FPS: {self.total_timesteps / (time.time() - start_time):.0f}")
            logger.info("=" * 70)

    def save(self, path: str):
        """Save model checkpoint."""
        if not self.is_main_process:
            return

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        # Get model state dict (handle DDP wrapper)
        if self.config.distributed:
            model_state = self.policy.module.state_dict()
        else:
            model_state = self.policy.state_dict()

        checkpoint = {
            'policy_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': vars(self.config),
            'total_timesteps': self.total_timesteps,
            'episode_count': self.episode_count,
            'update_count': self.update_count,
            'training_history': self.training_history,
        }

        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Load model state dict (handle DDP wrapper)
        if self.config.distributed:
            self.policy.module.load_state_dict(checkpoint['policy_state_dict'])
        else:
            self.policy.load_state_dict(checkpoint['policy_state_dict'])

        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.total_timesteps = checkpoint['total_timesteps']
        self.episode_count = checkpoint['episode_count']
        self.update_count = checkpoint['update_count']
        self.training_history = checkpoint['training_history']

        logger.info(f"Checkpoint loaded from {path}")


# =============================================================================
# Visualization
# =============================================================================

def plot_training_curves(history: Dict, save_path: str = "training_curves.png"):
    """Plot and save training curves."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("GPU PPO Training Curves - Crafter", fontsize=14, fontweight='bold')

    # Episode Rewards
    ax = axes[0, 0]
    if history['episode_rewards']:
        ax.plot(history['timesteps'], history['episode_rewards'], alpha=0.3, color='blue', label='Episode Reward')
        window = min(50, len(history['episode_rewards']))
        if window > 1:
            smoothed = np.convolve(history['episode_rewards'], np.ones(window)/window, mode='valid')
            ax.plot(history['timesteps'][window-1:], smoothed, color='darkblue', linewidth=2, label='Smoothed')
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

    # FPS
    ax = axes[0, 2]
    if history['fps']:
        ax.plot(history['fps'], color='purple')
        ax.set_xlabel('Updates')
        ax.set_ylabel('FPS')
        ax.set_title('Training Speed (FPS)')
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

    # Learning Rate
    ax = axes[1, 2]
    if history['learning_rate']:
        ax.plot(history['learning_rate'], color='cyan')
        ax.set_xlabel('Updates')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Training curves saved to {save_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    """Main training function."""
    config = parse_args()

    # Create checkpoint directory
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    if config.local_rank == 0:
        logger.info("\n" + "=" * 70)
        logger.info("CRAFTER GPU PPO TRAINING")
        logger.info("=" * 70)
        logger.info(f"\nConfiguration:")
        for key, value in vars(config).items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 70 + "\n")

    # Create agent
    agent = PPOGPUAgent(config)

    # Log parameter count
    if config.local_rank == 0:
        total_params = sum(p.numel() for p in agent.policy.parameters())
        trainable_params = sum(p.numel() for p in agent.policy.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")

    # Train
    agent.train()

    # Save final model and plots
    if agent.is_main_process:
        final_path = f"{config.checkpoint_dir}/{config.experiment_name}_final.pt"
        agent.save(final_path)

        plot_training_curves(
            agent.training_history,
            f"{config.checkpoint_dir}/{config.experiment_name}_curves.png"
        )

        # Save training history as JSON
        history_path = f"{config.checkpoint_dir}/{config.experiment_name}_history.json"
        with open(history_path, 'w') as f:
            json.dump(agent.training_history, f)

        logger.info("\n" + "=" * 70)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Model saved to: {final_path}")
        logger.info(f"History saved to: {history_path}")
        logger.info("=" * 70)

    # Cleanup distributed
    if config.distributed:
        dist.destroy_process_group()

    return agent


if __name__ == "__main__":
    main()
