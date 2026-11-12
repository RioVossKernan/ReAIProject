"""
Replay Buffer for DreamerV3 World Model Training

This module implements an efficient replay buffer that stores
environment transitions and samples sequences for training.
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional
from collections import defaultdict
import pickle


class EpisodeBuffer:
    """Buffer that stores complete episodes."""

    def __init__(self, capacity: int = 1000):
        """
        Initialize episode buffer.

        Args:
            capacity: Maximum number of episodes to store
        """
        self.capacity = capacity
        self.episodes = []
        self.total_steps = 0

    def add_episode(self, episode: Dict[str, np.ndarray]):
        """
        Add a complete episode to the buffer.

        Args:
            episode: Dictionary containing arrays for obs, action, reward, etc.
        """
        if len(self.episodes) >= self.capacity:
            # Remove oldest episode
            removed = self.episodes.pop(0)
            self.total_steps -= len(removed['reward'])

        self.episodes.append(episode)
        self.total_steps += len(episode['reward'])

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def num_steps(self) -> int:
        return self.total_steps


class ReplayBuffer:
    """
    Replay buffer for world model training.

    Stores transitions and samples fixed-length sequences for training.
    Supports efficient storage of image observations.
    """

    def __init__(
        self,
        capacity: int = 1_000_000,
        obs_shape: Tuple[int, ...] = (64, 64, 3),
        action_size: int = 17,
        sequence_length: int = 64,
    ):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            obs_shape: Shape of observations
            action_size: Size of action space
            sequence_length: Length of sequences to sample
        """
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.action_size = action_size
        self.sequence_length = sequence_length

        # Storage
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.action = np.zeros((capacity, action_size), dtype=np.float32)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.is_first = np.zeros(capacity, dtype=np.bool_)
        self.is_terminal = np.zeros(capacity, dtype=np.bool_)

        # Pointers
        self.index = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        is_first: bool,
        is_terminal: bool,
    ):
        """
        Add a single transition.

        Args:
            obs: Observation
            action: Action (one-hot encoded)
            reward: Reward
            is_first: Whether this is the first step of an episode
            is_terminal: Whether this is the terminal step
        """
        self.obs[self.index] = obs
        self.action[self.index] = action
        self.reward[self.index] = reward
        self.is_first[self.index] = is_first
        self.is_terminal[self.index] = is_terminal

        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        is_first: np.ndarray,
        is_terminal: np.ndarray,
    ):
        """Add a batch of transitions (vectorized)."""
        batch_size = len(obs)

        # Calculate indices for batch insertion
        if self.index + batch_size <= self.capacity:
            # Simple case: no wrap-around
            end_idx = self.index + batch_size
            self.obs[self.index:end_idx] = obs
            self.action[self.index:end_idx] = action
            self.reward[self.index:end_idx] = reward
            self.is_first[self.index:end_idx] = is_first
            self.is_terminal[self.index:end_idx] = is_terminal
            self.index = end_idx % self.capacity
        else:
            # Handle wrap-around
            first_part = self.capacity - self.index
            self.obs[self.index:] = obs[:first_part]
            self.action[self.index:] = action[:first_part]
            self.reward[self.index:] = reward[:first_part]
            self.is_first[self.index:] = is_first[:first_part]
            self.is_terminal[self.index:] = is_terminal[:first_part]

            second_part = batch_size - first_part
            self.obs[:second_part] = obs[first_part:]
            self.action[:second_part] = action[first_part:]
            self.reward[:second_part] = reward[first_part:]
            self.is_first[:second_part] = is_first[first_part:]
            self.is_terminal[:second_part] = is_terminal[first_part:]
            self.index = second_part

        self.size = min(self.size + batch_size, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device('cpu'),
    ) -> Dict[str, torch.Tensor]:
        """
        Sample sequences for training (vectorized for performance).

        Args:
            batch_size: Number of sequences to sample
            device: Device to place tensors on

        Returns:
            Dictionary of batched sequences
        """
        # Vectorized valid starting points calculation
        max_start = self.size - self.sequence_length
        if max_start <= 0:
            raise ValueError(f"Buffer size {self.size} too small for sequence length {self.sequence_length}")

        # Sample starting indices directly (all starts are valid since is_first handles episode boundaries)
        if max_start < batch_size:
            indices = np.random.randint(0, max_start, size=batch_size)
        else:
            indices = np.random.choice(max_start, size=batch_size, replace=False)

        # Create index array for vectorized gathering: [batch_size, sequence_length]
        # Each row is [start, start+1, start+2, ..., start+seq_len-1]
        offsets = np.arange(self.sequence_length)
        all_indices = (indices[:, np.newaxis] + offsets) % self.size  # [batch_size, seq_len]

        # Vectorized gather using advanced indexing (MUCH faster than loops)
        obs = self.obs[all_indices]  # [batch_size, seq_len, H, W, C]
        action = self.action[all_indices]  # [batch_size, seq_len, action_size]
        reward = self.reward[all_indices]  # [batch_size, seq_len]
        is_first = self.is_first[all_indices]  # [batch_size, seq_len]
        is_terminal = self.is_terminal[all_indices]  # [batch_size, seq_len]

        # Efficient tensor creation with non_blocking transfer for GPU
        if device.type == 'cuda':
            return {
                'obs': torch.from_numpy(obs).pin_memory().to(device, non_blocking=True),
                'action': torch.from_numpy(action).pin_memory().to(device, non_blocking=True),
                'reward': torch.from_numpy(reward).pin_memory().to(device, non_blocking=True),
                'is_first': torch.from_numpy(is_first).pin_memory().to(device, non_blocking=True),
                'is_terminal': torch.from_numpy(is_terminal).pin_memory().to(device, non_blocking=True),
            }
        else:
            return {
                'obs': torch.from_numpy(obs).to(device),
                'action': torch.from_numpy(action).to(device),
                'reward': torch.from_numpy(reward).to(device),
                'is_first': torch.from_numpy(is_first).to(device),
                'is_terminal': torch.from_numpy(is_terminal).to(device),
            }

    def __len__(self) -> int:
        return self.size

    def save(self, path: str):
        """Save buffer to disk."""
        data = {
            'obs': self.obs[:self.size],
            'action': self.action[:self.size],
            'reward': self.reward[:self.size],
            'is_first': self.is_first[:self.size],
            'is_terminal': self.is_terminal[:self.size],
            'size': self.size,
            'index': self.index,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Buffer saved to {path} ({self.size} transitions)")

    def load(self, path: str):
        """Load buffer from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        size = data['size']
        self.obs[:size] = data['obs']
        self.action[:size] = data['action']
        self.reward[:size] = data['reward']
        self.is_first[:size] = data['is_first']
        self.is_terminal[:size] = data['is_terminal']
        self.size = size
        self.index = data['index']
        print(f"Buffer loaded from {path} ({self.size} transitions)")


class SequenceDataset:
    """Dataset that wraps ReplayBuffer for efficient sampling."""

    def __init__(self, buffer: ReplayBuffer, batch_size: int, device: torch.device):
        self.buffer = buffer
        self.batch_size = batch_size
        self.device = device

    def sample(self) -> Dict[str, torch.Tensor]:
        """Sample a batch of sequences."""
        return self.buffer.sample(self.batch_size, self.device)

    def __len__(self) -> int:
        return len(self.buffer) // self.buffer.sequence_length


if __name__ == "__main__":
    # Test replay buffer
    buffer = ReplayBuffer(
        capacity=10000,
        obs_shape=(64, 64, 3),
        action_size=17,
        sequence_length=16,
    )

    # Add some random transitions
    for episode in range(10):
        is_first = True
        for step in range(100):
            obs = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            action = np.zeros(17, dtype=np.float32)
            action[np.random.randint(17)] = 1.0
            reward = np.random.randn()
            is_terminal = step == 99

            buffer.add(obs, action, reward, is_first, is_terminal)
            is_first = False

    print(f"Buffer size: {len(buffer)}")

    # Sample
    batch = buffer.sample(8)
    print(f"Batch shapes:")
    for k, v in batch.items():
        print(f"  {k}: {v.shape}")

    # Test save/load
    buffer.save("test_buffer.pkl")

    buffer2 = ReplayBuffer(
        capacity=10000,
        obs_shape=(64, 64, 3),
        action_size=17,
        sequence_length=16,
    )
    buffer2.load("test_buffer.pkl")

    print(f"\nLoaded buffer size: {len(buffer2)}")
    print("Replay buffer test passed!")
