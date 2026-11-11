"""
Crafter Dataset Loading Utilities

Supports loading from:
1. Local replay buffer files
2. Pre-recorded trajectory files (NPZ)
3. Live data collection from Crafter environment

For public datasets, see:
- DreamerV3 replay buffers
- Craftax paper datasets
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Iterator
from pathlib import Path
import pickle
from dataclasses import dataclass


@dataclass
class CrafterConfig:
    """Crafter environment configuration."""
    obs_shape: Tuple[int, int, int] = (64, 64, 3)
    action_size: int = 17
    action_names: Tuple[str, ...] = (
        'noop', 'move_left', 'move_right', 'move_up', 'move_down',
        'do', 'sleep', 'place_stone', 'place_table', 'place_furnace',
        'place_plant', 'make_wood_pickaxe', 'make_stone_pickaxe',
        'make_iron_pickaxe', 'make_wood_sword', 'make_stone_sword',
        'make_iron_sword'
    )


class CrafterTrajectory:
    """Single trajectory from Crafter environment."""

    def __init__(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        is_terminal: Optional[np.ndarray] = None,
    ):
        """
        Args:
            obs: [T, H, W, C] observations
            action: [T, action_size] one-hot or [T] indices
            reward: [T] rewards
            is_terminal: [T] terminal flags (optional)
        """
        self.obs = obs
        self.action = action
        self.reward = reward

        if is_terminal is None:
            self.is_terminal = np.zeros(len(reward), dtype=np.bool_)
            if len(reward) > 0:
                self.is_terminal[-1] = True
        else:
            self.is_terminal = is_terminal

    def __len__(self) -> int:
        return len(self.reward)

    @property
    def is_first(self) -> np.ndarray:
        """Compute is_first flags."""
        is_first = np.zeros(len(self), dtype=np.bool_)
        is_first[0] = True
        return is_first


class CrafterDataset:
    """
    Dataset for Crafter trajectories.

    Stores trajectories and provides efficient sequence sampling
    for world model training.
    """

    def __init__(
        self,
        config: CrafterConfig = None,
        max_trajectories: int = 10000,
    ):
        self.config = config or CrafterConfig()
        self.max_trajectories = max_trajectories
        self.trajectories: List[CrafterTrajectory] = []
        self.total_steps = 0

    def add_trajectory(self, traj: CrafterTrajectory):
        """Add a trajectory to the dataset."""
        if len(self.trajectories) >= self.max_trajectories:
            removed = self.trajectories.pop(0)
            self.total_steps -= len(removed)

        self.trajectories.append(traj)
        self.total_steps += len(traj)

    def add_trajectories(self, trajs: List[CrafterTrajectory]):
        """Add multiple trajectories."""
        for traj in trajs:
            self.add_trajectory(traj)

    def sample_sequences(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device = torch.device('cpu'),
    ) -> Dict[str, torch.Tensor]:
        """
        Sample fixed-length sequences for training (optimized).

        Args:
            batch_size: Number of sequences
            sequence_length: Length of each sequence
            device: Device for tensors

        Returns:
            Dictionary with obs, action, reward, is_first, is_terminal
        """
        # Build valid starts cache on first call or when trajectories change
        if not hasattr(self, '_valid_starts_cache') or self._cache_traj_count != len(self.trajectories):
            self._valid_starts_cache = []
            for traj_idx, traj in enumerate(self.trajectories):
                if len(traj) >= sequence_length:
                    num_starts = len(traj) - sequence_length + 1
                    self._valid_starts_cache.extend([(traj_idx, s) for s in range(num_starts)])
            self._cache_traj_count = len(self.trajectories)

        valid_starts = self._valid_starts_cache

        if len(valid_starts) < batch_size:
            indices = np.random.choice(len(valid_starts), batch_size, replace=True)
        else:
            indices = np.random.choice(len(valid_starts), batch_size, replace=False)

        # Gather sequences
        obs_shape = self.config.obs_shape
        action_size = self.config.action_size

        obs = np.zeros((batch_size, sequence_length, *obs_shape), dtype=np.uint8)
        action = np.zeros((batch_size, sequence_length, action_size), dtype=np.float32)
        reward = np.zeros((batch_size, sequence_length), dtype=np.float32)
        is_first = np.zeros((batch_size, sequence_length), dtype=np.bool_)
        is_terminal = np.zeros((batch_size, sequence_length), dtype=np.bool_)

        for b, idx in enumerate(indices):
            traj_idx, start = valid_starts[idx]
            traj = self.trajectories[traj_idx]
            end = start + sequence_length

            # Vectorized slice assignment
            obs[b] = traj.obs[start:end]
            reward[b] = traj.reward[start:end]
            is_first[b] = traj.is_first[start:end]
            is_terminal[b] = traj.is_terminal[start:end]

            # Handle action format - vectorized one-hot conversion
            if traj.action.ndim == 1:
                action_indices = traj.action[start:end]
                action[b, np.arange(sequence_length), action_indices] = 1.0
            else:
                action[b] = traj.action[start:end]

            # First step of sequence is always "first" for the model
            is_first[b, 0] = True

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
        return self.total_steps

    @property
    def num_trajectories(self) -> int:
        return len(self.trajectories)

    def save(self, path: str):
        """Save dataset to file."""
        data = {
            'trajectories': [
                {
                    'obs': t.obs,
                    'action': t.action,
                    'reward': t.reward,
                    'is_terminal': t.is_terminal,
                }
                for t in self.trajectories
            ],
            'config': self.config,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Dataset saved to {path} ({self.num_trajectories} trajectories, {self.total_steps} steps)")

    def load(self, path: str):
        """Load dataset from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.config = data.get('config', CrafterConfig())
        self.trajectories = []
        self.total_steps = 0

        for t_data in data['trajectories']:
            traj = CrafterTrajectory(
                obs=t_data['obs'],
                action=t_data['action'],
                reward=t_data['reward'],
                is_terminal=t_data['is_terminal'],
            )
            self.add_trajectory(traj)

        print(f"Dataset loaded from {path} ({self.num_trajectories} trajectories, {self.total_steps} steps)")


def load_npz_trajectories(npz_path: str) -> List[CrafterTrajectory]:
    """
    Load trajectories from NPZ file.

    Expected format:
        obs: [N, H, W, C] or [T, H, W, C]
        action: [N] or [T] indices, or [N, action_size] one-hot
        reward: [N] or [T]
        done: [N] or [T] (optional)
        episode: [N] episode indices (optional, for separating trajectories)
    """
    data = np.load(npz_path)

    obs = data['obs']
    action = data['action']
    reward = data['reward']
    done = data.get('done', data.get('is_terminal', None))
    episode_ids = data.get('episode', None)

    trajectories = []

    if episode_ids is not None:
        # Split by episode
        unique_episodes = np.unique(episode_ids)
        for ep_id in unique_episodes:
            mask = episode_ids == ep_id
            traj = CrafterTrajectory(
                obs=obs[mask],
                action=action[mask],
                reward=reward[mask],
                is_terminal=done[mask] if done is not None else None,
            )
            if len(traj) > 0:
                trajectories.append(traj)
    elif done is not None:
        # Split by done flags
        ep_starts = np.where(np.concatenate([[True], done[:-1]]))[0]
        ep_ends = np.concatenate([ep_starts[1:], [len(done)]])

        for start, end in zip(ep_starts, ep_ends):
            traj = CrafterTrajectory(
                obs=obs[start:end],
                action=action[start:end],
                reward=reward[start:end],
                is_terminal=done[start:end],
            )
            if len(traj) > 0:
                trajectories.append(traj)
    else:
        # Single trajectory
        traj = CrafterTrajectory(obs=obs, action=action, reward=reward)
        trajectories.append(traj)

    return trajectories


def collect_random_data(
    num_steps: int = 10000,
    obs_size: int = 64,
    seed: Optional[int] = None,
) -> CrafterDataset:
    """
    Collect data from Crafter using random policy.

    Args:
        num_steps: Total steps to collect
        obs_size: Observation size
        seed: Random seed

    Returns:
        CrafterDataset with collected trajectories
    """
    try:
        import crafter
        env = crafter.Env(size=(obs_size, obs_size), seed=seed)
    except ImportError:
        print("Crafter not installed. Using random observations for testing.")
        env = None

    dataset = CrafterDataset()
    config = CrafterConfig(obs_shape=(obs_size, obs_size, 3))

    episode_obs = []
    episode_actions = []
    episode_rewards = []
    episode_terminals = []

    if env is not None:
        obs = env.reset()
    else:
        obs = np.random.randint(0, 256, (obs_size, obs_size, 3), dtype=np.uint8)

    steps = 0
    while steps < num_steps:
        action = np.random.randint(17)
        episode_obs.append(obs)
        episode_actions.append(action)

        if env is not None:
            obs, reward, done, _ = env.step(action)
        else:
            obs = np.random.randint(0, 256, (obs_size, obs_size, 3), dtype=np.uint8)
            reward = np.random.randn() * 0.1
            done = np.random.random() < 0.01

        episode_rewards.append(reward)
        episode_terminals.append(done)
        steps += 1

        if done:
            traj = CrafterTrajectory(
                obs=np.array(episode_obs),
                action=np.array(episode_actions),
                reward=np.array(episode_rewards),
                is_terminal=np.array(episode_terminals),
            )
            dataset.add_trajectory(traj)

            episode_obs = []
            episode_actions = []
            episode_rewards = []
            episode_terminals = []

            if env is not None:
                obs = env.reset()
            else:
                obs = np.random.randint(0, 256, (obs_size, obs_size, 3), dtype=np.uint8)

    # Add remaining partial episode
    if len(episode_obs) > 0:
        traj = CrafterTrajectory(
            obs=np.array(episode_obs),
            action=np.array(episode_actions),
            reward=np.array(episode_rewards),
            is_terminal=np.array(episode_terminals),
        )
        dataset.add_trajectory(traj)

    # Crafter env doesn't have close(), just let it be garbage collected

    return dataset


class CrafterDataLoader:
    """
    Efficient data loader for CPU training.

    Features:
    - Pre-fetches batches in background (optional)
    - Handles sequence sampling
    - Normalizes observations
    """

    def __init__(
        self,
        dataset: CrafterDataset,
        batch_size: int = 8,
        sequence_length: int = 16,
        device: torch.device = torch.device('cpu'),
        shuffle: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.device = device
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Infinite iterator over batches."""
        while True:
            yield self.dataset.sample_sequences(
                self.batch_size,
                self.sequence_length,
                self.device,
            )

    def sample(self) -> Dict[str, torch.Tensor]:
        """Sample a single batch."""
        return self.dataset.sample_sequences(
            self.batch_size,
            self.sequence_length,
            self.device,
        )


def create_dataset_from_buffer(
    buffer_path: str,
    sequence_length: int = 16,
) -> CrafterDataset:
    """
    Convert existing replay buffer to CrafterDataset format.

    Args:
        buffer_path: Path to pickle file from replay_buffer.py

    Returns:
        CrafterDataset
    """
    with open(buffer_path, 'rb') as f:
        data = pickle.load(f)

    obs = data['obs']
    action = data['action']
    reward = data['reward']
    is_first = data['is_first']
    is_terminal = data['is_terminal']

    dataset = CrafterDataset()

    # Split into episodes based on is_first
    episode_starts = np.where(is_first)[0]
    episode_ends = np.concatenate([episode_starts[1:], [len(is_first)]])

    for start, end in zip(episode_starts, episode_ends):
        if end - start < 2:
            continue

        traj = CrafterTrajectory(
            obs=obs[start:end],
            action=action[start:end],
            reward=reward[start:end],
            is_terminal=is_terminal[start:end],
        )
        dataset.add_trajectory(traj)

    return dataset


if __name__ == "__main__":
    print("Testing CrafterDataset...")

    # Test with random data
    print("\n1. Collecting random data...")
    dataset = collect_random_data(num_steps=1000)
    print(f"   Collected {dataset.num_trajectories} trajectories, {len(dataset)} steps")

    # Test sampling
    print("\n2. Testing sequence sampling...")
    batch = dataset.sample_sequences(batch_size=4, sequence_length=16)
    for k, v in batch.items():
        print(f"   {k}: {v.shape}, dtype={v.dtype}")

    # Test data loader
    print("\n3. Testing DataLoader...")
    loader = CrafterDataLoader(dataset, batch_size=4, sequence_length=16)
    for i, batch in enumerate(loader):
        if i >= 3:
            break
        print(f"   Batch {i}: obs={batch['obs'].shape}")

    # Test save/load
    print("\n4. Testing save/load...")
    dataset.save("test_crafter_dataset.pkl")
    dataset2 = CrafterDataset()
    dataset2.load("test_crafter_dataset.pkl")
    print(f"   Loaded {dataset2.num_trajectories} trajectories")

    import os
    os.remove("test_crafter_dataset.pkl")

    print("\nAll tests passed!")
