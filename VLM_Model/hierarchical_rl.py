"""
Hierarchical Reinforcement Learning Framework
==============================================

Implements a hierarchical RL system with:
1. Meta-policy (high-level): Selects which skill to execute
2. Skill policies (low-level): Execute primitive actions

The skills and reward functions are proposed by the finetuned
LLaVA-Video model, then trained using PPO.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from skill_reward_proposer import (
    ProposedSkill,
    ProposedRewardFunction,
    CompositeRewardFunction,
    SkillRewardProposer,
    REWARD_FUNCTIONS
)


@dataclass
class SkillConfig:
    """Configuration for a skill policy."""
    name: str
    description: str
    action_space_size: int = 17  # Crafter actions
    hidden_size: int = 256
    max_steps: int = 100  # Maximum steps per skill execution
    termination_conditions: List[str] = field(default_factory=list)


@dataclass
class HierarchicalConfig:
    """Configuration for hierarchical RL system."""
    # Architecture
    obs_shape: Tuple[int, int, int] = (64, 64, 3)
    num_skills: int = 6
    action_space_size: int = 17
    hidden_size: int = 256
    feature_dim: int = 256

    # Meta-policy
    meta_policy_steps: int = 50  # Steps between skill selections
    meta_discount: float = 0.99
    meta_gae_lambda: float = 0.95

    # Skill policies
    skill_discount: float = 0.99
    skill_gae_lambda: float = 0.95
    skill_max_steps: int = 100

    # PPO
    clip_ratio: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    # Training
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_epochs: int = 4
    n_steps: int = 2048


# =============================================================================
# Neural Network Components
# =============================================================================

class CNNEncoder(nn.Module):
    """CNN encoder for visual observations."""

    def __init__(
        self,
        obs_shape: Tuple[int, int, int],
        feature_dim: int = 256
    ):
        super().__init__()

        c, h, w = obs_shape[2], obs_shape[0], obs_shape[1]

        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            conv_out = self.conv(dummy).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(conv_out, feature_dim),
            nn.ReLU(),
        )

        self.feature_dim = feature_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Handle different input formats
        if obs.dim() == 4 and obs.shape[-1] in [1, 3, 4]:
            # [B, H, W, C] -> [B, C, H, W]
            obs = obs.permute(0, 3, 1, 2)

        # Normalize
        if obs.dtype == torch.uint8:
            obs = obs.float() / 255.0

        return self.fc(self.conv(obs))


class SkillPolicy(nn.Module):
    """
    Policy network for a single skill.

    Outputs action probabilities and value estimate.
    """

    def __init__(
        self,
        feature_dim: int,
        action_space_size: int,
        hidden_size: int = 256,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.action_space_size = action_space_size

        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.ReLU(),
        )

        # Actor head
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_space_size),
        )

        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return action logits and value."""
        shared = self.shared(features)
        action_logits = self.actor(shared)
        value = self.critic(shared).squeeze(-1)
        return action_logits, value

    def get_action(
        self,
        features: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action and return action, log_prob, value."""
        action_logits, value = self.forward(features)

        dist = Categorical(logits=action_logits)

        if deterministic:
            action = action_logits.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)

        return action, log_prob, value

    def evaluate_actions(
        self,
        features: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions for PPO update."""
        action_logits, value = self.forward(features)

        dist = Categorical(logits=action_logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_prob, entropy, value


class MetaPolicy(nn.Module):
    """
    Meta-policy that selects which skill to execute.

    Takes the current observation and outputs skill selection
    probabilities and value estimate.
    """

    def __init__(
        self,
        feature_dim: int,
        num_skills: int,
        hidden_size: int = 256,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.num_skills = num_skills

        # Shared layers with attention to skill context
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Actor head (skill selection)
        self.actor = nn.Linear(hidden_size, num_skills)

        # Critic head
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return skill logits and value."""
        shared = self.shared(features)
        skill_logits = self.actor(shared)
        value = self.critic(shared).squeeze(-1)
        return skill_logits, value

    def get_skill(
        self,
        features: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample skill and return skill_id, log_prob, value."""
        skill_logits, value = self.forward(features)

        dist = Categorical(logits=skill_logits)

        if deterministic:
            skill = skill_logits.argmax(dim=-1)
        else:
            skill = dist.sample()

        log_prob = dist.log_prob(skill)

        return skill, log_prob, value

    def evaluate_skills(
        self,
        features: torch.Tensor,
        skills: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate skill selections for PPO update."""
        skill_logits, value = self.forward(features)

        dist = Categorical(logits=skill_logits)
        log_prob = dist.log_prob(skills)
        entropy = dist.entropy()

        return log_prob, entropy, value


# =============================================================================
# Hierarchical Agent
# =============================================================================

class HierarchicalAgent(nn.Module):
    """
    Hierarchical RL agent with meta-policy and skill policies.

    The meta-policy selects skills, and skill policies execute
    primitive actions in the environment.
    """

    def __init__(
        self,
        config: HierarchicalConfig,
        skill_configs: List[SkillConfig],
    ):
        super().__init__()

        self.config = config
        self.skill_configs = skill_configs

        # Shared visual encoder
        self.encoder = CNNEncoder(
            obs_shape=config.obs_shape,
            feature_dim=config.feature_dim
        )

        # Meta-policy
        self.meta_policy = MetaPolicy(
            feature_dim=config.feature_dim,
            num_skills=len(skill_configs),
            hidden_size=config.hidden_size,
        )

        # Skill policies
        self.skill_policies = nn.ModuleDict({
            skill.name: SkillPolicy(
                feature_dim=config.feature_dim,
                action_space_size=config.action_space_size,
                hidden_size=skill.hidden_size,
            )
            for skill in skill_configs
        })

        # Skill name to index mapping
        self.skill_names = [s.name for s in skill_configs]
        self.skill_to_idx = {name: i for i, name in enumerate(self.skill_names)}

        # Current state
        self.current_skill_idx = 0
        self.skill_step_count = 0

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation to features."""
        return self.encoder(obs)

    def select_skill(
        self,
        obs: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """Select a skill using meta-policy."""
        features = self.encode(obs)
        skill_idx, log_prob, value = self.meta_policy.get_skill(
            features, deterministic
        )
        self.current_skill_idx = skill_idx.item()
        self.skill_step_count = 0
        return self.current_skill_idx, log_prob, value

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action from current skill policy."""
        features = self.encode(obs)
        skill_name = self.skill_names[self.current_skill_idx]
        policy = self.skill_policies[skill_name]

        action, log_prob, value = policy.get_action(features, deterministic)
        self.skill_step_count += 1

        return action, log_prob, value

    def should_reselect_skill(self, info: Dict = None) -> bool:
        """Check if meta-policy should select a new skill."""
        # Time-based termination
        if self.skill_step_count >= self.config.skill_max_steps:
            return True

        # Skill-specific termination conditions
        if info is not None:
            skill_config = self.skill_configs[self.current_skill_idx]
            for condition in skill_config.termination_conditions:
                if self._check_termination(condition, info):
                    return True

        return False

    def _check_termination(self, condition: str, info: Dict) -> bool:
        """Check a termination condition."""
        try:
            # Simple condition parsing
            if ">=" in condition:
                key, threshold = condition.split(">=")
                return info.get(key.strip(), 0) >= float(threshold.strip())
            elif "<=" in condition:
                key, threshold = condition.split("<=")
                return info.get(key.strip(), 0) <= float(threshold.strip())
            elif "==" in condition:
                key, value = condition.split("==")
                return str(info.get(key.strip(), "")) == value.strip()
            else:
                return info.get(condition.strip(), False)
        except Exception:
            return False

    def get_skill_reward_function(
        self,
        skill_idx: int
    ) -> CompositeRewardFunction:
        """Get the reward function for a skill."""
        skill_config = self.skill_configs[skill_idx]
        skill_name = skill_config.name

        # Build reward function based on skill type
        conditions = []
        weights = []

        if "explore" in skill_name:
            conditions.extend([
                REWARD_FUNCTIONS["exploration"],
                REWARD_FUNCTIONS["movement"],
            ])
            weights.extend([1.0, 0.1])

        elif "gather" in skill_name or "collect" in skill_name:
            conditions.extend([
                REWARD_FUNCTIONS["resource_collection"],
                REWARD_FUNCTIONS["movement"],
            ])
            weights.extend([1.0, 0.05])

        elif "craft" in skill_name:
            conditions.extend([
                REWARD_FUNCTIONS["crafting"],
                REWARD_FUNCTIONS["achievement"],
            ])
            weights.extend([2.0, 1.0])

        elif "combat" in skill_name or "fight" in skill_name:
            conditions.extend([
                REWARD_FUNCTIONS["combat_success"],
                REWARD_FUNCTIONS["health_maintenance"],
            ])
            weights.extend([1.0, 0.5])

        else:
            # Default skill reward
            conditions.extend([
                REWARD_FUNCTIONS["achievement"],
                REWARD_FUNCTIONS["survival_time"],
            ])
            weights.extend([1.0, 0.01])

        return CompositeRewardFunction(conditions, weights)


# =============================================================================
# Rollout Buffer for Hierarchical RL
# =============================================================================

class HierarchicalRolloutBuffer:
    """
    Stores rollout data for both meta-policy and skill policies.
    """

    def __init__(
        self,
        buffer_size: int,
        obs_shape: Tuple[int, int, int],
        num_skills: int,
        device: torch.device,
    ):
        self.buffer_size = buffer_size
        self.obs_shape = obs_shape
        self.num_skills = num_skills
        self.device = device

        self.reset()

    def reset(self):
        """Reset buffers."""
        # Meta-policy data
        self.meta_obs = []
        self.meta_skills = []
        self.meta_log_probs = []
        self.meta_values = []
        self.meta_rewards = []
        self.meta_dones = []

        # Skill policy data (per skill)
        self.skill_obs = {i: [] for i in range(self.num_skills)}
        self.skill_actions = {i: [] for i in range(self.num_skills)}
        self.skill_log_probs = {i: [] for i in range(self.num_skills)}
        self.skill_values = {i: [] for i in range(self.num_skills)}
        self.skill_rewards = {i: [] for i in range(self.num_skills)}
        self.skill_dones = {i: [] for i in range(self.num_skills)}

        self.ptr = 0

    def add_meta_transition(
        self,
        obs: torch.Tensor,
        skill: int,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: float,
        done: bool,
    ):
        """Add meta-policy transition."""
        self.meta_obs.append(obs.cpu())
        self.meta_skills.append(skill)
        self.meta_log_probs.append(log_prob.cpu())
        self.meta_values.append(value.cpu())
        self.meta_rewards.append(reward)
        self.meta_dones.append(done)

    def add_skill_transition(
        self,
        skill_idx: int,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: float,
        done: bool,
    ):
        """Add skill policy transition."""
        self.skill_obs[skill_idx].append(obs.cpu())
        self.skill_actions[skill_idx].append(action.cpu())
        self.skill_log_probs[skill_idx].append(log_prob.cpu())
        self.skill_values[skill_idx].append(value.cpu())
        self.skill_rewards[skill_idx].append(reward)
        self.skill_dones[skill_idx].append(done)

    def compute_returns_and_advantages(
        self,
        last_values: Dict[str, torch.Tensor],
        gamma: float,
        gae_lambda: float,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Compute returns and GAE advantages."""
        results = {}

        # Meta-policy
        if self.meta_rewards:
            meta_returns, meta_advantages = self._compute_gae(
                self.meta_values,
                self.meta_rewards,
                self.meta_dones,
                last_values.get("meta", torch.tensor(0.0)),
                gamma,
                gae_lambda,
            )
            results["meta"] = (meta_returns, meta_advantages)

        # Skill policies
        for skill_idx in range(self.num_skills):
            if self.skill_rewards[skill_idx]:
                returns, advantages = self._compute_gae(
                    self.skill_values[skill_idx],
                    self.skill_rewards[skill_idx],
                    self.skill_dones[skill_idx],
                    last_values.get(f"skill_{skill_idx}", torch.tensor(0.0)),
                    gamma,
                    gae_lambda,
                )
                results[f"skill_{skill_idx}"] = (returns, advantages)

        return results

    def _compute_gae(
        self,
        values: List[torch.Tensor],
        rewards: List[float],
        dones: List[bool],
        last_value: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages."""
        values = torch.stack(values) if values else torch.tensor([])
        rewards = torch.tensor(rewards, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        T = len(rewards)
        advantages = torch.zeros(T)
        last_gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        return returns, advantages

    def get_batches(
        self,
        batch_size: int,
        returns_advantages: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[str, List[Dict[str, torch.Tensor]]]:
        """Get mini-batches for training."""
        batches = {}

        # Meta-policy batches
        if "meta" in returns_advantages:
            meta_data = {
                "obs": torch.stack(self.meta_obs),
                "skills": torch.tensor(self.meta_skills),
                "log_probs": torch.stack(self.meta_log_probs),
                "values": torch.stack(self.meta_values),
                "returns": returns_advantages["meta"][0],
                "advantages": returns_advantages["meta"][1],
            }
            batches["meta"] = self._create_batches(meta_data, batch_size)

        # Skill policy batches
        for skill_idx in range(self.num_skills):
            key = f"skill_{skill_idx}"
            if key in returns_advantages and self.skill_obs[skill_idx]:
                skill_data = {
                    "obs": torch.stack(self.skill_obs[skill_idx]),
                    "actions": torch.stack(self.skill_actions[skill_idx]),
                    "log_probs": torch.stack(self.skill_log_probs[skill_idx]),
                    "values": torch.stack(self.skill_values[skill_idx]),
                    "returns": returns_advantages[key][0],
                    "advantages": returns_advantages[key][1],
                }
                batches[key] = self._create_batches(skill_data, batch_size)

        return batches

    def _create_batches(
        self,
        data: Dict[str, torch.Tensor],
        batch_size: int,
    ) -> List[Dict[str, torch.Tensor]]:
        """Create mini-batches from data."""
        n_samples = len(data["obs"])
        indices = torch.randperm(n_samples)

        batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]

            batch = {k: v[batch_indices] for k, v in data.items()}
            batches.append(batch)

        return batches


# =============================================================================
# Hierarchical PPO Trainer
# =============================================================================

class HierarchicalPPOTrainer:
    """
    Trains the hierarchical agent using PPO.
    """

    def __init__(
        self,
        agent: HierarchicalAgent,
        config: HierarchicalConfig,
        device: torch.device,
    ):
        self.agent = agent.to(device)
        self.config = config
        self.device = device

        # Optimizers
        self.meta_optimizer = torch.optim.Adam(
            list(agent.encoder.parameters()) + list(agent.meta_policy.parameters()),
            lr=config.learning_rate,
        )

        self.skill_optimizers = {
            name: torch.optim.Adam(
                policy.parameters(),
                lr=config.learning_rate,
            )
            for name, policy in agent.skill_policies.items()
        }

        # Rollout buffer
        self.buffer = HierarchicalRolloutBuffer(
            buffer_size=config.n_steps,
            obs_shape=config.obs_shape,
            num_skills=len(agent.skill_configs),
            device=device,
        )

        # Statistics
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)

    def collect_rollouts(
        self,
        env: Any,
        n_steps: int,
    ) -> float:
        """Collect rollouts from the environment."""
        self.agent.eval()
        self.buffer.reset()

        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        obs = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)

        episode_reward = 0.0
        episode_length = 0
        total_reward = 0.0

        # Initial skill selection
        skill_idx, meta_log_prob, meta_value = self.agent.select_skill(obs)
        skill_start_obs = obs.clone()
        skill_cumulative_reward = 0.0

        for step in range(n_steps):
            # Get action from current skill
            action, log_prob, value = self.agent.get_action(obs)
            action_np = action.cpu().numpy()[0]

            # Step environment
            result = env.step(action_np)
            if len(result) == 5:
                next_obs, reward, terminated, truncated, info = result
                done = terminated or truncated
            else:
                next_obs, reward, done, info = result

            next_obs = torch.from_numpy(next_obs).float().unsqueeze(0).to(self.device)

            # Compute skill-specific reward
            skill_reward_fn = self.agent.get_skill_reward_function(skill_idx)
            skill_reward = skill_reward_fn.compute(
                obs.cpu().numpy()[0],
                action_np,
                next_obs.cpu().numpy()[0],
                info if isinstance(info, dict) else {}
            )

            # Store skill transition
            self.buffer.add_skill_transition(
                skill_idx=skill_idx,
                obs=obs,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=skill_reward,
                done=done or self.agent.should_reselect_skill(info),
            )

            skill_cumulative_reward += reward
            episode_reward += reward
            episode_length += 1
            total_reward += reward

            # Check if should reselect skill
            if self.agent.should_reselect_skill(info) or done:
                # Store meta transition
                self.buffer.add_meta_transition(
                    obs=skill_start_obs,
                    skill=skill_idx,
                    log_prob=meta_log_prob,
                    value=meta_value,
                    reward=skill_cumulative_reward,
                    done=done,
                )

                if not done:
                    # Select new skill
                    skill_idx, meta_log_prob, meta_value = self.agent.select_skill(next_obs)
                    skill_start_obs = next_obs.clone()
                    skill_cumulative_reward = 0.0

            obs = next_obs

            if done:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                episode_reward = 0.0
                episode_length = 0

                obs = env.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]
                obs = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)

                # Reset skill selection
                skill_idx, meta_log_prob, meta_value = self.agent.select_skill(obs)
                skill_start_obs = obs.clone()
                skill_cumulative_reward = 0.0

        return total_reward / n_steps

    def update(self) -> Dict[str, float]:
        """Update policies using collected rollouts."""
        self.agent.train()

        # Compute last values
        last_values = {}
        with torch.no_grad():
            # Get last observation from buffer
            if self.buffer.meta_obs:
                last_obs = self.buffer.meta_obs[-1].to(self.device)
                features = self.agent.encode(last_obs.unsqueeze(0))
                _, last_values["meta"] = self.agent.meta_policy(features)

            for skill_idx in range(len(self.agent.skill_configs)):
                if self.buffer.skill_obs[skill_idx]:
                    last_obs = self.buffer.skill_obs[skill_idx][-1].to(self.device)
                    features = self.agent.encode(last_obs.unsqueeze(0))
                    skill_name = self.agent.skill_names[skill_idx]
                    _, last_values[f"skill_{skill_idx}"] = self.agent.skill_policies[skill_name](features)

        # Compute returns and advantages
        returns_advantages = self.buffer.compute_returns_and_advantages(
            last_values,
            self.config.meta_discount,
            self.config.meta_gae_lambda,
        )

        # Get batches
        batches = self.buffer.get_batches(
            self.config.batch_size,
            returns_advantages,
        )

        losses = {}

        # Update meta-policy
        if "meta" in batches:
            meta_loss = self._update_meta_policy(batches["meta"])
            losses["meta_loss"] = meta_loss

        # Update skill policies
        for skill_idx, skill_name in enumerate(self.agent.skill_names):
            key = f"skill_{skill_idx}"
            if key in batches:
                skill_loss = self._update_skill_policy(skill_name, batches[key])
                losses[f"{skill_name}_loss"] = skill_loss

        return losses

    def _update_meta_policy(
        self,
        batches: List[Dict[str, torch.Tensor]],
    ) -> float:
        """Update meta-policy with PPO."""
        total_loss = 0.0

        for _ in range(self.config.n_epochs):
            for batch in batches:
                obs = batch["obs"].to(self.device)
                skills = batch["skills"].to(self.device)
                old_log_probs = batch["log_probs"].to(self.device)
                returns = batch["returns"].to(self.device)
                advantages = batch["advantages"].to(self.device)

                # Normalize advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Forward pass
                features = self.agent.encode(obs)
                log_probs, entropy, values = self.agent.meta_policy.evaluate_skills(
                    features, skills
                )

                # PPO loss
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values, returns)

                # Entropy loss
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                # Update
                self.meta_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.agent.encoder.parameters()) + list(self.agent.meta_policy.parameters()),
                    self.config.max_grad_norm
                )
                self.meta_optimizer.step()

                total_loss += loss.item()

        return total_loss / (self.config.n_epochs * len(batches))

    def _update_skill_policy(
        self,
        skill_name: str,
        batches: List[Dict[str, torch.Tensor]],
    ) -> float:
        """Update a skill policy with PPO."""
        total_loss = 0.0
        policy = self.agent.skill_policies[skill_name]
        optimizer = self.skill_optimizers[skill_name]

        for _ in range(self.config.n_epochs):
            for batch in batches:
                obs = batch["obs"].to(self.device)
                actions = batch["actions"].to(self.device)
                old_log_probs = batch["log_probs"].to(self.device)
                returns = batch["returns"].to(self.device)
                advantages = batch["advantages"].to(self.device)

                # Normalize advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Forward pass
                features = self.agent.encode(obs)
                log_probs, entropy, values = policy.evaluate_actions(features, actions)

                # PPO loss
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values, returns)

                # Entropy loss
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                # Update
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.config.max_grad_norm)
                optimizer.step()

                total_loss += loss.item()

        return total_loss / (self.config.n_epochs * max(len(batches), 1))

    def save(self, path: str):
        """Save agent and training state."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "agent_state_dict": self.agent.state_dict(),
            "meta_optimizer_state_dict": self.meta_optimizer.state_dict(),
            "skill_optimizer_state_dicts": {
                name: opt.state_dict() for name, opt in self.skill_optimizers.items()
            },
            "config": self.config,
            "skill_configs": self.agent.skill_configs,
        }, path)

        print(f"Saved checkpoint to {path}")

    def load(self, path: str):
        """Load agent and training state."""
        checkpoint = torch.load(path, map_location=self.device)

        self.agent.load_state_dict(checkpoint["agent_state_dict"])
        self.meta_optimizer.load_state_dict(checkpoint["meta_optimizer_state_dict"])

        for name, state_dict in checkpoint["skill_optimizer_state_dicts"].items():
            if name in self.skill_optimizers:
                self.skill_optimizers[name].load_state_dict(state_dict)

        print(f"Loaded checkpoint from {path}")


def create_agent_from_proposals(
    proposals_path: str,
    config: Optional[HierarchicalConfig] = None,
) -> HierarchicalAgent:
    """Create a hierarchical agent from skill proposals."""

    # Load proposals
    with open(proposals_path, 'r') as f:
        hierarchy = json.load(f)

    # Create skill configs
    skill_configs = []
    for name, skill_data in hierarchy.get("skills", {}).items():
        skill_config = SkillConfig(
            name=name,
            description=skill_data.get("description", ""),
            termination_conditions=skill_data.get("termination_conditions", []),
        )
        skill_configs.append(skill_config)

    # Use default config if not provided
    if config is None:
        config = HierarchicalConfig(num_skills=len(skill_configs))
    else:
        config.num_skills = len(skill_configs)

    # Create agent
    agent = HierarchicalAgent(config, skill_configs)

    return agent


if __name__ == "__main__":
    # Test the hierarchical RL system
    print("Testing Hierarchical RL Framework...")

    # Create dummy skill configs
    skill_configs = [
        SkillConfig(name="explore", description="Explore environment"),
        SkillConfig(name="gather", description="Gather resources"),
        SkillConfig(name="craft", description="Craft items"),
    ]

    config = HierarchicalConfig(num_skills=3)
    agent = HierarchicalAgent(config, skill_configs)

    # Test forward pass
    dummy_obs = torch.randn(1, 64, 64, 3)

    skill_idx, meta_log_prob, meta_value = agent.select_skill(dummy_obs)
    print(f"Selected skill: {agent.skill_names[skill_idx]}")

    action, log_prob, value = agent.get_action(dummy_obs)
    print(f"Action: {action.item()}, Log prob: {log_prob.item():.4f}, Value: {value.item():.4f}")

    # Count parameters
    total_params = sum(p.numel() for p in agent.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    print("\nHierarchical RL framework test passed!")
