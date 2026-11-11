"""
Lightweight Crafter World Model for CPU Training

A scaled-down DreamerV3-style world model optimized for CPU-only training.
Incorporates Matrix-Game style action encoding.

Key differences from full DreamerV3:
- Smaller encoder/decoder (depth 16 vs 32)
- Reduced RSSM dimensions (256 deter, 16x16 stoch vs 512, 32x32)
- Matrix-Game inspired action embedding
- Simplified reward prediction (MSE vs TwoHot)
- ~2.7M parameters (vs ~14M)

Target: Train on 4-core CPU in reasonable time (<24h for 100K updates)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, Callable


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm for handling large value ranges."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


class LayerNormGRUCell(nn.Module):
    """GRU Cell with LayerNorm for stable training."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        self.linear_ih = nn.Linear(input_size, 3 * hidden_size, bias=False)
        self.linear_hh = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.ln_ih = nn.LayerNorm(3 * hidden_size)
        self.ln_hh = nn.LayerNorm(3 * hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        ih = self.ln_ih(self.linear_ih(x))
        hh = self.ln_hh(self.linear_hh(h))

        ih_r, ih_z, ih_n = ih.chunk(3, dim=-1)
        hh_r, hh_z, hh_n = hh.chunk(3, dim=-1)

        r = torch.sigmoid(ih_r + hh_r)
        z = torch.sigmoid(ih_z + hh_z)
        n = torch.tanh(ih_n + r * hh_n)

        return (1 - z) * n + z * h


class LightweightEncoder(nn.Module):
    """
    Compact CNN encoder for 64x64 Crafter observations.

    Architecture: 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 -> flatten
    Channels: [16, 32, 64, 128] (half of original DreamerV3)
    Output: 2048-dim vector
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        depth: int = 16,
        kernels: Tuple[int, ...] = (4, 4, 4, 4),
        stride: int = 2,
    ):
        super().__init__()

        self.obs_shape = obs_shape

        # Determine input channels
        if obs_shape[-1] in [1, 3, 4]:
            in_channels = obs_shape[-1]
            h, w = obs_shape[0], obs_shape[1]
        else:
            in_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]

        layers = []
        for i, kernel in enumerate(kernels):
            out_channels = depth * (2 ** i)
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel, stride, padding=1),
                nn.SiLU(),
            ])
            in_channels = out_channels
            h = (h + 2 - kernel) // stride + 1
            w = (w + 2 - kernel) // stride + 1

        self.cnn = nn.Sequential(*layers)
        self.output_size = in_channels * h * w

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encode observation.

        Args:
            obs: [B, H, W, C] or [B, T, H, W, C]

        Returns:
            embed: [B, output_size] or [B, T, output_size]
        """
        has_time = obs.dim() == 5
        if has_time:
            B, T = obs.shape[:2]
            obs = obs.reshape(B * T, *obs.shape[2:])

        # Channel last to first
        if obs.shape[-1] in [1, 3, 4] and obs.dim() == 4:
            obs = obs.permute(0, 3, 1, 2)

        # Normalize to [-0.5, 0.5]
        if obs.dtype == torch.uint8:
            obs = obs.float() / 255.0 - 0.5
        elif obs.max() > 1.0:
            obs = obs / 255.0 - 0.5
        else:
            obs = obs - 0.5

        x = self.cnn(obs)
        x = x.flatten(start_dim=1)

        if has_time:
            x = x.reshape(B, T, -1)

        return x


class LightweightDecoder(nn.Module):
    """
    Compact CNN decoder for reconstructing 64x64 observations.
    Mirror of LightweightEncoder.
    """

    def __init__(
        self,
        latent_size: int,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        depth: int = 16,
        kernels: Tuple[int, ...] = (4, 4, 4, 4),
        stride: int = 2,
    ):
        super().__init__()

        self.obs_shape = obs_shape
        n_layers = len(kernels)

        if obs_shape[-1] in [1, 3, 4]:
            out_channels = obs_shape[-1]
            h, w = obs_shape[0], obs_shape[1]
        else:
            out_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]

        # Calculate size after encoding
        for _ in kernels:
            h = (h + 2 - 4) // stride + 1
            w = (w + 2 - 4) // stride + 1

        self.initial_h = h
        self.initial_w = w
        initial_channels = depth * (2 ** (n_layers - 1))

        self.fc = nn.Linear(latent_size, initial_channels * h * w)
        self.initial_channels = initial_channels

        layers = []
        in_channels = initial_channels

        for i, kernel in enumerate(reversed(kernels)):
            if i == len(kernels) - 1:
                curr_out = out_channels
            else:
                curr_out = depth * (2 ** (n_layers - 2 - i))

            layers.append(
                nn.ConvTranspose2d(in_channels, curr_out, kernel, stride, padding=1)
            )
            if i < len(kernels) - 1:
                layers.append(nn.SiLU())

            in_channels = curr_out

        self.deconv = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to observation."""
        x = self.fc(latent)
        x = x.view(-1, self.initial_channels, self.initial_h, self.initial_w)
        x = self.deconv(x)
        return x


class ActionEncoder(nn.Module):
    """
    Matrix-Game inspired action encoder.

    Instead of simple one-hot concatenation, uses learned embeddings
    with MLP projection for richer action representations.

    Inspired by Matrix-Game-2/wan/modules/action_module.py
    """

    def __init__(
        self,
        num_actions: int = 17,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int = 128,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.output_dim = output_dim

        self.embed = nn.Embedding(num_actions, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        """
        Encode action.

        Args:
            action: One-hot [B, num_actions] or [B, T, num_actions]
                    or index [B] or [B, T]

        Returns:
            Action embedding [B, output_dim] or [B, T, output_dim]
        """
        # Convert one-hot to index if needed
        if action.dim() >= 2 and action.shape[-1] == self.num_actions:
            action_idx = action.argmax(dim=-1)
        else:
            action_idx = action.long()

        x = self.embed(action_idx)
        return self.mlp(x)


class MiniRSSM(nn.Module):
    """
    Lightweight Recurrent State-Space Model.

    Key differences from full DreamerV3 RSSM:
    - Smaller deterministic state (256 vs 512)
    - Fewer stochastic categories (16x16 vs 32x32)
    - Standard GRU instead of blocked GRU
    - Matrix-Game style action encoding integration

    Target: ~1.5M parameters (vs ~8M)
    """

    def __init__(
        self,
        embed_size: int = 2048,
        action_encoder: ActionEncoder = None,
        deter_size: int = 256,
        stoch_size: int = 16,
        num_classes: int = 16,
        hidden_size: int = 256,
        unimix: float = 0.01,
    ):
        super().__init__()

        self.deter_size = deter_size
        self.stoch_size = stoch_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.unimix = unimix
        self.stoch_dim = stoch_size * num_classes

        # Action encoder
        self.action_encoder = action_encoder
        action_dim = action_encoder.output_dim if action_encoder else 17

        # Recurrent cell
        self.gru = LayerNormGRUCell(
            input_size=self.stoch_dim + action_dim,
            hidden_size=deter_size
        )

        # Prior network
        self.prior_net = nn.Sequential(
            nn.Linear(deter_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, stoch_size * num_classes),
        )

        # Posterior network
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_size + embed_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, stoch_size * num_classes),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Get initial state."""
        return {
            'deter': torch.zeros(batch_size, self.deter_size, device=device),
            'stoch': torch.zeros(batch_size, self.stoch_size, self.num_classes, device=device),
        }

    def get_stoch(self, logits: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """Sample or take mode of stochastic state."""
        logits = logits.view(-1, self.stoch_size, self.num_classes)

        # Add uniform mixing
        probs = F.softmax(logits, dim=-1)
        if self.unimix > 0:
            uniform = torch.ones_like(probs) / self.num_classes
            probs = (1 - self.unimix) * probs + self.unimix * uniform

        if sample and self.training:
            # Gumbel-softmax with straight-through gradient
            stoch = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        else:
            # Take mode
            indices = logits.argmax(dim=-1)
            stoch = F.one_hot(indices, self.num_classes).float()

        return stoch

    def observe_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        embed: torch.Tensor,
        is_first: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Single observation step."""
        # Reset state for first steps
        is_first = is_first.float().unsqueeze(-1)
        prev_deter = prev_state['deter'] * (1 - is_first)
        prev_stoch = prev_state['stoch'] * (1 - is_first.unsqueeze(-1))

        prev_stoch_flat = prev_stoch.flatten(start_dim=1)

        # Encode action
        if self.action_encoder is not None:
            action_emb = self.action_encoder(action)
        else:
            action_emb = action

        # GRU step
        gru_input = torch.cat([prev_stoch_flat, action_emb], dim=-1)
        deter = self.gru(gru_input, prev_deter)

        # Prior
        prior_logits = self.prior_net(deter)
        prior_stoch = self.get_stoch(prior_logits, sample=True)

        # Posterior
        posterior_input = torch.cat([deter, embed], dim=-1)
        posterior_logits = self.posterior_net(posterior_input)
        posterior_stoch = self.get_stoch(posterior_logits, sample=True)

        prior = {'deter': deter, 'stoch': prior_stoch, 'logits': prior_logits}
        posterior = {'deter': deter, 'stoch': posterior_stoch, 'logits': posterior_logits}

        return prior, posterior

    def imagine_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Single imagination step (prior only)."""
        prev_stoch_flat = prev_state['stoch'].flatten(start_dim=1)

        if self.action_encoder is not None:
            action_emb = self.action_encoder(action)
        else:
            action_emb = action

        gru_input = torch.cat([prev_stoch_flat, action_emb], dim=-1)
        deter = self.gru(gru_input, prev_state['deter'])

        prior_logits = self.prior_net(deter)
        prior_stoch = self.get_stoch(prior_logits, sample=True)

        return {'deter': deter, 'stoch': prior_stoch, 'logits': prior_logits}

    def observe(
        self,
        embed: torch.Tensor,
        action: torch.Tensor,
        is_first: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Process sequence of observations (optimized with pre-allocation)."""
        batch_size, seq_len = embed.shape[:2]
        device = embed.device

        prev_state = self.initial_state(batch_size, device)

        # Pre-allocate output tensors (avoids repeated list appends and stack)
        prior_deter = torch.empty(batch_size, seq_len, self.deter_size, device=device)
        prior_stoch = torch.empty(batch_size, seq_len, self.stoch_size, self.num_classes, device=device)
        prior_logits = torch.empty(batch_size, seq_len, self.stoch_size * self.num_classes, device=device)

        post_deter = torch.empty(batch_size, seq_len, self.deter_size, device=device)
        post_stoch = torch.empty(batch_size, seq_len, self.stoch_size, self.num_classes, device=device)
        post_logits = torch.empty(batch_size, seq_len, self.stoch_size * self.num_classes, device=device)

        for t in range(seq_len):
            prior, posterior = self.observe_step(
                prev_state, action[:, t], embed[:, t], is_first[:, t]
            )

            # Direct assignment to pre-allocated tensors
            prior_deter[:, t] = prior['deter']
            prior_stoch[:, t] = prior['stoch']
            prior_logits[:, t] = prior['logits']

            post_deter[:, t] = posterior['deter']
            post_stoch[:, t] = posterior['stoch']
            post_logits[:, t] = posterior['logits']

            prev_state = posterior

        prior_states = {'deter': prior_deter, 'stoch': prior_stoch, 'logits': prior_logits}
        posterior_states = {'deter': post_deter, 'stoch': post_stoch, 'logits': post_logits}

        return prior_states, posterior_states

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get flattened latent state."""
        stoch = state['stoch'].flatten(start_dim=-2)
        return torch.cat([state['deter'], stoch], dim=-1)

    @property
    def latent_size(self) -> int:
        return self.deter_size + self.stoch_dim


class RewardHead(nn.Module):
    """Simplified reward predictor using MSE loss."""

    def __init__(self, latent_size: int, hidden_size: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent).squeeze(-1)


class ContinueHead(nn.Module):
    """Episode continuation predictor."""

    def __init__(self, latent_size: int, hidden_size: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent).squeeze(-1)


class CrafterWorldModelLite(nn.Module):
    """
    Lightweight Crafter World Model for CPU Training.

    Combines:
    - LightweightEncoder (~0.5M params)
    - LightweightDecoder (~0.5M params)
    - MiniRSSM with ActionEncoder (~1.5M params)
    - RewardHead + ContinueHead (~0.2M params)

    Total: ~2.7M parameters

    Supports:
    - Training on CPU with gradient accumulation
    - RL imagination rollouts
    - Checkpoint save/load
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_size: int = 17,
        # Encoder/Decoder
        encoder_depth: int = 16,
        # RSSM
        deter_size: int = 256,
        stoch_size: int = 16,
        num_classes: int = 16,
        hidden_size: int = 256,
        # Action encoder
        action_embed_dim: int = 64,
        action_hidden_dim: int = 128,
        # Training
        unimix: float = 0.01,
        free_nats: float = 1.0,
        kl_balance: float = 0.8,
    ):
        super().__init__()

        self.obs_shape = obs_shape
        self.action_size = action_size
        self.deter_size = deter_size
        self.stoch_size = stoch_size
        self.num_classes = num_classes
        self.free_nats = free_nats
        self.kl_balance = kl_balance

        # Encoder
        self.encoder = LightweightEncoder(obs_shape, depth=encoder_depth)
        embed_size = self.encoder.output_size

        # Action encoder (Matrix-Game inspired)
        self.action_encoder = ActionEncoder(
            num_actions=action_size,
            embed_dim=action_embed_dim,
            hidden_dim=action_hidden_dim,
            output_dim=action_hidden_dim,
        )

        # RSSM
        self.rssm = MiniRSSM(
            embed_size=embed_size,
            action_encoder=self.action_encoder,
            deter_size=deter_size,
            stoch_size=stoch_size,
            num_classes=num_classes,
            hidden_size=hidden_size,
            unimix=unimix,
        )

        latent_size = deter_size + stoch_size * num_classes

        # Decoder
        self.decoder = LightweightDecoder(latent_size, obs_shape, depth=encoder_depth)

        # Heads (simplified)
        self.reward_head = RewardHead(latent_size, hidden_size)
        self.continue_head = ContinueHead(latent_size, hidden_size)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation."""
        return self.encoder(obs)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to observation."""
        return self.decoder(latent)

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get flattened latent from state."""
        return self.rssm.get_latent(state)

    def compute_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        is_first: torch.Tensor,
        is_terminal: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute world model losses.

        Args:
            obs: [B, T, H, W, C] observations
            action: [B, T, action_size] one-hot actions
            reward: [B, T] rewards
            is_first: [B, T] first step flags
            is_terminal: [B, T] terminal flags

        Returns:
            Dictionary of losses
        """
        batch_size, seq_len = obs.shape[:2]

        # Encode observations
        embed = self.encode(obs)  # [B, T, embed_size]

        # Run RSSM
        prior_states, posterior_states = self.rssm.observe(embed, action, is_first)

        # Get latents
        latent = self.get_latent(posterior_states)  # [B, T, latent_size]
        latent_flat = latent.reshape(-1, latent.shape[-1])

        # Reconstruction loss
        recon = self.decode(latent_flat)
        recon = recon.reshape(batch_size, seq_len, *recon.shape[1:])

        # Target observation
        obs_target = obs.permute(0, 1, 4, 2, 3).float()  # BTHWC -> BTCHW
        if obs_target.max() > 1:
            obs_target = obs_target / 255.0
        obs_target = obs_target - 0.5

        recon_loss = F.mse_loss(recon, obs_target, reduction='none')
        recon_loss = recon_loss.sum(dim=(2, 3, 4)).mean()

        # KL divergence with free nats
        prior_logits = prior_states['logits'].reshape(-1, self.stoch_size, self.num_classes)
        post_logits = posterior_states['logits'].reshape(-1, self.stoch_size, self.num_classes)

        prior_probs = F.softmax(prior_logits, dim=-1)
        post_probs = F.softmax(post_logits, dim=-1)

        kl_div = (post_probs * (
            torch.log(post_probs + 1e-8) - torch.log(prior_probs + 1e-8)
        )).sum(dim=-1).sum(dim=-1)

        kl_div = torch.clamp(kl_div, min=self.free_nats)
        kl_loss = kl_div.mean()

        # Reward loss (simple MSE with symlog)
        pred_reward = self.reward_head(latent_flat)
        reward_target = symlog(reward.reshape(-1))
        reward_loss = F.mse_loss(pred_reward, reward_target)

        # Continue loss
        pred_continue = self.continue_head(latent_flat)
        continue_target = (1 - is_terminal.float()).reshape(-1)
        continue_loss = F.binary_cross_entropy_with_logits(pred_continue, continue_target)

        # Total loss
        total_loss = recon_loss + 0.5 * kl_loss + reward_loss + continue_loss

        return {
            'total': total_loss,
            'recon': recon_loss,
            'kl': kl_loss,
            'reward': reward_loss,
            'continue': continue_loss,
        }

    def imagine_rollout(
        self,
        initial_state: Dict[str, torch.Tensor],
        policy: Callable,
        horizon: int = 15,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate imagined rollout for RL training.

        Args:
            initial_state: RSSM state from real observation
            policy: Function that takes latent and returns action
            horizon: Number of steps to imagine

        Returns:
            Dict with 'latent', 'action', 'reward', 'continue' tensors
        """
        states = [initial_state]
        actions = []
        rewards = []
        continues = []

        state = initial_state
        for _ in range(horizon):
            latent = self.get_latent(state)
            action = policy(latent)
            actions.append(action)

            state = self.rssm.imagine_step(state, action)
            states.append(state)

            next_latent = self.get_latent(state)
            rewards.append(symexp(self.reward_head(next_latent)))
            continues.append(torch.sigmoid(self.continue_head(next_latent)))

        return {
            'latent': torch.stack([self.get_latent(s) for s in states], dim=1),
            'action': torch.stack(actions, dim=1),
            'reward': torch.stack(rewards, dim=1),
            'continue': torch.stack(continues, dim=1),
        }

    def encode_observation(
        self,
        obs: torch.Tensor,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        is_first: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode real observation to RSSM state.
        Used to get initial state for imagination.
        """
        embed = self.encode(obs.unsqueeze(1))[:, 0]  # Add/remove time dim
        _, posterior = self.rssm.observe_step(prev_state, action, embed, is_first)
        return posterior

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'obs_shape': self.obs_shape,
                'action_size': self.action_size,
                'deter_size': self.deter_size,
                'stoch_size': self.stoch_size,
                'num_classes': self.num_classes,
            }
        }, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str, device: str = 'cpu') -> 'CrafterWorldModelLite':
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device)
        config = checkpoint['config']

        model = cls(
            obs_shape=config['obs_shape'],
            action_size=config['action_size'],
            deter_size=config['deter_size'],
            stoch_size=config['stoch_size'],
            num_classes=config['num_classes'],
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        print(f"Model loaded from {path}")
        return model

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        counts = {
            'encoder': sum(p.numel() for p in self.encoder.parameters()),
            'decoder': sum(p.numel() for p in self.decoder.parameters()),
            'action_encoder': sum(p.numel() for p in self.action_encoder.parameters()),
            'rssm': sum(p.numel() for p in self.rssm.parameters())
                    - sum(p.numel() for p in self.action_encoder.parameters()),
            'reward_head': sum(p.numel() for p in self.reward_head.parameters()),
            'continue_head': sum(p.numel() for p in self.continue_head.parameters()),
        }
        counts['total'] = sum(counts.values())
        return counts


if __name__ == "__main__":
    # Test the model
    print("Testing CrafterWorldModelLite...")

    model = CrafterWorldModelLite(
        obs_shape=(64, 64, 3),
        action_size=17,
    )

    # Count parameters
    param_counts = model.count_parameters()
    print("\nParameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    # Test forward pass
    batch_size = 4
    seq_len = 16

    obs = torch.randint(0, 256, (batch_size, seq_len, 64, 64, 3), dtype=torch.uint8)
    action = torch.zeros(batch_size, seq_len, 17)
    action[:, :, 0] = 1  # One-hot
    reward = torch.randn(batch_size, seq_len)
    is_first = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    is_first[:, 0] = True
    is_terminal = torch.zeros(batch_size, seq_len, dtype=torch.bool)

    # Compute loss
    losses = model.compute_loss(obs, action, reward, is_first, is_terminal)

    print("\nLosses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # Test imagination
    print("\nTesting imagination...")
    device = torch.device('cpu')
    initial_state = model.rssm.initial_state(batch_size, device)

    def random_policy(latent):
        B = latent.shape[0]
        action = torch.zeros(B, 17)
        action[:, torch.randint(17, (B,))] = 1
        return action

    rollout = model.imagine_rollout(initial_state, random_policy, horizon=10)
    print(f"  Latent shape: {rollout['latent'].shape}")
    print(f"  Action shape: {rollout['action'].shape}")
    print(f"  Reward shape: {rollout['reward'].shape}")

    # Save/load test
    model.save("test_lite_model.pt")
    loaded = CrafterWorldModelLite.load("test_lite_model.pt")

    import os
    os.remove("test_lite_model.pt")

    print("\nAll tests passed!")
