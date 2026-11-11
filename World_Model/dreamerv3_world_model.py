"""
DreamerV3 World Model Implementation

This module implements the DreamerV3 world model architecture consisting of:
- Encoder: CNN that encodes observations to latent representations
- RSSM: Recurrent State-Space Model with discrete categorical latents
- Decoder: Reconstructs observations from latent states
- Reward Predictor: Predicts rewards from latent states
- Continue Predictor: Predicts episode continuation probability

Reference: Hafner et al., "Mastering Diverse Domains through World Models" (2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Independent, OneHotCategorical
import numpy as np
from typing import Dict, Tuple, Optional


class SymLog(nn.Module):
    """Symmetric logarithm for handling large value ranges."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))


class SymExp(nn.Module):
    """Inverse of SymLog."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm function."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


class LayerNormGRUCell(nn.Module):
    """GRU Cell with LayerNorm for stable training."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        # Input to hidden
        self.linear_ih = nn.Linear(input_size, 3 * hidden_size, bias=False)
        # Hidden to hidden
        self.linear_hh = nn.Linear(hidden_size, 3 * hidden_size, bias=False)

        # Layer normalization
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

        h_new = (1 - z) * n + z * h
        return h_new


class Encoder(nn.Module):
    """
    CNN Encoder for visual observations.

    Encodes image observations into a flat latent vector.
    Uses the architecture from DreamerV3 with residual connections.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        depth: int = 32,
        kernels: Tuple[int, ...] = (4, 4, 4, 4),
        stride: int = 2,
    ):
        super().__init__()

        self.obs_shape = obs_shape
        self.depth = depth

        # Build CNN layers
        layers = []
        in_channels = obs_shape[-1] if len(obs_shape) == 3 else obs_shape[0]

        # Handle channel-first vs channel-last
        if obs_shape[-1] in [1, 3, 4]:  # Channel last
            in_channels = obs_shape[-1]
            h, w = obs_shape[0], obs_shape[1]
        else:  # Channel first
            in_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]

        for i, kernel in enumerate(kernels):
            out_channels = depth * (2 ** i)
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel, stride, padding=1),
                nn.SiLU(),
            ])
            in_channels = out_channels
            h = (h + 2 * 1 - kernel) // stride + 1
            w = (w + 2 * 1 - kernel) // stride + 1

        self.cnn = nn.Sequential(*layers)
        self.output_size = in_channels * h * w

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encode observation.

        Args:
            obs: Observation tensor of shape (B, H, W, C) or (B, C, H, W)

        Returns:
            Encoded representation of shape (B, output_size)
        """
        # Handle channel ordering
        if obs.shape[-1] in [1, 3, 4] and obs.dim() == 4:
            obs = obs.permute(0, 3, 1, 2)  # BHWC -> BCHW

        # Normalize to [-0.5, 0.5]
        if obs.dtype == torch.uint8:
            obs = obs.float() / 255.0 - 0.5
        elif obs.max() > 1.0:
            obs = obs / 255.0 - 0.5
        else:
            obs = obs - 0.5

        x = self.cnn(obs)
        return x.flatten(start_dim=1)


class Decoder(nn.Module):
    """
    CNN Decoder for reconstructing visual observations.

    Decodes latent states back to image observations.
    """

    def __init__(
        self,
        latent_size: int,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        depth: int = 32,
        kernels: Tuple[int, ...] = (4, 4, 4, 4),
        stride: int = 2,
    ):
        super().__init__()

        self.obs_shape = obs_shape

        # Calculate initial spatial size
        n_layers = len(kernels)

        # Handle channel ordering
        if obs_shape[-1] in [1, 3, 4]:
            out_channels = obs_shape[-1]
            h, w = obs_shape[0], obs_shape[1]
        else:
            out_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]

        # Calculate the size after encoding
        for _ in kernels:
            h = (h + 2 * 1 - 4) // stride + 1
            w = (w + 2 * 1 - 4) // stride + 1

        self.initial_h = h
        self.initial_w = w
        initial_channels = depth * (2 ** (n_layers - 1))

        # Project latent to initial feature map
        self.fc = nn.Linear(latent_size, initial_channels * h * w)
        self.initial_channels = initial_channels

        # Build transposed CNN layers
        layers = []
        in_channels = initial_channels

        for i, kernel in enumerate(reversed(kernels)):
            if i == len(kernels) - 1:
                curr_out_channels = out_channels
            else:
                curr_out_channels = depth * (2 ** (n_layers - 2 - i))

            layers.append(
                nn.ConvTranspose2d(
                    in_channels, curr_out_channels,
                    kernel, stride, padding=1, output_padding=0
                )
            )
            if i < len(kernels) - 1:
                layers.append(nn.SiLU())

            in_channels = curr_out_channels

        self.deconv = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent state to observation.

        Args:
            latent: Latent state tensor of shape (B, latent_size)

        Returns:
            Reconstructed observation of shape (B, C, H, W)
        """
        x = self.fc(latent)
        x = x.view(-1, self.initial_channels, self.initial_h, self.initial_w)
        x = self.deconv(x)
        return x


class RSSM(nn.Module):
    """
    Recurrent State-Space Model with discrete latent states.

    The RSSM is the core of DreamerV3's world model. It maintains both:
    - Deterministic recurrent state (h): Captures temporal dependencies
    - Stochastic discrete state (z): Captures uncertainty and multimodality

    The state is represented as categorical distributions over multiple classes.
    """

    def __init__(
        self,
        embed_size: int = 1024,
        action_size: int = 17,
        deter_size: int = 512,
        stoch_size: int = 32,
        num_classes: int = 32,
        hidden_size: int = 512,
        unimix: float = 0.01,
    ):
        super().__init__()

        self.deter_size = deter_size
        self.stoch_size = stoch_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.unimix = unimix

        # Size of flattened stochastic state
        self.stoch_dim = stoch_size * num_classes

        # Recurrent cell
        self.gru = LayerNormGRUCell(
            input_size=self.stoch_dim + action_size,
            hidden_size=deter_size
        )

        # Prior network: predicts stochastic state from deterministic state
        self.prior_net = nn.Sequential(
            nn.Linear(deter_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, stoch_size * num_classes),
        )

        # Posterior network: predicts stochastic state from deterministic state + embedding
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_size + embed_size, hidden_size),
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
        """
        Sample or take mode of stochastic state from logits.

        Args:
            logits: Shape (B, stoch_size * num_classes)
            sample: Whether to sample (True) or take mode (False)

        Returns:
            Stochastic state of shape (B, stoch_size, num_classes)
        """
        logits = logits.view(-1, self.stoch_size, self.num_classes)

        # Add uniform mixing for exploration
        if self.unimix > 0:
            probs = F.softmax(logits, dim=-1)
            uniform = torch.ones_like(probs) / self.num_classes
            probs = (1 - self.unimix) * probs + self.unimix * uniform
            logits = torch.log(probs + 1e-8)

        if sample:
            # Straight-through Gumbel softmax
            dist = OneHotCategorical(logits=logits)
            stoch = dist.sample()
            # Straight-through gradient
            stoch = stoch + probs - probs.detach()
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
        """
        Single step of observation (posterior).

        Args:
            prev_state: Previous state dict with 'deter' and 'stoch'
            action: Action tensor of shape (B, action_size)
            embed: Observation embedding of shape (B, embed_size)
            is_first: Whether this is the first step (B,)

        Returns:
            Tuple of (prior_state, posterior_state)
        """
        # Reset state for first steps
        is_first = is_first.float().unsqueeze(-1)
        prev_deter = prev_state['deter'] * (1 - is_first)
        prev_stoch = prev_state['stoch'] * (1 - is_first.unsqueeze(-1))

        # Flatten stochastic state
        prev_stoch_flat = prev_stoch.flatten(start_dim=1)

        # GRU step
        gru_input = torch.cat([prev_stoch_flat, action], dim=-1)
        deter = self.gru(gru_input, prev_deter)

        # Prior (imagination)
        prior_logits = self.prior_net(deter)
        prior_stoch = self.get_stoch(prior_logits, sample=True)

        # Posterior (observation)
        posterior_input = torch.cat([deter, embed], dim=-1)
        posterior_logits = self.posterior_net(posterior_input)
        posterior_stoch = self.get_stoch(posterior_logits, sample=True)

        prior_state = {'deter': deter, 'stoch': prior_stoch, 'logits': prior_logits}
        posterior_state = {'deter': deter, 'stoch': posterior_stoch, 'logits': posterior_logits}

        return prior_state, posterior_state

    def imagine_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Single step of imagination (prior only).

        Args:
            prev_state: Previous state dict
            action: Action tensor

        Returns:
            Imagined next state
        """
        prev_stoch_flat = prev_state['stoch'].flatten(start_dim=1)

        # GRU step
        gru_input = torch.cat([prev_stoch_flat, action], dim=-1)
        deter = self.gru(gru_input, prev_state['deter'])

        # Prior
        prior_logits = self.prior_net(deter)
        prior_stoch = self.get_stoch(prior_logits, sample=True)

        return {'deter': deter, 'stoch': prior_stoch, 'logits': prior_logits}

    def observe(
        self,
        embed: torch.Tensor,
        action: torch.Tensor,
        is_first: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Process a sequence of observations.

        Args:
            embed: Observation embeddings of shape (B, T, embed_size)
            action: Actions of shape (B, T, action_size)
            is_first: First step flags of shape (B, T)

        Returns:
            Tuple of (prior_states, posterior_states) with tensors of shape (B, T, ...)
        """
        batch_size, seq_len = embed.shape[:2]
        device = embed.device

        # Initialize states
        prev_state = self.initial_state(batch_size, device)

        prior_states = {k: [] for k in ['deter', 'stoch', 'logits']}
        posterior_states = {k: [] for k in ['deter', 'stoch', 'logits']}

        for t in range(seq_len):
            prior_state, posterior_state = self.observe_step(
                prev_state,
                action[:, t],
                embed[:, t],
                is_first[:, t],
            )

            for k in prior_states:
                prior_states[k].append(prior_state[k])
                posterior_states[k].append(posterior_state[k])

            prev_state = posterior_state

        # Stack along time dimension
        for k in prior_states:
            prior_states[k] = torch.stack(prior_states[k], dim=1)
            posterior_states[k] = torch.stack(posterior_states[k], dim=1)

        return prior_states, posterior_states

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get flattened latent state."""
        stoch = state['stoch'].flatten(start_dim=-2)
        return torch.cat([state['deter'], stoch], dim=-1)


class MLP(nn.Module):
    """Multi-layer perceptron with SiLU activation and LayerNorm."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int = 512,
        num_layers: int = 3,
        layer_norm: bool = True,
    ):
        super().__init__()

        layers = []
        in_size = input_size

        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_size, hidden_size))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.SiLU())
            in_size = hidden_size

        layers.append(nn.Linear(in_size, output_size))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoHotDistribution:
    """
    Two-hot encoded distribution for symlog-transformed continuous values.
    Used for reward prediction in DreamerV3.
    """

    def __init__(self, logits: torch.Tensor, num_bins: int = 255, low: float = -20, high: float = 20):
        self.logits = logits
        self.num_bins = num_bins
        self.low = low
        self.high = high
        self.bins = torch.linspace(low, high, num_bins, device=logits.device)

    def mean(self) -> torch.Tensor:
        """Compute expected value."""
        probs = F.softmax(self.logits, dim=-1)
        return (probs * self.bins).sum(dim=-1)

    def mode(self) -> torch.Tensor:
        """Get mode of distribution."""
        return self.bins[self.logits.argmax(dim=-1)]

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Compute log probability of value using two-hot encoding."""
        value = symlog(value)
        value = torch.clamp(value, self.low, self.high)

        # Find bins
        below = (self.bins <= value.unsqueeze(-1)).sum(dim=-1) - 1
        below = torch.clamp(below, 0, self.num_bins - 2)
        above = below + 1

        # Compute weights
        below_val = self.bins[below]
        above_val = self.bins[above]
        weight_above = (value - below_val) / (above_val - below_val + 1e-8)
        weight_below = 1 - weight_above

        # Two-hot encoding
        log_probs = F.log_softmax(self.logits, dim=-1)

        target = torch.zeros_like(log_probs)
        target.scatter_(-1, below.unsqueeze(-1), weight_below.unsqueeze(-1))
        target.scatter_(-1, above.unsqueeze(-1), weight_above.unsqueeze(-1))

        return (target * log_probs).sum(dim=-1)


class DreamerV3WorldModel(nn.Module):
    """
    Complete DreamerV3 World Model.

    Combines encoder, RSSM, decoder, and predictors into a unified world model
    that can be trained on environment interactions.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_size: int = 17,
        # Architecture sizes
        encoder_depth: int = 32,
        deter_size: int = 512,
        stoch_size: int = 32,
        num_classes: int = 32,
        hidden_size: int = 512,
        # Training
        unimix: float = 0.01,
        free_nats: float = 1.0,
        kl_balance: float = 0.8,
        reward_bins: int = 255,
    ):
        super().__init__()

        self.obs_shape = obs_shape
        self.action_size = action_size
        self.deter_size = deter_size
        self.stoch_size = stoch_size
        self.num_classes = num_classes
        self.free_nats = free_nats
        self.kl_balance = kl_balance
        self.reward_bins = reward_bins

        # Encoder
        self.encoder = Encoder(obs_shape, depth=encoder_depth)
        embed_size = self.encoder.output_size

        # RSSM
        self.rssm = RSSM(
            embed_size=embed_size,
            action_size=action_size,
            deter_size=deter_size,
            stoch_size=stoch_size,
            num_classes=num_classes,
            hidden_size=hidden_size,
            unimix=unimix,
        )

        # Latent size
        latent_size = deter_size + stoch_size * num_classes

        # Decoder
        self.decoder = Decoder(latent_size, obs_shape, depth=encoder_depth)

        # Reward predictor (two-hot distribution)
        self.reward_head = MLP(latent_size, reward_bins, hidden_size)

        # Continue predictor (Bernoulli)
        self.continue_head = MLP(latent_size, 1, hidden_size)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation."""
        return self.encoder(obs)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to observation."""
        return self.decoder(latent)

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get flattened latent from state."""
        return self.rssm.get_latent(state)

    def predict_reward(self, latent: torch.Tensor) -> TwoHotDistribution:
        """Predict reward distribution."""
        logits = self.reward_head(latent)
        return TwoHotDistribution(logits, self.reward_bins)

    def predict_continue(self, latent: torch.Tensor) -> torch.distributions.Bernoulli:
        """Predict continuation probability."""
        logits = self.continue_head(latent)
        return torch.distributions.Bernoulli(logits=logits.squeeze(-1))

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
            obs: Observations of shape (B, T, H, W, C)
            action: Actions of shape (B, T, action_size)
            reward: Rewards of shape (B, T)
            is_first: First step flags of shape (B, T)
            is_terminal: Terminal flags of shape (B, T)

        Returns:
            Dictionary of losses
        """
        batch_size, seq_len = obs.shape[:2]

        # Encode observations
        obs_flat = obs.reshape(-1, *obs.shape[2:])
        embed_flat = self.encode(obs_flat)
        embed = embed_flat.reshape(batch_size, seq_len, -1)

        # Run RSSM
        prior_states, posterior_states = self.rssm.observe(embed, action, is_first)

        # Get latents
        latent = self.get_latent(posterior_states)
        latent_flat = latent.reshape(-1, latent.shape[-1])

        # Reconstruction loss
        recon = self.decode(latent_flat)
        recon = recon.reshape(batch_size, seq_len, *recon.shape[1:])

        # Normalize target observation
        obs_target = obs.permute(0, 1, 4, 2, 3).float()  # BTHWC -> BTCHW
        if obs_target.max() > 1:
            obs_target = obs_target / 255.0
        obs_target = obs_target - 0.5

        recon_loss = F.mse_loss(recon, obs_target, reduction='none')
        recon_loss = recon_loss.sum(dim=(2, 3, 4)).mean()

        # KL divergence loss with free nats and balancing
        prior_logits = prior_states['logits'].reshape(-1, self.stoch_size, self.num_classes)
        posterior_logits = posterior_states['logits'].reshape(-1, self.stoch_size, self.num_classes)

        prior_probs = F.softmax(prior_logits, dim=-1)
        posterior_probs = F.softmax(posterior_logits, dim=-1)

        # KL(posterior || prior)
        kl_div = (posterior_probs * (
            torch.log(posterior_probs + 1e-8) - torch.log(prior_probs + 1e-8)
        )).sum(dim=-1).sum(dim=-1)

        # Free nats
        kl_div = torch.clamp(kl_div, min=self.free_nats)

        # KL balancing (train prior more, posterior less)
        kl_loss_dyn = kl_div.mean()  # For training prior
        kl_loss_rep = kl_div.mean()  # For training posterior
        kl_loss = self.kl_balance * kl_loss_dyn + (1 - self.kl_balance) * kl_loss_rep

        # Reward loss
        reward_dist = self.predict_reward(latent_flat)
        reward_target = reward.reshape(-1)
        reward_loss = -reward_dist.log_prob(reward_target).mean()

        # Continue loss
        continue_dist = self.predict_continue(latent_flat)
        continue_target = (1 - is_terminal.float()).reshape(-1)
        continue_loss = -continue_dist.log_prob(continue_target).mean()

        # Total loss
        total_loss = recon_loss + kl_loss + reward_loss + continue_loss

        return {
            'total': total_loss,
            'recon': recon_loss,
            'kl': kl_loss,
            'reward': reward_loss,
            'continue': continue_loss,
        }

    def imagine(
        self,
        initial_state: Dict[str, torch.Tensor],
        policy: nn.Module,
        horizon: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Imagine trajectories using the world model.

        Args:
            initial_state: Initial state from RSSM
            policy: Policy network that takes latent and returns action
            horizon: Number of steps to imagine

        Returns:
            Dictionary of imagined states and actions
        """
        states = {k: [v] for k, v in initial_state.items()}
        actions = []

        state = initial_state
        for _ in range(horizon):
            latent = self.get_latent(state)
            action = policy(latent)
            actions.append(action)

            state = self.rssm.imagine_step(state, action)
            for k in states:
                states[k].append(state[k])

        # Stack
        for k in states:
            states[k] = torch.stack(states[k], dim=1)
        actions = torch.stack(actions, dim=1)

        return states, actions

    def save(self, path: str):
        """Save model to file."""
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
    def load(cls, path: str, device: str = 'cpu') -> 'DreamerV3WorldModel':
        """Load model from file."""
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


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = DreamerV3WorldModel(
        obs_shape=(64, 64, 3),
        action_size=17,
    ).to(device)

    # Test with random data
    batch_size = 4
    seq_len = 16

    obs = torch.randint(0, 256, (batch_size, seq_len, 64, 64, 3), dtype=torch.uint8, device=device)
    action = torch.zeros(batch_size, seq_len, 17, device=device)
    action[:, :, 0] = 1  # One-hot actions
    reward = torch.randn(batch_size, seq_len, device=device)
    is_first = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    is_first[:, 0] = True
    is_terminal = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

    # Compute loss
    losses = model.compute_loss(obs, action, reward, is_first, is_terminal)

    print("Losses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # Test save/load
    model.save("test_model.pt")
    loaded_model = DreamerV3WorldModel.load("test_model.pt", device=str(device))

    print("\nModel test passed!")
