"""
LLaVA-Video Finetuning for Skill and Reward Proposal
=====================================================

Finetunes the LLaVA-Video model on gameplay videos to propose skills
and reward functions for hierarchical reinforcement learning.

This script uses the LLaVA-NeXT-Video architecture with LoRA for
efficient finetuning on limited GPU memory.

Usage:
    python llava_video_finetune.py --dataset llava_finetune_data/llava_video_finetune_dataset.json
    python llava_video_finetune.py --resume --checkpoint checkpoints/llava_skill/checkpoint-500
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class LLaVAVideoConfig:
    """Configuration for LLaVA-Video finetuning."""
    # Model
    model_name_or_path: str = "lmms-lab/LLaVA-Video-7B-Qwen2"
    vision_tower: str = "google/siglip-so400m-patch14-384"

    # Data
    data_path: str = "llava_finetune_data/llava_video_finetune_dataset.json"
    output_dir: str = "checkpoints/llava_skill_proposal"
    max_frames: int = 32
    video_fps: int = 10

    # Training
    num_epochs: int = 3
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0

    # LoRA
    use_lora: bool = True
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])

    # Memory optimization
    gradient_checkpointing: bool = True
    bf16: bool = True
    tf32: bool = True

    # Logging
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500


class SkillRewardVideoDataset(Dataset):
    """
    Dataset for skill and reward proposal training.

    Each sample contains:
    - video_path: Path to the video file
    - conversations: List of human/gpt conversation turns
    """

    def __init__(
        self,
        data_path: str,
        processor: Any = None,
        max_frames: int = 32,
        video_fps: int = 10,
    ):
        self.processor = processor
        self.max_frames = max_frames
        self.video_fps = video_fps

        # Load dataset
        with open(data_path, 'r') as f:
            data = json.load(f)

        self.samples = data.get('data', data)
        logger.info(f"Loaded {len(self.samples)} samples from {data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def load_video_frames(self, video_path: str) -> torch.Tensor:
        """Load and preprocess video frames."""
        try:
            import imageio
            import numpy as np

            reader = imageio.get_reader(video_path)
            frames = []

            for frame in reader:
                frames.append(frame)
                if len(frames) >= self.max_frames:
                    break

            reader.close()

            # Sample frames uniformly if too many
            if len(frames) > self.max_frames:
                indices = np.linspace(0, len(frames) - 1, self.max_frames, dtype=int)
                frames = [frames[i] for i in indices]

            # Convert to tensor [T, H, W, C]
            frames = np.stack(frames, axis=0)
            frames = torch.from_numpy(frames).float() / 255.0

            return frames

        except Exception as e:
            logger.warning(f"Error loading video {video_path}: {e}")
            # Return dummy frames
            return torch.zeros(self.max_frames, 64, 64, 3)

    def format_conversation(self, conversations: List[Dict]) -> str:
        """Format conversations into training text."""
        formatted = []

        for conv in conversations:
            role = conv.get('from', conv.get('role', 'human'))
            value = conv.get('value', conv.get('content', ''))

            if role == 'human':
                formatted.append(f"USER: {value}")
            else:
                formatted.append(f"ASSISTANT: {value}")

        return "\n".join(formatted)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        video_path = sample.get('video', '')
        conversations = sample.get('conversations', [])

        # Load video frames
        if os.path.exists(video_path):
            video_frames = self.load_video_frames(video_path)
        else:
            video_frames = torch.zeros(self.max_frames, 64, 64, 3)

        # Format text
        text = self.format_conversation(conversations)

        return {
            "id": sample.get('id', str(idx)),
            "video_frames": video_frames,
            "text": text,
            "conversations": conversations,
        }


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Custom collate function for batching."""
    return {
        "ids": [item["id"] for item in batch],
        "video_frames": torch.stack([item["video_frames"] for item in batch]),
        "texts": [item["text"] for item in batch],
        "conversations": [item["conversations"] for item in batch],
    }


class LLaVAVideoSkillTrainer:
    """
    Trainer for finetuning LLaVA-Video on skill/reward proposal.

    Supports:
    - LoRA efficient finetuning
    - Gradient checkpointing
    - Mixed precision training
    - Checkpoint saving/loading
    """

    def __init__(self, config: LLaVAVideoConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Will be initialized in setup
        self.model = None
        self.processor = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataloader = None

    def setup_model(self):
        """Initialize model with LoRA."""
        logger.info(f"Loading model from {self.config.model_name_or_path}")

        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor

            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_name_or_path,
                trust_remote_code=True
            )

            # Load model
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.config.model_name_or_path,
                torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                trust_remote_code=True,
                device_map="auto"
            )

            # Apply LoRA if enabled
            if self.config.use_lora:
                self._apply_lora()

            # Enable gradient checkpointing
            if self.config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()

            logger.info("Model loaded successfully")

        except ImportError:
            logger.warning("transformers/peft not available, using mock model for development")
            self._setup_mock_model()

    def _apply_lora(self):
        """Apply LoRA adapters to the model."""
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )

            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
            logger.info("LoRA applied successfully")

        except ImportError:
            logger.warning("peft not available, skipping LoRA")

    def _setup_mock_model(self):
        """Setup a mock model for development/testing."""

        class MockLLaVAVideo(nn.Module):
            """Mock LLaVA-Video for development."""

            def __init__(self, hidden_size: int = 4096, vocab_size: int = 32000):
                super().__init__()
                self.hidden_size = hidden_size
                self.vocab_size = vocab_size

                # Vision encoder (simplified)
                self.vision_encoder = nn.Sequential(
                    nn.Conv3d(3, 64, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool3d((1, 1, 1)),
                    nn.Flatten(),
                    nn.Linear(128, hidden_size)
                )

                # Language model (simplified)
                self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
                self.layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(
                        d_model=hidden_size,
                        nhead=32,
                        dim_feedforward=hidden_size * 4,
                        batch_first=True
                    ) for _ in range(2)
                ])
                self.lm_head = nn.Linear(hidden_size, vocab_size)

            def forward(
                self,
                video_frames: torch.Tensor,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None,
                labels: torch.Tensor = None,
            ):
                batch_size = video_frames.shape[0]

                # Encode video [B, T, H, W, C] -> [B, hidden_size]
                video = video_frames.permute(0, 4, 1, 2, 3)  # [B, C, T, H, W]
                video_features = self.vision_encoder(video)  # [B, hidden_size]
                video_features = video_features.unsqueeze(1)  # [B, 1, hidden_size]

                # Embed text
                text_embeds = self.embed_tokens(input_ids)  # [B, L, hidden_size]

                # Concatenate
                hidden = torch.cat([video_features, text_embeds], dim=1)

                # Apply transformer layers
                for layer in self.layers:
                    hidden = layer(hidden)

                # Compute logits
                logits = self.lm_head(hidden)

                # Compute loss if labels provided
                loss = None
                if labels is not None:
                    # Shift for causal LM
                    shift_logits = logits[:, :-1].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss_fn = nn.CrossEntropyLoss()
                    loss = loss_fn(
                        shift_logits.view(-1, self.vocab_size),
                        shift_labels.view(-1)
                    )

                return {"loss": loss, "logits": logits}

            def gradient_checkpointing_enable(self):
                pass

            def print_trainable_parameters(self):
                total = sum(p.numel() for p in self.parameters())
                trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
                logger.info(f"Trainable: {trainable:,} / {total:,} = {100*trainable/total:.2f}%")

        class MockProcessor:
            """Mock processor for development."""
            vocab_size = 32000

            def __call__(self, text, return_tensors="pt", **kwargs):
                # Simple tokenization (character level for mock)
                input_ids = torch.randint(0, self.vocab_size, (1, min(len(text), 512)))
                return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        self.model = MockLLaVAVideo().to(self.device)
        self.processor = MockProcessor()
        logger.info("Using mock model for development")

    def setup_data(self):
        """Setup training data."""
        dataset = SkillRewardVideoDataset(
            data_path=self.config.data_path,
            processor=self.processor,
            max_frames=self.config.max_frames,
            video_fps=self.config.video_fps,
        )

        self.train_dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,  # Avoid multiprocessing issues on Windows
            pin_memory=True if torch.cuda.is_available() else False,
        )

        logger.info(f"Training dataloader created with {len(dataset)} samples")

    def setup_optimizer(self):
        """Setup optimizer and scheduler."""
        # Get trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Compute total steps
        total_steps = (
            len(self.train_dataloader)
            * self.config.num_epochs
            // self.config.gradient_accumulation_steps
        )
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        # Cosine scheduler with warmup
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

        self.scheduler = LambdaLR(self.optimizer, lr_lambda)

        logger.info(f"Optimizer setup: total_steps={total_steps}, warmup_steps={warmup_steps}")

    def train_step(self, batch: Dict) -> float:
        """Execute a single training step."""
        self.model.train()

        # Move video frames to device
        video_frames = batch["video_frames"].to(self.device)

        # Process text
        texts = batch["texts"]

        # Tokenize
        if hasattr(self.processor, '__call__'):
            encoded = self.processor(
                texts[0] if len(texts) == 1 else texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
        else:
            # Fallback for mock
            input_ids = torch.randint(0, 32000, (len(texts), 512), device=self.device)
            attention_mask = torch.ones_like(input_ids)

        # Forward pass
        if self.config.bf16 and torch.cuda.is_available():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs = self.model(
                    video_frames=video_frames,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,  # Causal LM
                )
        else:
            outputs = self.model(
                video_frames=video_frames,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

        loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss

        # Backward pass
        loss = loss / self.config.gradient_accumulation_steps
        loss.backward()

        return loss.item() * self.config.gradient_accumulation_steps

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")

        # Setup
        self.setup_model()
        self.setup_data()
        self.setup_optimizer()

        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

        global_step = 0
        total_loss = 0.0

        for epoch in range(self.config.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")

            for step, batch in enumerate(self.train_dataloader):
                loss = self.train_step(batch)
                total_loss += loss

                # Gradient accumulation
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                    # Update
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    global_step += 1

                    # Logging
                    if global_step % self.config.logging_steps == 0:
                        avg_loss = total_loss / self.config.logging_steps
                        lr = self.scheduler.get_last_lr()[0]
                        logger.info(
                            f"Step {global_step}: loss={avg_loss:.4f}, lr={lr:.2e}"
                        )
                        total_loss = 0.0

                    # Save checkpoint
                    if global_step % self.config.save_steps == 0:
                        self.save_checkpoint(global_step)

        # Final save
        self.save_checkpoint(global_step, final=True)
        logger.info("Training complete!")

    def save_checkpoint(self, step: int, final: bool = False):
        """Save model checkpoint."""
        if final:
            checkpoint_dir = Path(self.config.output_dir) / "final"
        else:
            checkpoint_dir = Path(self.config.output_dir) / f"checkpoint-{step}"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save model state
        if hasattr(self.model, 'save_pretrained'):
            self.model.save_pretrained(checkpoint_dir)
        else:
            torch.save(
                self.model.state_dict(),
                checkpoint_dir / "pytorch_model.bin"
            )

        # Save config
        with open(checkpoint_dir / "config.json", 'w') as f:
            json.dump(vars(self.config), f, indent=2, default=str)

        logger.info(f"Checkpoint saved to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir: str):
        """Load model checkpoint."""
        checkpoint_dir = Path(checkpoint_dir)

        if hasattr(self.model, 'from_pretrained'):
            self.model = self.model.from_pretrained(checkpoint_dir)
        else:
            state_dict = torch.load(checkpoint_dir / "pytorch_model.bin")
            self.model.load_state_dict(state_dict)

        logger.info(f"Checkpoint loaded from {checkpoint_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Finetune LLaVA-Video for skill and reward proposal"
    )

    # Data arguments
    parser.add_argument(
        "--dataset", type=str,
        default="llava_finetune_data/llava_video_finetune_dataset.json",
        help="Path to training dataset"
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="checkpoints/llava_skill_proposal",
        help="Output directory for checkpoints"
    )

    # Model arguments
    parser.add_argument(
        "--model", type=str,
        default="lmms-lab/LLaVA-Video-7B-Qwen2",
        help="Base model name or path"
    )
    parser.add_argument(
        "--use_lora", action="store_true", default=True,
        help="Use LoRA for efficient finetuning"
    )
    parser.add_argument(
        "--lora_r", type=int, default=128,
        help="LoRA rank"
    )

    # Training arguments
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=2,
        help="Batch size per device"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--grad_accum", type=int, default=8,
        help="Gradient accumulation steps"
    )

    # Resume training
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--checkpoint", type=str,
        help="Checkpoint path to resume from"
    )

    args = parser.parse_args()

    # Create config
    config = LLaVAVideoConfig(
        model_name_or_path=args.model,
        data_path=args.dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.grad_accum,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
    )

    # Create trainer
    trainer = LLaVAVideoSkillTrainer(config)

    # Resume if requested
    if args.resume and args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
