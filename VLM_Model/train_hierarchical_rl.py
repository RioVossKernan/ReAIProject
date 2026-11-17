"""
Hierarchical RL Training Pipeline with LLaVA-Video Skill Proposals
===================================================================

This script implements the complete training pipeline:
1. Generate gameplay videos using the world model
2. Finetune LLaVA-Video on the videos to propose skills
3. Train hierarchical RL agent using proposed skills and rewards

Usage:
    # Full pipeline
    python train_hierarchical_rl.py --mode full

    # Generate videos only
    python train_hierarchical_rl.py --mode generate_videos --num_videos 50

    # Finetune LLaVA only
    python train_hierarchical_rl.py --mode finetune_llava

    # Propose skills only
    python train_hierarchical_rl.py --mode propose_skills

    # Train hierarchical RL only
    python train_hierarchical_rl.py --mode train_rl --proposals skill_proposals.json
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np
import torch

logger = logging.getLogger(__name__)


def setup_logging(log_path: str = 'hierarchical_rl_training.log'):
    """Log to the console and a file. Called from main(), not at import time."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
    )


# VLM_Model/ for sibling modules; World_Model/ for crafter_world_model_lite
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(1, os.path.join(os.path.dirname(_HERE), "World_Model"))


def setup_environment():
    """Setup Crafter environment."""
    try:
        import crafter
        env = crafter.Env()
        logger.info("Crafter environment loaded successfully")
        return env
    except ImportError:
        logger.warning("Crafter not available, using mock environment")
        return MockEnvironment()


class MockEnvironment:
    """Mock environment for testing without Crafter."""

    def __init__(self):
        self.observation_space = type('obj', (object,), {'shape': (64, 64, 3)})()
        self.action_space = type('obj', (object,), {'n': 17})()
        self._step = 0

    def reset(self):
        self._step = 0
        return np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

    def step(self, action):
        self._step += 1
        obs = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        reward = np.random.randn() * 0.1
        done = self._step >= 1000
        info = {}
        return obs, reward, done, False, info

    def close(self):
        pass


# =============================================================================
# Step 1: Generate Videos from World Model
# =============================================================================

def generate_world_model_videos(
    world_model_path: str,
    output_dir: str,
    num_videos: int = 50,
    horizon: int = 200,
    policy: str = "biased",
    device: str = "auto",
) -> List[str]:
    """Generate gameplay videos using the trained world model."""
    logger.info(f"Generating {num_videos} videos with horizon {horizon}")

    from crafter_world_model_lite import CrafterWorldModelLite
    import torch.nn.functional as F
    import imageio

    # Setup device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load world model
    if os.path.exists(world_model_path):
        checkpoint = torch.load(world_model_path, map_location=device, weights_only=False)
        config = checkpoint.get('config', {})

        model = CrafterWorldModelLite(
            obs_shape=config.get('obs_shape', (64, 64, 3)),
            action_size=config.get('action_size', 17),
            encoder_depth=config.get('encoder_depth', 16),
            deter_size=config.get('deter_size', 256),
            stoch_size=config.get('stoch_size', 16),
            num_classes=config.get('num_classes', 16),
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        logger.info(f"Loaded world model from {world_model_path}")
    else:
        logger.error(f"World model not found at {world_model_path}")
        return []

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Action weights for biased exploration
    if policy == "biased":
        weights = torch.tensor([
            0.05, 0.15, 0.15, 0.15, 0.15, 0.20, 0.02,
            0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01
        ], device=device)
    else:
        weights = torch.ones(17, device=device) / 17

    video_paths = []

    for vid_idx in range(num_videos):
        logger.info(f"Generating video {vid_idx + 1}/{num_videos}")

        # Initialize state
        state = model.rssm.initial_state(1, device)
        frames = []
        actions = []

        with torch.no_grad():
            for step in range(horizon):
                # Get current frame
                latent = model.get_latent(state)
                obs = model.decode(latent)

                # Convert to frame
                obs = obs[0].permute(1, 2, 0)  # CHW -> HWC
                frame = ((obs + 0.5) * 255).clamp(0, 255).cpu().numpy().astype(np.uint8)
                frames.append(frame)

                # Sample action
                action_idx = torch.multinomial(weights, 1).item()
                actions.append(action_idx)

                # Step world model
                action_onehot = F.one_hot(torch.tensor([action_idx], device=device), 17).float()
                state = model.rssm.imagine_step(state, action_onehot, deterministic=True)

        # Save video
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(output_dir, f"wm_video_{timestamp}_{vid_idx:04d}.mp4")

        # Upscale frames for better viewing
        import cv2
        upscaled_frames = [cv2.resize(f, (256, 256), interpolation=cv2.INTER_NEAREST) for f in frames]
        imageio.mimsave(video_path, upscaled_frames, fps=10)

        video_paths.append(video_path)

        # Save action sequence
        actions_path = video_path.replace(".mp4", "_actions.json")
        with open(actions_path, 'w') as f:
            json.dump({"actions": actions}, f)

    logger.info(f"Generated {len(video_paths)} videos to {output_dir}")
    return video_paths


# =============================================================================
# Step 2: Finetune LLaVA-Video
# =============================================================================

def finetune_llava_video(
    video_dir: str,
    output_dir: str,
    world_model_path: str,
    num_samples: int = 100,
    num_epochs: int = 3,
    batch_size: int = 2,
    learning_rate: float = 2e-5,
) -> str:
    """Finetune LLaVA-Video on gameplay videos."""
    logger.info("Starting LLaVA-Video finetuning")

    from llava_video_dataset import LLaVAVideoDatasetGenerator, create_llava_training_config
    from llava_video_finetune import LLaVAVideoConfig, LLaVAVideoSkillTrainer

    # Generate dataset
    logger.info("Generating finetuning dataset...")
    dataset_dir = os.path.join(output_dir, "dataset")
    generator = LLaVAVideoDatasetGenerator(
        video_dir=video_dir,
        output_dir=dataset_dir,
        world_model_path=world_model_path,
        num_samples=num_samples,
    )
    dataset = generator.generate_dataset()
    dataset_path = os.path.join(dataset_dir, "llava_video_finetune_dataset.json")

    # Create training config
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    config = LLaVAVideoConfig(
        data_path=dataset_path,
        output_dir=checkpoint_dir,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    # Train
    logger.info("Starting LLaVA-Video training...")
    trainer = LLaVAVideoSkillTrainer(config)
    trainer.train()

    final_checkpoint = os.path.join(checkpoint_dir, "final")
    logger.info(f"LLaVA-Video finetuning complete. Checkpoint: {final_checkpoint}")

    return final_checkpoint


# =============================================================================
# Step 3: Propose Skills and Rewards
# =============================================================================

def propose_skills_and_rewards(
    video_dir: str,
    llava_checkpoint: Optional[str],
    output_path: str,
    max_videos: int = 20,
    vlm_base_url: Optional[str] = None,
    vlm_model: Optional[str] = None,
    mock_vlm: bool = False,
) -> Dict[str, Any]:
    """Use the VLM to propose skills and reward functions.

    VLM source, in order: a local checkpoint (llava_checkpoint), a vLLM server
    (vlm_base_url), or template skills when mock_vlm is set. Raises if none is given.
    """
    logger.info("Proposing skills and reward functions")

    from skill_reward_proposer import SkillRewardProposer

    client = None
    if not llava_checkpoint and vlm_base_url:
        from vlm_client import DEFAULT_MODEL, VLMClient
        client = VLMClient(base_url=vlm_base_url, model=vlm_model or DEFAULT_MODEL)
    proposer = SkillRewardProposer(model_path=llava_checkpoint, vlm_client=client, mock=mock_vlm)
    proposer.load_model()  # raises if no VLM is available and mock_vlm is off

    # Find videos
    video_paths = list(Path(video_dir).glob("*.mp4"))[:max_videos]
    logger.info(f"Analyzing {len(video_paths)} videos")

    # Generate proposals
    hierarchy = proposer.propose_skill_hierarchy([str(p) for p in video_paths])

    # Save proposals
    proposer.save_proposals(hierarchy, output_path)

    logger.info(f"Proposed {len(hierarchy['skills'])} skills")
    for name in hierarchy['skills']:
        logger.info(f"  - {name}")

    return hierarchy


# =============================================================================
# Step 4: Train Hierarchical RL
# =============================================================================

def train_hierarchical_rl(
    proposals_path: str,
    output_dir: str,
    total_timesteps: int = 1_000_000,
    n_steps: int = 2048,
    save_freq: int = 50000,
    eval_freq: int = 10000,
    device: str = "auto",
) -> str:
    """Train hierarchical RL agent using proposed skills."""
    logger.info("Starting Hierarchical RL training")

    from hierarchical_rl import (
        HierarchicalConfig,
        HierarchicalAgent,
        HierarchicalPPOTrainer,
        create_agent_from_proposals,
    )

    # Setup device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    logger.info(f"Using device: {device}")

    # Create environment
    env = setup_environment()

    # Create agent from proposals
    config = HierarchicalConfig(
        obs_shape=(64, 64, 3),
        action_space_size=17,
        n_steps=n_steps,
    )
    agent = create_agent_from_proposals(proposals_path, config)
    logger.info(f"Created agent with {len(agent.skill_configs)} skills")

    # Create trainer
    trainer = HierarchicalPPOTrainer(agent, config, device)

    # Training loop
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timesteps_done = 0
    update_count = 0

    logger.info(f"Training for {total_timesteps} timesteps")

    while timesteps_done < total_timesteps:
        # Collect rollouts
        avg_reward = trainer.collect_rollouts(env, n_steps)
        timesteps_done += n_steps

        # Update policies
        losses = trainer.update()

        update_count += 1

        # Logging
        if update_count % 10 == 0:
            mean_reward = np.mean(list(trainer.episode_rewards)) if trainer.episode_rewards else 0
            mean_length = np.mean(list(trainer.episode_lengths)) if trainer.episode_lengths else 0

            logger.info(
                f"Update {update_count} | "
                f"Timesteps: {timesteps_done}/{total_timesteps} | "
                f"Mean reward: {mean_reward:.2f} | "
                f"Mean length: {mean_length:.1f} | "
                f"Meta loss: {losses.get('meta_loss', 0):.4f}"
            )

        # Save checkpoint
        if timesteps_done % save_freq == 0 or timesteps_done >= total_timesteps:
            checkpoint_path = os.path.join(
                output_dir,
                f"hierarchical_checkpoint_{timesteps_done}.pt"
            )
            trainer.save(checkpoint_path)

    # Final save
    final_path = os.path.join(output_dir, "hierarchical_final.pt")
    trainer.save(final_path)

    env.close()
    logger.info(f"Training complete. Final checkpoint: {final_path}")

    return final_path


# =============================================================================
# Full Pipeline
# =============================================================================

def run_full_pipeline(args):
    """Run the complete training pipeline."""
    logger.info("=" * 60)
    logger.info("Starting Full Hierarchical RL Pipeline")
    logger.info("=" * 60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    Path(base_output_dir).mkdir(parents=True, exist_ok=True)

    # Step 1: Generate videos
    logger.info("\n" + "=" * 40)
    logger.info("Step 1: Generate World Model Videos")
    logger.info("=" * 40)

    video_dir = os.path.join(base_output_dir, "videos")
    video_paths = generate_world_model_videos(
        world_model_path=args.world_model,
        output_dir=video_dir,
        num_videos=args.num_videos,
        horizon=args.video_horizon,
        device=args.device,
    )

    if not video_paths:
        logger.warning("No videos generated, using existing videos or templates")
        video_dir = args.video_dir or "generated_videos"

    # Step 2: Finetune LLaVA (optional)
    llava_checkpoint = None
    if args.finetune_llava:
        logger.info("\n" + "=" * 40)
        logger.info("Step 2: Finetune LLaVA-Video")
        logger.info("=" * 40)

        llava_output_dir = os.path.join(base_output_dir, "llava")
        llava_checkpoint = finetune_llava_video(
            video_dir=video_dir,
            output_dir=llava_output_dir,
            world_model_path=args.world_model,
            num_samples=args.llava_samples,
            num_epochs=args.llava_epochs,
        )
    else:
        logger.info("\n" + "=" * 40)
        logger.info("Step 2: Skipping LLaVA finetuning")
        logger.info("=" * 40)

    # Step 3: Propose skills
    logger.info("\n" + "=" * 40)
    logger.info("Step 3: Propose Skills and Rewards")
    logger.info("=" * 40)

    proposals_path = os.path.join(base_output_dir, "skill_proposals.json")
    hierarchy = propose_skills_and_rewards(
        video_dir=video_dir,
        llava_checkpoint=llava_checkpoint,
        output_path=proposals_path,
        max_videos=args.analyze_videos,
        vlm_base_url=args.vlm_base_url,
        vlm_model=args.vlm_model,
        mock_vlm=args.mock_vlm,
    )

    # Step 4: Train hierarchical RL
    logger.info("\n" + "=" * 40)
    logger.info("Step 4: Train Hierarchical RL Agent")
    logger.info("=" * 40)

    rl_output_dir = os.path.join(base_output_dir, "rl_checkpoints")
    final_checkpoint = train_hierarchical_rl(
        proposals_path=proposals_path,
        output_dir=rl_output_dir,
        total_timesteps=args.total_timesteps,
        n_steps=args.n_steps,
        save_freq=args.save_freq,
        device=args.device,
    )

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline Complete!")
    logger.info("=" * 60)
    logger.info(f"Output directory: {base_output_dir}")
    logger.info(f"Videos: {video_dir}")
    logger.info(f"Skill proposals: {proposals_path}")
    logger.info(f"Final RL checkpoint: {final_checkpoint}")

    # Save pipeline summary
    summary = {
        "timestamp": timestamp,
        "videos_generated": len(video_paths) if video_paths else 0,
        "skills_proposed": len(hierarchy.get('skills', {})),
        "total_timesteps": args.total_timesteps,
        "final_checkpoint": final_checkpoint,
    }

    summary_path = os.path.join(base_output_dir, "pipeline_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    return base_output_dir


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Hierarchical RL with LLaVA-Video Skill Proposals",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode selection
    parser.add_argument(
        "--mode", type=str, default="full",
        choices=["full", "generate_videos", "finetune_llava", "propose_skills", "train_rl"],
        help="Pipeline mode to run"
    )

    # Paths
    parser.add_argument(
        "--world_model", type=str,
        default="checkpoints/crafter_lite/model_final.pt",
        help="Path to trained world model"
    )
    parser.add_argument(
        "--video_dir", type=str,
        default="generated_videos",
        help="Directory containing/for gameplay videos"
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="hierarchical_rl_output",
        help="Base output directory"
    )
    parser.add_argument(
        "--proposals", type=str,
        default=None,
        help="Path to skill proposals (for train_rl mode)"
    )
    parser.add_argument(
        "--llava_checkpoint", type=str,
        default=None,
        help="Path to finetuned LLaVA checkpoint"
    )
    parser.add_argument("--vlm_base_url", type=str, default=os.environ.get("VLM_BASE_URL"),
                        help="vLLM server for skill proposals, e.g. http://localhost:8000/v1 [$VLM_BASE_URL]")
    parser.add_argument("--vlm_model", type=str, default=os.environ.get("VLM_MODEL"),
                        help="model served by the vLLM server [$VLM_MODEL]")
    parser.add_argument("--mock_vlm", action="store_true",
                        help="Propose random template skills instead of using a VLM (offline tests)")

    # Video generation
    parser.add_argument("--num_videos", type=int, default=50, help="Number of videos to generate")
    parser.add_argument("--video_horizon", type=int, default=200, help="Frames per video")

    # LLaVA finetuning
    parser.add_argument("--finetune_llava", action="store_true", help="Finetune LLaVA-Video")
    parser.add_argument("--llava_samples", type=int, default=100, help="Training samples for LLaVA")
    parser.add_argument("--llava_epochs", type=int, default=3, help="Epochs for LLaVA finetuning")

    # Skill proposal
    parser.add_argument("--analyze_videos", type=int, default=20, help="Videos to analyze for skills")

    # RL training
    parser.add_argument("--total_timesteps", type=int, default=1_000_000, help="Total training timesteps")
    parser.add_argument("--n_steps", type=int, default=2048, help="Steps per rollout")
    parser.add_argument("--save_freq", type=int, default=50000, help="Checkpoint save frequency")

    # Hardware
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use"
    )

    args = parser.parse_args()
    setup_logging()

    # Run appropriate mode
    if args.mode == "full":
        run_full_pipeline(args)

    elif args.mode == "generate_videos":
        generate_world_model_videos(
            world_model_path=args.world_model,
            output_dir=args.video_dir,
            num_videos=args.num_videos,
            horizon=args.video_horizon,
            device=args.device,
        )

    elif args.mode == "finetune_llava":
        finetune_llava_video(
            video_dir=args.video_dir,
            output_dir=args.output_dir,
            world_model_path=args.world_model,
            num_samples=args.llava_samples,
            num_epochs=args.llava_epochs,
        )

    elif args.mode == "propose_skills":
        proposals_path = os.path.join(args.output_dir, "skill_proposals.json")
        propose_skills_and_rewards(
            video_dir=args.video_dir,
            llava_checkpoint=args.llava_checkpoint,
            output_path=proposals_path,
            max_videos=args.analyze_videos,
            vlm_base_url=args.vlm_base_url,
            vlm_model=args.vlm_model,
            mock_vlm=args.mock_vlm,
        )

    elif args.mode == "train_rl":
        if not args.proposals:
            logger.error("--proposals required for train_rl mode")
            return

        train_hierarchical_rl(
            proposals_path=args.proposals,
            output_dir=args.output_dir,
            total_timesteps=args.total_timesteps,
            n_steps=args.n_steps,
            save_freq=args.save_freq,
            device=args.device,
        )


if __name__ == "__main__":
    main()
