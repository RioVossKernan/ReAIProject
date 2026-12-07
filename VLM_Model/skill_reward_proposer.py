"""
Skill and Reward Function Proposer
==================================

Uses the finetuned LLaVA-Video model to analyze gameplay videos and
propose skills with corresponding reward functions for hierarchical RL.

The proposed skills are structured for use with PPO training in a
hierarchical reinforcement learning framework.
"""

import os
import sys
import re
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from abc import ABC, abstractmethod

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@dataclass
class ProposedSkill:
    """A skill proposed by the LLaVA model."""
    name: str
    description: str
    subgoals: List[str]
    action_primitives: List[str]
    termination_conditions: List[str]
    priority: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "subgoals": self.subgoals,
            "action_primitives": self.action_primitives,
            "termination_conditions": self.termination_conditions,
            "priority": self.priority
        }


@dataclass
class ProposedRewardFunction:
    """A reward function proposed by the LLaVA model."""
    skill_name: str
    reward_type: str  # "sparse", "dense", "hybrid"
    conditions: List[Dict[str, Any]]
    shaping_terms: List[Dict[str, Any]]
    normalization: str = "none"  # "none", "running_mean", "minmax"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "reward_type": self.reward_type,
            "conditions": self.conditions,
            "shaping_terms": self.shaping_terms,
            "normalization": self.normalization
        }


class RewardFunction(ABC):
    """Abstract base class for reward functions."""

    @abstractmethod
    def compute(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        info: Dict[str, Any]
    ) -> float:
        """Compute reward for a transition."""
        pass

    @abstractmethod
    def reset(self):
        """Reset any internal state."""
        pass


class CompositeRewardFunction(RewardFunction):
    """Combines multiple reward conditions."""

    def __init__(
        self,
        conditions: List[Callable],
        weights: Optional[List[float]] = None
    ):
        self.conditions = conditions
        self.weights = weights or [1.0] * len(conditions)
        self._running_sum = 0.0
        self._count = 0

    def compute(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        info: Dict[str, Any]
    ) -> float:
        reward = 0.0
        for condition, weight in zip(self.conditions, self.weights):
            try:
                r = condition(obs, action, next_obs, info)
                reward += weight * r
            except Exception:
                pass

        self._running_sum += reward
        self._count += 1
        return reward

    def reset(self):
        self._running_sum = 0.0
        self._count = 0


# =============================================================================
# Built-in Reward Conditions for Crafter
# =============================================================================

def reward_movement(obs, action, next_obs, info) -> float:
    """Reward for movement actions."""
    if action in [1, 2, 3, 4]:  # Movement actions
        return 0.01
    return 0.0


def reward_exploration(obs, action, next_obs, info) -> float:
    """Reward for visiting new areas."""
    if info.get('new_tile_visited', False):
        return 1.0
    return 0.0


def reward_resource_collection(obs, action, next_obs, info) -> float:
    """Reward for collecting resources."""
    inventory_before = info.get('inventory_before', {})
    inventory_after = info.get('inventory_after', {})

    reward = 0.0
    for item in ['wood', 'stone', 'coal', 'iron', 'diamond']:
        before = inventory_before.get(item, 0)
        after = inventory_after.get(item, 0)
        if after > before:
            reward += (after - before) * 0.5
    return reward


def reward_crafting(obs, action, next_obs, info) -> float:
    """Reward for crafting items."""
    if info.get('item_crafted', False):
        return 2.0
    return 0.0


def reward_achievement(obs, action, next_obs, info) -> float:
    """Reward for unlocking achievements."""
    new_achievements = info.get('new_achievements', [])
    return len(new_achievements) * 5.0


def reward_health_maintenance(obs, action, next_obs, info) -> float:
    """Reward for maintaining health."""
    health_before = info.get('health_before', 1.0)
    health_after = info.get('health_after', 1.0)

    # Penalty for losing health
    if health_after < health_before:
        return -0.5 * (health_before - health_after)
    # Bonus for recovering health
    elif health_after > health_before:
        return 0.3 * (health_after - health_before)
    return 0.0


def reward_combat_success(obs, action, next_obs, info) -> float:
    """Reward for successful combat."""
    if info.get('enemy_defeated', False):
        return 3.0
    if info.get('damage_dealt', 0) > 0:
        return 0.2 * info.get('damage_dealt', 0)
    return 0.0


def reward_survival_time(obs, action, next_obs, info) -> float:
    """Small reward for survival."""
    return 0.001


# Map of reward function names to implementations
REWARD_FUNCTIONS = {
    "movement": reward_movement,
    "exploration": reward_exploration,
    "resource_collection": reward_resource_collection,
    "crafting": reward_crafting,
    "achievement": reward_achievement,
    "health_maintenance": reward_health_maintenance,
    "combat_success": reward_combat_success,
    "survival_time": reward_survival_time,
}


# =============================================================================
# Skill-Reward Proposer using LLaVA
# =============================================================================

SKILL_PROMPT = """Analyze this gameplay video and identify:
1. The skills/behaviors the agent demonstrates
2. The subgoals for each skill
3. Reward conditions that would train each skill

Format your response as:
SKILL: [name]
DESCRIPTION: [what the skill does]
SUBGOALS: [list of subgoals]
ACTIONS: [primitive actions used]
TERMINATION: [when the skill ends]
REWARD_CONDITIONS: [what to reward]
---
"""


class SkillRewardProposer:
    """
    Proposes skills and reward functions by analyzing gameplay videos
    using a finetuned LLaVA-Video model.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        use_cache: bool = True,
        vlm_client=None,
        num_frames: int = 16,
        frame_size: int = 256,
        mock: bool = False,
    ):
        """
        Exactly one VLM source is used:
        - vlm_client: a vlm_client.VLMClient talking to a vLLM server (recommended);
        - model_path: a local transformers checkpoint loaded in-process;
        - mock=True: random template skills, for offline tests only.
        Without any of them, analyze_video raises instead of inventing skills.
        """
        self.model_path = model_path
        self.vlm_client = vlm_client
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.mock = mock
        self.device = self._get_device(device)
        self.use_cache = use_cache
        self.cache = {}

        self.model = None
        self.processor = None

        # Predefined skills for fallback/template
        self.skill_templates = self._load_skill_templates()

    def _get_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_skill_templates(self) -> Dict[str, ProposedSkill]:
        """Load predefined skill templates."""
        return {
            "explore": ProposedSkill(
                name="explore",
                description="Navigate the environment to discover new areas",
                subgoals=["move_to_new_tile", "avoid_obstacles", "observe_surroundings"],
                action_primitives=["move_left", "move_right", "move_up", "move_down"],
                termination_conditions=["visited_n_tiles >= 10", "timeout >= 100"],
                priority=0.8
            ),
            "gather_wood": ProposedSkill(
                name="gather_wood",
                description="Collect wood resources from trees",
                subgoals=["locate_tree", "move_to_tree", "interact_with_tree"],
                action_primitives=["move_*", "do_interact"],
                termination_conditions=["inventory_wood_increased", "timeout >= 50"],
                priority=0.9
            ),
            "gather_stone": ProposedSkill(
                name="gather_stone",
                description="Mine stone from rocks",
                subgoals=["locate_stone", "move_to_stone", "mine_stone"],
                action_primitives=["move_*", "do_interact"],
                termination_conditions=["inventory_stone_increased", "timeout >= 50"],
                priority=0.9
            ),
            "craft_pickaxe": ProposedSkill(
                name="craft_pickaxe",
                description="Craft a pickaxe from available resources",
                subgoals=["check_inventory", "place_table_if_needed", "execute_craft"],
                action_primitives=["place_table", "make_wood_pickaxe", "make_stone_pickaxe"],
                termination_conditions=["pickaxe_crafted", "insufficient_resources"],
                priority=1.0
            ),
            "combat": ProposedSkill(
                name="combat",
                description="Engage and defeat enemies",
                subgoals=["identify_enemy", "approach_or_retreat", "attack"],
                action_primitives=["move_*", "do_interact"],
                termination_conditions=["enemy_defeated", "health_low", "timeout >= 30"],
                priority=0.7
            ),
            "survive": ProposedSkill(
                name="survive",
                description="Maintain health and avoid danger",
                subgoals=["check_health", "find_food", "avoid_enemies"],
                action_primitives=["move_*", "do_interact", "sleep"],
                termination_conditions=["health_stable", "safe_location_reached"],
                priority=0.95
            ),
        }

    def load_model(self):
        """Connect to the VLM server, or load a local checkpoint. Raises on failure."""
        if self.vlm_client is not None:
            self.vlm_client.check_server()
            return True
        if self.model_path:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"VLM checkpoint not found: {self.model_path}")
            try:
                from transformers import AutoModelForVision2Seq, AutoProcessor

                self.processor = AutoProcessor.from_pretrained(
                    self.model_path,
                    trust_remote_code=True
                )
                self.model = AutoModelForVision2Seq.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    device_map="auto"
                )
                self.model.eval()
                print(f"Loaded LLaVA model from {self.model_path}")
                return True

            except Exception as e:
                raise RuntimeError(f"could not load VLM from {self.model_path}: {e}") from e
        if self.mock:
            return False
        raise RuntimeError("no VLM configured: pass vlm_client (server), model_path, or mock=True")

    def analyze_video(
        self,
        video_path: str,
        num_frames: Optional[int] = None,
    ) -> str:
        """
        Analyze a video with the VLM to get skill descriptions.
        Raises if no VLM is configured (unless mock=True) or the call fails.
        """
        num_frames = num_frames or self.num_frames
        # Check cache
        if self.use_cache and video_path in self.cache:
            return self.cache[video_path]

        if self.vlm_client is None and self.model is None:
            if not self.mock:
                raise RuntimeError("no VLM loaded: call load_model() first, or use mock=True")
            analysis = self._template_based_analysis(video_path)
            if self.use_cache:
                self.cache[video_path] = analysis
            return analysis

        # Frames sampled evenly over the whole clip (raises on unreadable files)
        from vlm_client import read_clip
        frames = read_clip(video_path, num_frames)

        if self.vlm_client is not None:
            response = self.vlm_client.describe_clip(
                frames, SKILL_PROMPT, frame_size=self.frame_size,
                tag=f"skills:{os.path.basename(video_path)}")
            if self.use_cache:
                self.cache[video_path] = response
            return response

        # Prepare prompt
        prompt = "<video>\n" + SKILL_PROMPT

        # Generate response
        try:
            inputs = self.processor(
                text=prompt,
                videos=[frames],
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=False,
                )

            response = self.processor.decode(outputs[0], skip_special_tokens=True)

        except Exception as e:
            raise RuntimeError(f"VLM generation failed for {video_path}: {e}") from e

        if self.use_cache:
            self.cache[video_path] = response

        return response

    def _template_based_analysis(self, video_path: str) -> str:
        """Generate template-based analysis when model is not available."""
        # Randomly select skills for demonstration
        import random
        selected_skills = random.sample(list(self.skill_templates.values()), min(3, len(self.skill_templates)))

        analysis_parts = []
        for skill in selected_skills:
            analysis_parts.append(f"""SKILL: {skill.name}
DESCRIPTION: {skill.description}
SUBGOALS: {', '.join(skill.subgoals)}
ACTIONS: {', '.join(skill.action_primitives)}
TERMINATION: {', '.join(skill.termination_conditions)}
REWARD_CONDITIONS: success_indicator, progress_measure, efficiency_bonus
---""")

        return "\n".join(analysis_parts)

    def parse_skills_from_analysis(self, analysis: str) -> List[ProposedSkill]:
        """Parse skill proposals from LLaVA analysis."""
        skills = []

        # Split by skill delimiter
        skill_blocks = analysis.split("---")

        for block in skill_blocks:
            if "SKILL:" not in block:
                continue

            try:
                skill = self._parse_skill_block(block)
                if skill:
                    skills.append(skill)
            except Exception:
                continue

        # Templates only in mock mode; otherwise an unparseable answer yields no skills
        if not skills:
            if self.mock:
                skills = list(self.skill_templates.values())[:3]
            else:
                print("warning: no SKILL blocks found in the VLM response")

        return skills

    def _parse_skill_block(self, block: str) -> Optional[ProposedSkill]:
        """Parse a single skill block."""
        lines = block.strip().split('\n')

        name = ""
        description = ""
        subgoals = []
        actions = []
        termination = []

        for line in lines:
            line = line.strip()
            if line.startswith("SKILL:"):
                name = line.replace("SKILL:", "").strip()
            elif line.startswith("DESCRIPTION:"):
                description = line.replace("DESCRIPTION:", "").strip()
            elif line.startswith("SUBGOALS:"):
                subgoals = [s.strip() for s in line.replace("SUBGOALS:", "").split(",")]
            elif line.startswith("ACTIONS:"):
                actions = [a.strip() for a in line.replace("ACTIONS:", "").split(",")]
            elif line.startswith("TERMINATION:"):
                termination = [t.strip() for t in line.replace("TERMINATION:", "").split(",")]

        if name:
            return ProposedSkill(
                name=name.lower().replace(" ", "_"),
                description=description,
                subgoals=subgoals,
                action_primitives=actions,
                termination_conditions=termination,
            )
        return None

    def generate_reward_function(
        self,
        skill: ProposedSkill
    ) -> ProposedRewardFunction:
        """Generate a reward function for a proposed skill."""

        # Map skill to reward conditions
        conditions = []
        shaping_terms = []

        # Determine reward type based on skill
        if "gather" in skill.name or "collect" in skill.name:
            reward_type = "hybrid"
            conditions.append({
                "type": "resource_increase",
                "weight": 1.0,
                "sparse": True
            })
            shaping_terms.append({
                "type": "distance_to_resource",
                "weight": 0.1,
                "dense": True
            })

        elif "craft" in skill.name or "build" in skill.name:
            reward_type = "sparse"
            conditions.append({
                "type": "item_created",
                "weight": 2.0,
                "sparse": True
            })

        elif "explore" in skill.name:
            reward_type = "dense"
            conditions.append({
                "type": "new_tile_visited",
                "weight": 0.1,
                "dense": True
            })
            shaping_terms.append({
                "type": "movement_diversity",
                "weight": 0.05,
                "dense": True
            })

        elif "combat" in skill.name or "fight" in skill.name:
            reward_type = "hybrid"
            conditions.append({
                "type": "enemy_defeated",
                "weight": 3.0,
                "sparse": True
            })
            conditions.append({
                "type": "damage_dealt",
                "weight": 0.2,
                "dense": True
            })
            shaping_terms.append({
                "type": "health_maintained",
                "weight": -0.5,
                "dense": True
            })

        else:
            reward_type = "hybrid"
            conditions.append({
                "type": "goal_achieved",
                "weight": 1.0,
                "sparse": True
            })
            shaping_terms.append({
                "type": "progress",
                "weight": 0.1,
                "dense": True
            })

        return ProposedRewardFunction(
            skill_name=skill.name,
            reward_type=reward_type,
            conditions=conditions,
            shaping_terms=shaping_terms,
        )

    def create_reward_function(
        self,
        proposal: ProposedRewardFunction
    ) -> CompositeRewardFunction:
        """Create an executable reward function from a proposal."""
        conditions = []
        weights = []

        # Add conditions based on proposal
        for cond in proposal.conditions:
            cond_type = cond.get("type", "")
            weight = cond.get("weight", 1.0)

            if cond_type in REWARD_FUNCTIONS:
                conditions.append(REWARD_FUNCTIONS[cond_type])
                weights.append(weight)
            elif "resource" in cond_type:
                conditions.append(reward_resource_collection)
                weights.append(weight)
            elif "achievement" in cond_type or "goal" in cond_type:
                conditions.append(reward_achievement)
                weights.append(weight)

        # Add shaping terms
        for term in proposal.shaping_terms:
            term_type = term.get("type", "")
            weight = term.get("weight", 0.1)

            if "movement" in term_type or "exploration" in term_type:
                conditions.append(reward_exploration)
                weights.append(weight)
            elif "health" in term_type:
                conditions.append(reward_health_maintenance)
                weights.append(weight)

        # Always include survival reward
        conditions.append(reward_survival_time)
        weights.append(0.001)

        return CompositeRewardFunction(conditions, weights)

    def propose_skill_hierarchy(
        self,
        video_paths: List[str],
    ) -> Dict[str, Any]:
        """
        Analyze multiple videos and propose a skill hierarchy
        with associated reward functions.
        """
        all_skills = []
        all_rewards = []

        for video_path in video_paths:
            if not os.path.exists(video_path):
                continue

            # Analyze video
            analysis = self.analyze_video(video_path)

            # Parse skills
            skills = self.parse_skills_from_analysis(analysis)
            all_skills.extend(skills)

            # Generate reward functions
            for skill in skills:
                reward = self.generate_reward_function(skill)
                all_rewards.append(reward)

        # Deduplicate skills by name
        unique_skills = {}
        for skill in all_skills:
            if skill.name not in unique_skills:
                unique_skills[skill.name] = skill

        # Build hierarchy
        hierarchy = {
            "meta_policy": {
                "description": "High-level policy that selects skills",
                "skills": list(unique_skills.keys()),
            },
            "skills": {
                name: skill.to_dict() for name, skill in unique_skills.items()
            },
            "reward_functions": {
                r.skill_name: r.to_dict() for r in all_rewards
            }
        }

        return hierarchy

    def save_proposals(self, hierarchy: Dict[str, Any], output_path: str):
        """Save skill hierarchy and reward proposals to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(hierarchy, f, indent=2)

        print(f"Saved proposals to {output_path}")

    def load_proposals(self, input_path: str) -> Dict[str, Any]:
        """Load skill hierarchy and reward proposals from file."""
        with open(input_path, 'r') as f:
            return json.load(f)


def main():
    """Test the skill-reward proposer."""
    import argparse

    parser = argparse.ArgumentParser(description="Propose skills and rewards from videos")
    parser.add_argument("--video_dir", type=str, default="generated_videos",
                        help="Directory containing gameplay videos")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Local transformers checkpoint, loaded in-process instead of the server")
    parser.add_argument("--mock", action="store_true",
                        help="No VLM: random template skills (offline tests only)")
    parser.add_argument("--output", type=str, default="skill_proposals.json",
                        help="Output file for proposals")
    parser.add_argument("--max_videos", type=int, default=10,
                        help="Maximum number of videos to analyze")

    from vlm_client import add_client_args, client_from_args
    add_client_args(parser)
    args = parser.parse_args()

    # Create proposer: server by default, local checkpoint if given, templates if --mock
    client = None if (args.model_path or args.mock) else client_from_args(args)
    proposer = SkillRewardProposer(model_path=args.model_path, vlm_client=client,
                                   num_frames=args.num_frames, frame_size=args.frame_size,
                                   mock=args.mock)
    proposer.load_model()

    # Find videos
    video_paths = list(Path(args.video_dir).glob("*.mp4"))[:args.max_videos]
    print(f"Found {len(video_paths)} videos to analyze")

    if not video_paths:
        if not args.mock:
            raise SystemExit(f"error: no .mp4 videos in {args.video_dir}")
        print("No videos found, using template-based proposals (--mock)")
        video_paths = ["template"]

    # Generate proposals
    hierarchy = proposer.propose_skill_hierarchy([str(p) for p in video_paths])

    # Save
    proposer.save_proposals(hierarchy, args.output)

    # Print summary
    print(f"\nProposed {len(hierarchy['skills'])} skills:")
    for name, skill in hierarchy['skills'].items():
        print(f"  - {name}: {skill['description'][:50]}...")


if __name__ == "__main__":
    main()
