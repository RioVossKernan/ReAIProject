"""Crafter curriculum around the shared planner and repository PPO update."""
import math
from pathlib import Path
import time

import numpy as np
import torch

from PPO_Crafter.ppo_crafter import PPOAgent, PPOConfig, RolloutBuffer

from .artifacts import atomic, save
from .env import new_game, state, transition
from .scalar_adapter import GOALS, compile_reward

LABELS = dict(zip(GOALS, ("collect_wood", "place_table", "make_wood_pickaxe", "collect_stone")))


def pixels(frame):
    return frame.transpose(2, 0, 1).astype(np.float32) / 255.0


def tensor(frame, agent):
    return torch.as_tensor(pixels(frame)[None], device=agent.device)


class Curriculum:
    def __init__(self, proposals, cfg, seed):
        self.cfg = cfg
        self.seed = seed
        self.plans = proposals["plans"]
        self.targets = {goal: self.plans[goal][-1]["skill"] for goal in GOALS}
        names = set(self.targets.values())
        if len(names) != len(GOALS):
            raise ValueError("The four evaluation goals must have distinct planned target skills")
        if any(step["skill"] not in names for plan in self.plans.values() for step in plan):
            raise ValueError("A plan requires an auxiliary skill outside the four-skill curriculum")
        self.functions = {
            skill["name"]: compile_reward(skill["reward_code"])
            for skill in proposals["library"]["skills"] if skill["name"] in names
        }
        torch.set_num_threads(cfg["torch_threads"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        config = PPOConfig()
        for key, value in cfg["ppo"].items():
            setattr(config, key, value)
        self.agents = {self.targets[goal]: PPOAgent(config) for goal in GOALS}

    @torch.no_grad()
    def execute(self, game, frame, step, limit, *, greedy, observer, records=None):
        agent = self.agents[step["skill"]]
        complete, reward = self.functions[step["skill"]]
        start = prev = state(game)
        spent = 0
        finished = terminal = False
        for _ in range(min(limit, self.cfg["skill_steps"])):
            observation = tensor(frame, agent)
            if greedy:
                logits, _ = agent.policy(observation)
                action = logits.argmax(-1).item()
            else:
                sampled, log_prob, _, value = agent.policy.get_action_and_value(observation)
                action = sampled.item()
            next_frame, terminal, info = transition(game, action)
            curr = state(game)
            finished = complete(prev, curr, start, step["n"])
            if type(finished) is not bool:
                raise ValueError(f"{step['skill']} completion returned a non-boolean")
            spent += 1
            if observer:
                observer(info["achievements"])
            if records is not None:
                score = reward(prev, curr, start, step["n"])
                if type(score) not in (int, float) or not math.isfinite(score) or abs(score) > 1e6:
                    raise ValueError(f"{step['skill']} produced an invalid training reward")
                records.append((pixels(frame), action, score, terminal or finished,
                                value.item(), log_prob.item()))
            frame, prev = next_frame, curr
            if terminal or finished:
                break
        return frame, spent, finished, terminal

    def rollout(self, goal, budget, sequence):
        # Every attempt starts from a fresh seeded game. Current prerequisite
        # policies execute on that same game with no teleports or inventory edits.
        seed = int(np.random.SeedSequence([self.seed, sequence]).generate_state(1)[0])
        while seed in self.cfg["reserved_seeds"]:
            seed = (seed + 1) % 2**32
        game = new_game(seed, self.cfg["episode_steps"])
        frame = game.reset()
        spent = prefix = 0
        records = []
        plan = self.plans[goal]
        for index, step in enumerate(plan):
            target = index == len(plan) - 1
            frame, used, complete, terminal = self.execute(
                game, frame, step, budget - spent, greedy=not target,
                observer=None, records=records if target else None,
            )
            spent += used
            if not target:
                prefix += used
            if terminal or not complete or spent == budget:
                break
        if records:
            agent = self.agents[self.targets[goal]]
            agent.buffer = RolloutBuffer(len(records), agent.env.observation_shape, agent.device)
            for record in records:
                agent.buffer.add(*record)
            # An attempt ends here, including a timeout or interaction budget cut.
            agent.buffer.dones[-1] = True
            agent.buffer.compute_returns_and_advantages(0, agent.config.gamma, agent.config.gae_lambda)
            metrics = {key: float(value) for key, value in agent.update().items()}
        else:
            metrics = {}
        return spent, prefix, metrics

    def evaluate(self, seeds):
        began = time.monotonic()
        results = []
        for seed in seeds:
            for goal in (*GOALS, "chain"):
                plan = self.plans["stone" if goal == "chain" else goal]
                game = new_game(seed, self.cfg["episode_steps"])
                frame = game.reset()
                spent = prefix = matched = 0
                eligible = goal == "chain"
                baseline = dict(game._player.achievements)
                last = baseline

                def observe(flags):
                    nonlocal matched, last
                    if matched < len(GOALS):
                        label = LABELS[GOALS[matched]]
                        if flags[label] > last[label]:
                            matched += 1
                    last = flags

                for index, step in enumerate(plan):
                    target = index == len(plan) - 1
                    if target:
                        baseline = last
                        eligible = True
                    frame, used, complete, terminal = self.execute(
                        game, frame, step, self.cfg["episode_steps"] - spent,
                        greedy=True, observer=observe,
                    )
                    spent += used
                    if not target:
                        prefix += used
                    if terminal or not complete or spent == self.cfg["episode_steps"]:
                        break
                success = (matched == len(GOALS) if goal == "chain"
                           else eligible and last[LABELS[goal]] > baseline[LABELS[goal]])
                results.append({"seed": seed, "goal": goal, "eligible": eligible,
                                "success": success, "real_steps": spent, "prerequisite_steps": prefix})
        summary = {}
        for goal in (*GOALS, "chain"):
            rows = [row for row in results if row["goal"] == goal]
            eligible_rows = [row for row in rows if row["eligible"]]
            summary[goal] = {
                "episodes": len(rows), "eligible_episodes": len(eligible_rows),
                "success_rate": sum(row["success"] for row in rows) / len(rows),
                "success_rate_given_prefix": (
                    sum(row["success"] for row in eligible_rows) / len(eligible_rows)
                    if eligible_rows else None
                ),
            }
        return {"summary": summary, "episodes": results, "real_steps": sum(r["real_steps"] for r in results),
                "seconds": time.monotonic() - began}

    def save_checkpoint(self, path, identity, progress):
        bundle = {
            "identity": identity, "seed": self.seed, "progress": progress,
            "policies": {name: agent.policy.state_dict() for name, agent in self.agents.items()},
            "optimizers": {name: agent.optimizer.state_dict() for name, agent in self.agents.items()},
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": [np.random.get_state()[0], np.random.get_state()[1].tolist(),
                          *np.random.get_state()[2:]],
        }
        atomic(path, lambda stream: torch.save(bundle, stream))

    def load_checkpoint(self, path, identity):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle["identity"] != identity or bundle["seed"] != self.seed:
            raise ValueError("Checkpoint configuration, code, or proposal artifact differs")
        for name, agent in self.agents.items():
            agent.policy.load_state_dict(bundle["policies"][name])
            agent.optimizer.load_state_dict(bundle["optimizers"][name])
        torch.set_rng_state(bundle["torch_rng"])
        algorithm, values, position, has_gaussian, cached = bundle["numpy_rng"]
        np.random.set_state((algorithm, np.array(values, dtype=np.uint32), position, has_gaussian, cached))
        return bundle["progress"]


def train(proposals, cfg, seed, out, identity):
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    curriculum = Curriculum(proposals, cfg, seed)
    counts = dict.fromkeys(GOALS, 0)
    progress = {"counts": counts, "attempts": 0, "prerequisite_steps": 0,
                "seconds": 0.0, "evaluations": [], "first_threshold_steps": None,
                "updates": {goal: {"policy_updates": 0, "attempts": 0, "prerequisite_steps": 0,
                                   "loss_sums": {}} for goal in GOALS}}
    if checkpoint.exists():
        progress = curriculum.load_checkpoint(checkpoint, identity)
        counts = progress["counts"]
    for budget in cfg["budgets_per_goal"][len(progress["evaluations"]):]:
        for goal in GOALS:
            while counts[goal] < budget:
                began = time.monotonic()
                spent, prefix, metrics = curriculum.rollout(
                    goal, min(cfg["rollout_steps"], budget - counts[goal]), progress["attempts"],
                )
                counts[goal] += spent
                progress["attempts"] += 1
                progress["prerequisite_steps"] += prefix
                progress["seconds"] += time.monotonic() - began
                totals = progress["updates"][goal]
                totals["attempts"] += 1
                totals["prerequisite_steps"] += prefix
                if metrics:
                    totals["policy_updates"] += 1
                    for name, value in metrics.items():
                        totals["loss_sums"][name] = totals["loss_sums"].get(name, 0.0) + value
                if progress["attempts"] % cfg["checkpoint_every_attempts"] == 0:
                    curriculum.save_checkpoint(checkpoint, identity, progress)
        evaluation = curriculum.evaluate(cfg["evaluation_seeds"])
        total = sum(counts.values())
        if (progress["first_threshold_steps"] is None
                and evaluation["summary"]["chain"]["success_rate"] >= cfg["success_threshold"]):
            progress["first_threshold_steps"] = total
        progress["evaluations"].append({
            "training_steps": total, "training_seconds": progress["seconds"],
            "training_prerequisite_steps": progress["prerequisite_steps"],
            "training_metrics": {
                goal: {**stats, "mean_metrics": {
                    name: total / stats["policy_updates"] for name, total in stats["loss_sums"].items()
                }} for goal, stats in progress["updates"].items()
            },
            **evaluation,
        })
        curriculum.save_checkpoint(out / f"steps-{total}.pt", identity, progress)
        curriculum.save_checkpoint(checkpoint, identity, progress)
        save(out / "results.json", progress)
    save(out / "results.json", progress)
    return progress
