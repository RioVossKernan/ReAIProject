"""Development checks with real Crafter/PPO and scripted inference."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .__main__ import run_locked, validate
from .artifacts import digest, read, save
from .env import ACTIONS, new_game, snapshot, state, transition, verify_replay
from .evidence import collect
from .scalar_adapter import FIELDS, GOALS, compile_reward, render
from scalar.llm.client import LLMClient

SMOKE = Path(__file__).parent / "configs" / "smoke.json"


def fake_rulebook(*, examples, settings):
    manifest = read(examples)
    if not manifest:
        raise AssertionError("Evidence missing")
    return {"rulebook": "Development fixture", "calls": [
        {"prompt": "scripted vision input", "response": "Development fixture"}
    ], "usage": {"calls": 0}, "development_fixture": True}


def fake_text(self, messages, tag):
    prompt = messages[1]["content"]
    assert "achievement" not in prompt.lower()
    assert "craftax" not in prompt.lower()
    stage, _, name = tag.split("#")[0].partition(":")
    count = "lambda n: n"
    one = "lambda n: 1"
    if stage == "extract":
        return json.dumps({"skills": [
            {"name": key + "_skill", "gain": {key: {
                "type": "placed" if key == "table" else "inventory", "expression": count,
            }}} for key in GOALS
        ]})
    key = name.removesuffix("_skill")
    if stage == "prereqs":
        requirements = {"wood": {}, "table": {"wood": "lambda n: 2*n"},
                        "wood_pickaxe": {"table": one, "wood": count},
                        "stone": {"wood_pickaxe": one}}
        req = requirements[key]
        return json.dumps({"requirements": req, "consumption": {"wood": req["wood"]} if "wood" in req else {}})
    if stage == "reward_design":
        return json.dumps({"sparse_reward_only_function": "read the corresponding counter"})
    field = "near_table" if key == "table" else key
    return json.dumps({"code": (
        f"def task_is_done(prev, curr, start, n):\n    return curr[{field!r}] - start[{field!r}] >= n\n"
        f"def task_reward(prev, curr, start, n):\n    return curr[{field!r}] - prev[{field!r}]\n"
    )})


class ComparisonTests(unittest.TestCase):
    def test_snapshot_independence_and_rng(self):
        game = new_game(100, 100)
        game.reset()
        for _ in range(9):
            transition(game, 0)
        saved = snapshot(game)
        self.assertIs(saved._player.random, saved._world.random)
        self.assertIs(saved._player.world, saved._world)
        self.assertIsNot(saved._world.random, game._world.random)
        expected = [transition(game, action) for action in (1, 4, 5)]
        branch = snapshot(saved)
        transition(branch, 3)
        replay = snapshot(saved)
        for action, outcome in zip((1, 4, 5), expected, strict=True):
            verify_replay(outcome, transition(replay, action))
        np.testing.assert_array_equal(game._world.random.get_state()[1], replay._world.random.get_state()[1])
        self.assertEqual(saved._step, 9)

    def test_evidence_alignment_and_static_metadata(self):
        cfg = read(SMOKE)["evidence"]
        cfg.update(episode_steps=cfg["warmup_steps"] + 2, clip_steps=10)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = {kind: collect(kind, cfg, root / kind)
                         for kind in ("static", "recorded", "real-probes")}
            self.assertEqual(manifests["real-probes"]["probe_steps"], len(cfg["seeds"]) * len(cfg["candidate_actions"]))
            for kind, manifest in manifests.items():
                folder = root / kind
                examples = read(folder / "public" / "examples.json")
                for source in manifest["sources"]:
                    history = np.load(folder / source["history"])
                    frames, actions = history["observations"], history["actions"]
                    self.assertEqual(len(frames), len(actions) + 1)
                    sample = examples[source["public_index"]]
                    from PIL import Image
                    if kind == "static":
                        self.assertEqual(set(sample), {"image"})
                        with Image.open(folder / "public" / sample["image"]) as image:
                            self.assertEqual(image.info, {})
                            np.testing.assert_array_equal(image, frames[-1])
                    elif kind == "recorded":
                        self.assertEqual(len(sample["actions"]), 2)
                        game = new_game(source["seed"], cfg["episode_steps"])
                        frame = game.reset()
                        for action in actions:
                            frame, _, _ = transition(game, int(action))
                        for i, name in enumerate(sample["frames"]):
                            with Image.open(folder / "public" / name) as image:
                                np.testing.assert_array_equal(image, frame)
                            if i < len(sample["actions"]):
                                frame, done, _ = transition(game, ACTIONS.index(sample["actions"][i]))
                                self.assertEqual(done, i == 1)
            for sources in (m["sources"] for m in manifests.values()):
                self.assertEqual([s["sha256"] for s in sources],
                                 [s["sha256"] for s in manifests["static"]["sources"]])

    def test_no_achievement_inputs_and_disjoint_seeds(self):
        game = new_game(5, 30)
        game.reset()
        self.assertEqual(set(state(game)), set(FIELDS))
        self.assertNotIn("achievement", render("extract", RULEBOOK="observations").lower())
        with self.assertRaisesRegex(ValueError, "declared field"):
            compile_reward("def task_is_done(prev, curr, start, n):\n    return curr['collect_wood'] > 0\n"
                           "def task_reward(prev, curr, start, n):\n    return 0")
        cfg = read(SMOKE)
        cfg["training"]["evaluation_seeds"] = cfg["evidence"]["seeds"]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate(cfg)

    def test_four_loops_resume_and_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = read(SMOKE)
            cfg["rulebook"]["adapter"] = f"{__name__}:fake_rulebook"
            cfg["evidence"]["real_probe_manifest"] = str(root / "real-probes/evidence/manifest.json")
            cfg["training"]["budgets_per_goal"] = [6, 10]
            config = root / "config.json"
            save(config, cfg)
            with patch.object(LLMClient, "chat", fake_text):
                for condition in ("real-probes", "static", "recorded", "world-model"):
                    external = None
                    if condition == "world-model":
                        import shutil
                        external = root / "export"
                        shutil.copytree(root / "real-probes/evidence/public", external / "public")
                        save(external / "provenance.json", {
                            "anchor_manifest_sha256": digest(cfg["evidence"]["real_probe_manifest"]),
                            "model_checkpoint": "development-fixture",
                        })
                    out = root / condition
                    args = Namespace(config=config, condition=condition, world_model_input=external, stage="all")
                    run_locked(args, out)
                    rules = digest(out / "rulebook.json")
                    skills = digest(out / "proposals.json")
                    results_path = out / "seed-201" / "results.json"
                    progress = read(results_path)
                    self.assertEqual(progress["counts"], dict.fromkeys(GOALS, 10))
                    self.assertGreater(progress["prerequisite_steps"], 0)
                    self.assertEqual([row["training_steps"] for row in progress["evaluations"]], [24, 40])
                    self.assertTrue(all(row["summary"]["chain"]["episodes"] == 2 for row in progress["evaluations"]))
                    with patch.object(LLMClient, "chat", side_effect=AssertionError("Unexpected regeneration")):
                        run_locked(args, out)
                    self.assertEqual((rules, skills), (digest(out / "rulebook.json"), digest(out / "proposals.json")))
                    self.assertEqual(progress, read(results_path))
                    args.stage = "evaluate"
                    args.checkpoint = out / "seed-201" / "steps-24.pt"
                    args.seed = 201
                    with patch("builtins.print"):
                        run_locked(args, out)
                    self.assertEqual(read(out / "evaluation-seed-201-steps-24.json")["episodes"],
                                     progress["evaluations"][0]["episodes"])
                    args.seed = 999
                    with self.assertRaisesRegex(ValueError, "differs"):
                        run_locked(args, out)

    def test_resume_after_interrupted_training(self):
        from .training import Curriculum

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = read(SMOKE)
            cfg["rulebook"]["adapter"] = f"{__name__}:fake_rulebook"
            config = root / "config.json"
            save(config, cfg)
            out = root / "static"
            args = Namespace(config=config, condition="static", world_model_input=None, stage="all")
            original_evaluate = Curriculum.evaluate
            calls = 0

            def interrupt_second_evaluation(self, seeds):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InterruptedError("Simulated interruption")
                return original_evaluate(self, seeds)

            with patch.object(LLMClient, "chat", fake_text), patch.object(
                Curriculum, "evaluate", interrupt_second_evaluation
            ), self.assertRaises(InterruptedError):
                run_locked(args, out)
            first_checkpoint = out / "seed-201/steps-32.pt"
            first_digest = digest(first_checkpoint)
            with patch.object(LLMClient, "chat", side_effect=AssertionError("Unexpected regeneration")):
                run_locked(args, out)
            progress = read(out / "seed-201/results.json")
            self.assertEqual(progress["counts"], dict.fromkeys(GOALS, 16))
            self.assertEqual([row["training_steps"] for row in progress["evaluations"]], [32, 64])
            self.assertEqual(digest(first_checkpoint), first_digest)
