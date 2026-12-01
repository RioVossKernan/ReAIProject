"""Real Crafter evidence checks and SCALAR handoff tests."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .__main__ import run_locked, validate
from .artifacts import digest, read, save
from .env import ACTIONS, new_game, snapshot, transition, verify_replay
from .evidence import collect
from .scalar_runner import ACHIEVEMENTS, scalar_identity

SMOKE = Path(__file__).parent / "configs" / "smoke.json"


def fake_rulebook(*, examples, settings):
    manifest = read(examples)
    if not manifest:
        raise AssertionError("Evidence missing")
    return {"rulebook": "Development fixture", "calls": [
        {"prompt": "scripted vision input", "response": "Development fixture"}
    ], "usage": {"calls": 0}, "development_fixture": True}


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

    def test_splits_are_disjoint(self):
        cfg = read(SMOKE)
        cfg["training"]["evaluation_seed"] = cfg["evidence"]["seeds"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate(cfg)

    def test_native_loop_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "SCALAR loop and evaluator"):
                scalar_identity(Path(temporary), lambda _: None)

    def test_four_conditions_delegate_and_resume(self):
        import shutil

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root / "SCALAR"
            for name in ("scalar/loop.py", "scalar/eval.py", "configs/default.yaml"):
                path = upstream / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# subprocess mocked")
            cfg = read(SMOKE)
            cfg["rulebook"]["adapter"] = f"{__name__}:fake_rulebook"
            cfg["evidence"]["real_probe_manifest"] = str(root / "real-probes/evidence/manifest.json")
            config = root / "config.json"
            save(config, cfg)

            def native(module, args, *_paths, **_kwargs):
                if module.endswith("scalar_adapter"):
                    native_cfg = read(args[1])
                    directory = Path(native_cfg["run"]["dir"])
                    self.assertEqual(Path(native_cfg["run"]["rulebook"]).read_text(), "Development fixture")
                    self.assertEqual(native_cfg["run"]["goal_key"], "stone")
                    self.assertFalse(native_cfg["frontier"]["enabled"])
                    if "--stop-before" in args:
                        save(directory / "state.json", {"stage": "train", "total_frames": 0})
                        return 5
                    save(directory / "state.json", {"stage": "done", "total_frames": 8})
                    (directory / "ckpt").mkdir()
                    (directory / "ckpt/params.msgpack").touch()
                else:
                    self.assertEqual(module, "scalar.eval")
                    save(Path(args[1]) / "eval_seed301_greedy.json", {
                        "achievements": dict.fromkeys(ACHIEVEMENTS.values(), 50),
                        "goal_success": 0.25, "episodes": 2, "mean_length": 4,
                    })
                return 0

            for condition in ("real-probes", "static", "recorded", "world-model"):
                external = None
                if condition == "world-model":
                    external = root / "export"
                    shutil.copytree(root / "real-probes/evidence/public", external / "public")
                    save(external / "provenance.json", {
                        "anchor_manifest_sha256": digest(cfg["evidence"]["real_probe_manifest"]),
                        "model_checkpoint": "development-fixture",
                    })
                args = Namespace(config=config, condition=condition, world_model_input=external,
                                 stage="all", scalar_root=upstream)
                out = root / condition
                with patch("Comparison_Conditions.scalar_runner.run_native", side_effect=native) as launch:
                    args.stage = "evidence"
                    run_locked(args, out)
                    self.assertEqual(launch.call_count, 0)
                    args.stage = "rulebook"
                    run_locked(args, out)
                    args.stage = "proposals"
                    run_locked(args, out)
                    self.assertEqual(launch.call_count, 2)
                    args.stage = "all"
                    run_locked(args, out)
                    self.assertEqual(launch.call_count, 6)
                    args.stage = "evaluate"
                    args.seed, args.budget = 201, 8
                    run_locked(args, out)
                    self.assertEqual(launch.call_count, 7)
                result = read(out / "seed-201/cap-8/comparison_result.json")
                self.assertEqual(result["evaluations"][0]["summary"]["chain"]["success_rate"], 0.25)
                self.assertEqual(result["evaluations"][0]["summary"]["wood"]["success_rate"], 0.5)
