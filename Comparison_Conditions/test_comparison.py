"""Offline archive, shared-pipeline handoff, and report tests."""
from argparse import Namespace
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from .__main__ import run
from .artifacts import digest, read, save
from .evidence import MAIN, PAIRED, prepare, select
from .report import METRICS, collect, report_experiment


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = read(Path(__file__).parent / "configs/smoke.json")
        self.archive = self.root / "archive.jsonl"
        rows = []
        for n in range(6):
            for kind, twin, source in (("r", "d", "policy_rollout"), ("d", "r", "world_model_dream")):
                key = f"{kind}{n}"
                rows.append({"clip_id": key, "paired_clip_id": f"{twin}{n}", "source": source,
                             "n_frames": 4, "fps": 15, "actions": [0, 1, 2, 3],
                             "split": "train", "video": f"s3://example/{key}.mp4"})
        rows.append({**rows[0], "clip_id": "probe", "source": "world_model_probe"})
        self.archive.write_text("\n".join(json.dumps(row) for row in rows))
        self.plan = select(self.archive, self.cfg["evidence"])

    def test_sampling_reproduces_the_four_conditions_and_matched_pairs(self):
        self.assertEqual(self.plan, select(self.archive, self.cfg["evidence"]))
        cells = {c["condition"]: c["clip_ids"] for c in self.plan["cells"] if c["vlm_frames"] == 8}
        self.assertEqual(set(cells), set(MAIN + PAIRED))
        self.assertEqual(cells["real"], cells["static"])
        self.assertEqual(cells["real"][:2], cells["mixed"][::2])
        self.assertEqual(len(cells["mixed"][1::2]), 2)
        rows = self.plan["clips"]
        for r, d in zip(cells["matched-real"], cells["matched-dream"], strict=True):
            self.assertEqual(rows[r]["paired_clip_id"], d)
        for d in cells["mixed"][1::2]:
            self.assertNotIn(rows[d]["paired_clip_id"], cells["mixed"][::2])
        self.assertNotIn("probe", rows)
        with self.assertRaisesRegex(ValueError, "only"):
            select(self.archive, {**self.cfg["evidence"], "frame_budgets": [16]})

    def test_public_static_uses_the_same_pixels_without_order_metadata(self):
        def fake_decode(path, indices, count):
            return [Image.new("RGB", (8, 8), (int(path.stem[1:]), i, 0)) for i in indices]

        cache = self.root / "cache"
        cache.mkdir()
        for key in self.plan["clips"]:
            (cache / f"{key}.mp4").touch()
        pixels = {}
        for kind in ("static", "real"):
            cell = next(c for c in self.plan["cells"] if c["condition"] == kind)
            directory = self.root / kind
            with patch("Comparison_Conditions.evidence.decode", side_effect=fake_decode):
                prepare(self.plan, cell, cache, directory)
            public = directory / "public"
            examples = read(public / "examples.json")
            if kind == "static":
                self.assertTrue(all(set(entry) == {"image"} for entry in examples))
            else:
                self.assertTrue(all(set(entry) == {"frames"} for entry in examples))
            pixels[kind] = sorted(Image.open(p).getpixel((0, 0)) for p in public.glob("*.png"))
        self.assertEqual(pixels["real"], pixels["static"])

    def test_adapter_handoff_and_frame_count(self):
        args = Namespace(condition="real", frames=4, stage="rulebook", cache=None)
        job = self.root / "real/frames-4"
        evidence = job / "evidence"
        save(evidence / "public/examples.json", [])
        save(evidence / "manifest.json", {"public_hashes": {
            "examples.json": digest(evidence / "public/examples.json")
        }})
        with patch("Comparison_Conditions.integrations.generate_rulebook",
                   return_value={"rulebook": "fixture", "frames_consumed": 3}) as infer:
            with self.assertRaisesRegex(ValueError, "exact number"):
                run(args, self.cfg, self.root, self.plan)
            infer.return_value["frames_consumed"] = 4
            run(args, self.cfg, self.root, self.plan)
            run(args, self.cfg, self.root, self.plan)
            self.assertEqual(infer.call_count, 2)
        self.assertEqual(read(job / "rulebook.json")["rulebook"], "fixture")

    def test_full_archive_keeps_all_frames_of_each_real_clip(self):
        cfg = {**self.cfg["evidence"], "frame_budgets": ["all"], "conditions": ["real"]}
        plan = select(self.archive, cfg)
        self.assertEqual(len(plan["clips"]), 6)
        cell = plan["cells"][0]
        self.assertEqual(cell["vlm_frames"], 24)
        cache = self.root / "cache"
        cache.mkdir()
        for key in plan["clips"]:
            (cache / f"{key}.mp4").touch()
        with patch("Comparison_Conditions.evidence.decode",
                   side_effect=lambda path, indices, count: [Image.new("RGB", (8, 8)) for _ in indices]) as decoder:
            prepare(plan, cell, cache, self.root / "evidence")
        self.assertEqual([call.args[1] for call in decoder.call_args_list], [[0, 1, 2, 3]] * 6)

    def test_batched_rulebook_keeps_clip_provenance_and_resumes(self):
        from .integrations import consolidate_archive

        evidence = self.root / "evidence"
        save(evidence / "manifest.json", {"inputs": [{"clip_id": f"real-{i}"} for i in range(4)]})
        clips = [[{"frames": [f"frame-{i}"], "response": "a" * 500}] for i in range(4)]
        settings = {"batch_input_bytes": 850, "batch_output_tokens": 64,
                    "final_tokens": 128, "model": "writer"}

        def write_output(args, check):
            md = Path(args[args.index("--output") + 1])
            md.write_text("A concise rule.")
            save(md.with_suffix(".json"), {"rule": "fixture"})

        with patch.dict("os.environ", {"RULEBOOK_BASE_URL": "http://test/v1"}), patch(
            "subprocess.run", side_effect=write_output,
        ) as writer:
            result = consolidate_archive(evidence, clips, settings)
            self.assertEqual(result["frames_consumed"], 4)
            self.assertEqual(writer.call_count, 5)
            self.assertEqual(consolidate_archive(evidence, clips, settings), result)
            self.assertEqual(writer.call_count, 5)
        first = read(evidence / "consolidation/level-00-batch-0000-input.json")
        self.assertEqual(first[0]["id"], "real-0")

    def test_team_adapter_preserves_the_shared_pipeline_and_input_format(self):
        from .integrations import team_rulebook

        public = self.root / "public"
        public.mkdir()
        Image.new("RGB", (8, 8)).save(public / "frame.png")
        examples = public / "examples.json"
        save(examples, [{"image": "frame.png"}, {"frames": ["frame.png", "frame.png"]}])
        requests = []

        class Client:
            params = {}
            usage = {}

            def __init__(self, **settings):
                pass

            def check_server(self):
                pass

            def chat(self, messages, tag):
                requests.append(messages)
                return "Scripted response"

        def message(frames, instruction, size):
            return {"role": "user", "content": [{"type": "image_url"} for _ in frames]
                    + [{"type": "text", "text": instruction}]}

        upstream = SimpleNamespace(
            SYSTEM="Shared system", OBSERVE="These {n} frames are ordered.\nShared questions",
            MERGE="Merge {n}: {notes}",
        )
        with patch.dict(sys.modules, {
            "VLM_Model": SimpleNamespace(write_rulebook=upstream),
            "vlm_client": SimpleNamespace(DEFAULT_BASE_URL="", DEFAULT_MODEL="",
                                          VLMClient=Client, clip_message=message),
        }):
            result = team_rulebook(examples=examples, settings={})
        self.assertEqual(result["frames_consumed"], 3)
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0][-1]["content"][-1]["text"],
                         "This is an independent screenshot.\nShared questions")
        self.assertEqual(requests[1][-1]["content"][-1]["text"],
                         "These 2 frames are ordered.\nShared questions")
        self.assertTrue(requests[2][-1]["content"].startswith("Merge 2:"))

    def test_single_budget_report_preserves_early_results(self):
        self.cfg["evidence"]["frame_budgets"] = [4]
        plan = select(self.archive, self.cfg["evidence"])
        save(self.root / "config.json", self.cfg)
        save(self.root / "selection.json", plan)
        metrics = dict.fromkeys(METRICS, 0.5)
        save(self.root / "real/frames-4/seed-201/result.json", {
            "status": "stuck", "last_rl_steps": 8, "ended_early": True,
            "evaluations": [{"rl_steps": 8, "episodes": 2, **metrics}],
        })
        rows, statuses = collect(self.root, self.cfg, plan)
        out = [r for r in rows if r["condition"] == "real" and r["vlm_frames"] == 4
               and r["metric"] == "collect_wood"]
        self.assertEqual([r["mean"] for r in out], [50, None])
        self.assertTrue(any(s["ended_early"] for s in statuses))
        # Exercise one metric's actual figure and table export in both experiment groups.
        with patch.dict("Comparison_Conditions.report.METRICS", {"collect_wood": "Collect wood (%)"}, clear=True):
            report_experiment(self.root, [4])
        analysis = self.root / "analysis"
        self.assertTrue((analysis / "main-collect_wood-heatmap.pdf").read_bytes().startswith(b"%PDF"))
        self.assertTrue((analysis / "matched-collect_wood-frames-4.tex").is_file())
        with (analysis / "main-collect_wood-frames-4.csv").open() as stream:
            csv_rows = list(csv.DictReader(stream))
        self.assertTrue(any(r["mean"] == "" and r["rl_steps"] == "16" for r in csv_rows))
