"""Check paper exports with synthetic saved evaluations."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ..artifacts import save
from .__main__ import GOALS


class ReportTests(unittest.TestCase):
    def test_cli_exports_and_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in ("static", "real-probes"):
                folder = root / condition
                save(folder / "run.json", {
                    "condition": condition, "comparison_identity": "test-config",
                    "source_identity": "test-code", "runtime": {}, "python_hash_seed": "0",
                    "config": {"training": {"seeds": [1, 2], "frames_per_skill": [25, 50]}},
                })
                for seed, rate in ((1, 0.25), (2, 0.75)):
                    if condition == "real-probes" and seed == 2:
                        continue
                    metrics = {"episodes": 4, "success_rate": rate}
                    for cap in ([25, 50] if condition == "static" else [25]):
                        save(folder / f"seed-{seed}/cap-{cap}/comparison_result.json", {
                            "scalar_stage": "done", "training_steps": 4 * cap,
                            "evaluations": [{"evaluation_steps": 25, "summary": dict.fromkeys(GOALS, metrics)}],
                        })
            out = root / "paper"
            subprocess.run([
                sys.executable, "-m", "Comparison_Conditions.paper", str(root / "static"),
                str(root / "real-probes"), "--out", str(out),
            ], check=True, capture_output=True)
            with (out / "success_by_budget.csv").open() as stream:
                rows = {(r["condition"], r["frame_cap_per_skill"], r["goal"]): r for r in csv.DictReader(stream)}
            static = rows["static", "50", "chain"]
            self.assertEqual(float(static["mean_success"]), 0.5)
            self.assertAlmostEqual(float(static["seed_sd"]), 0.35355339)
            self.assertEqual(static["evaluation_episodes"], "8")
            self.assertEqual(rows["real-probes", "25", "chain"]["seed_sd"], "")
            self.assertEqual(rows["real-probes", "50", "chain"]["mean_success"], "")
            with (out / "seed_status.csv").open() as stream:
                statuses = {row["status"] for row in csv.DictReader(stream)}
            self.assertEqual(statuses, {"done", "results_missing"})
            table = (out / "skill_success.tex").read_text()
            self.assertIn(r"$50.0 \pm 35.4$", table)
            self.assertIn("Real-game probes & -- & -- & -- & -- & -- & 0/2", table)
            self.assertTrue((out / "stone_plan.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((out / "stone_plan.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("<svg", (out / "stone_plan.svg").read_text())
