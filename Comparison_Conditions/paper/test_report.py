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
                    "config": {"training": {"seeds": [1, 2], "budgets_per_goal": [25, 50]}},
                })
                for seed, rate in ((1, 0.25), (2, 0.75)):
                    if condition == "real-probes" and seed == 2:
                        continue
                    metrics = {"episodes": 4, "eligible_episodes": 4, "success_rate": rate,
                               "success_rate_given_prefix": rate}
                    budgets = [100, 200] if condition == "static" else [100]
                    save(folder / f"seed-{seed}" / "results.json", {
                        "first_threshold_steps": None,
                        "evaluations": [{"training_steps": budget, "real_steps": 25,
                                         "summary": dict.fromkeys(GOALS, metrics)} for budget in budgets],
                    })
            out = root / "paper"
            subprocess.run([
                sys.executable, "-m", "Comparison_Conditions.paper", str(root / "static"),
                str(root / "real-probes"), "--out", str(out),
            ], check=True, capture_output=True)
            with (out / "success_by_budget.csv").open() as stream:
                rows = {(r["condition"], r["training_steps"], r["goal"]): r for r in csv.DictReader(stream)}
            static = rows["static", "200", "chain"]
            self.assertEqual(float(static["mean_success"]), 0.5)
            self.assertAlmostEqual(float(static["seed_sd"]), 0.35355339)
            self.assertEqual(static["evaluation_episodes"], "8")
            self.assertEqual(rows["real-probes", "100", "chain"]["seed_sd"], "")
            self.assertEqual(rows["real-probes", "200", "chain"]["mean_success"], "")
            with (out / "seed_status.csv").open() as stream:
                statuses = {row["status"] for row in csv.DictReader(stream)}
            self.assertEqual(statuses, {"evaluated", "results_missing", "checkpoint_missing"})
            table = (out / "skill_success.tex").read_text()
            self.assertIn(r"$50.0 \pm 35.4$", table)
            self.assertIn("Real-game probes & -- & -- & -- & -- & -- & 0/2", table)
            self.assertTrue((out / "full_chain.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((out / "full_chain.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("<svg", (out / "full_chain.svg").read_text())
