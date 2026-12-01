"""Export a full-chain learning curve and per-skill tables from saved runs."""
import argparse
import csv
import io
from pathlib import Path
from statistics import mean, stdev

from ..__main__ import ROOT, fingerprint
from ..artifacts import atomic, read, save

LABELS = {
    "static": "Static frames",
    "recorded": "Recorded gameplay",
    "real-probes": "Real-game probes",
    "world-model": "Learned-model probes",
}
GOALS = {
    "wood": "Collect wood",
    "table": "Place table",
    "wood_pickaxe": "Make wood pickaxe",
    "stone": "Collect stone",
    "chain": "Full chain",
}
STYLES = (("#0072B2", "o", "-"), ("#D55E00", "s", "--"),
          ("#009E73", "^", "-."), ("#CC79A7", "D", ":"))


def load_runs(paths):
    """Align observations by condition, training seed, and scheduled checkpoint."""
    identities = set()
    observations = {}
    availability = []
    expected = {}
    for path in paths:
        record = read(path / "run.json")
        identities.add((record["comparison_identity"], record["source_identity"],
                        fingerprint(record["runtime"]), record["python_hash_seed"]))
        settings = record["config"]["training"]
        budgets = [4 * budget for budget in settings["budgets_per_goal"]]
        condition = record["condition"]
        if condition not in LABELS:
            raise ValueError(f"Unknown condition: {condition}")
        seeds = expected.setdefault(condition, set())
        for seed in settings["seeds"]:
            if seed in seeds:
                raise ValueError(f"Duplicate run for {condition}, training seed {seed}")
            seeds.add(seed)
            result_path = path / f"seed-{seed}" / "results.json"
            result = read(result_path) if result_path.exists() else {}
            evaluations = {}
            for row in result.get("evaluations", []):
                budget = row["training_steps"]
                if budget not in budgets or budget in evaluations:
                    raise ValueError(f"Unexpected or duplicate checkpoint {budget} in {result_path}")
                evaluations[budget] = row
                observations[condition, seed, budget] = row
            for budget in budgets:
                row = evaluations.get(budget)
                availability.append({
                    "condition": condition,
                    "seed": seed,
                    "training_steps": budget,
                    "status": "evaluated" if row is not None else (
                        "checkpoint_missing" if result_path.exists() else "results_missing"
                    ),
                    "first_threshold_steps": result.get("first_threshold_steps"),
                    "evaluation_steps": row["real_steps"] if row is not None else None,
                    "training_prerequisite_steps": row.get("training_prerequisite_steps") if row else None,
                    "run": str(path.resolve()),
                })
    if len(identities) != 1:
        raise ValueError("Report requires matching comparison settings, source code and runtime")
    budgets = sorted({row["training_steps"] for row in availability})
    return expected, budgets, observations, availability


def summarize(expected, budgets, observations):
    """Average seed-level rates with equal weight for each trained policy."""
    rows = []
    for condition in LABELS:
        if condition not in expected:
            continue
        seeds = sorted(expected[condition])
        for budget in budgets:
            for goal in GOALS:
                metrics = [
                    observations[condition, seed, budget]["summary"][goal]
                    for seed in seeds if (condition, seed, budget) in observations
                ]
                rates = [rollup["success_rate"] for rollup in metrics]
                conditional = [rollup["success_rate_given_prefix"] for rollup in metrics
                               if rollup["success_rate_given_prefix"] is not None]
                rows.append({
                    "condition": condition, "training_steps": budget, "goal": goal,
                    "evaluated_seeds": len(metrics), "expected_seeds": len(seeds),
                    "evaluation_episodes": sum(m["episodes"] for m in metrics),
                    "eligible_episodes": sum(m["eligible_episodes"] for m in metrics),
                    "mean_success": mean(rates) if rates else None,
                    "seed_sd": stdev(rates) if len(rates) > 1 else None,
                    "mean_success_given_prefix": mean(conditional) if conditional else None,
                    "seeds_with_eligible_episodes": len(conditional),
                })
    return rows


def write_csv(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda stream: stream.write(buffer.getvalue().encode()))


def table_value(row):
    rate = row["mean_success"]
    sd = row["seed_sd"]
    if rate is None:
        return "--"
    if sd is None:
        return f"{100 * rate:.1f}"
    return rf"${100 * rate:.1f} \pm {100 * sd:.1f}$"


def latex_table(rows, budget):
    by_condition = {}
    for row in rows:
        if row["training_steps"] == budget:
            by_condition.setdefault(row["condition"], []).append(row)
    newline = r" \\"
    lines = [
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Crafter success (\%) at {budget:,} training steps. Values are means "
        r"across training seeds with sample standard deviations when available. "
        r"Seed counts are evaluated/expected. Dashes indicate missing results.}",
        r"\label{tab:crafter-skill-success}", r"\begin{tabular}{lrrrrrr}", r"\hline",
        "Condition & Wood & Table & Wood pickaxe & Stone & Full chain & Seeds" + newline,
        r"\hline",
    ]
    for condition, group in by_condition.items():
        counts = f"{group[0]['evaluated_seeds']}/{group[0]['expected_seeds']}"
        lines.append(" & ".join([LABELS[condition], *(table_value(row) for row in group), counts]) + newline)
    return "\n".join([*lines, r"\hline", r"\end{tabular}", r"\end{table}", ""])


def plot(out, rows, budgets):
    from matplotlib import use
    use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
        for (condition, label), (color, marker, line) in zip(LABELS.items(), STYLES, strict=True):
            track = [row for row in rows if row["condition"] == condition and row["goal"] == "chain"]
            if not any(row["evaluated_seeds"] for row in track):
                continue
            x = [row["training_steps"] for row in track]
            y = [100 * row["mean_success"] if row["mean_success"] is not None else float("nan")
                 for row in track]
            ax.plot(x, y, color=color, linestyle=line, label=label, linewidth=1.5)
            for step, value, row in zip(x, y, track, strict=True):
                if not row["evaluated_seeds"]:
                    continue
                sd = row["seed_sd"]
                error = [[min(100 * sd, value)], [min(100 * sd, 100 - value)]] if sd is not None else None
                ax.errorbar(step, value, yerr=error,
                            color=color, marker=marker, linestyle="none", capsize=3,
                            markerfacecolor=color if row["evaluated_seeds"] == row["expected_seeds"] else "white",
                            markersize=5)
        ax.set(xlabel="Real Crafter training steps", ylabel="Full-chain success",
               ylim=(-3, 103), xticks=budgets)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_yticks(range(0, 101, 25))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
        for suffix in ("pdf", "svg", "png"):
            atomic(out / f"full_chain.{suffix}",
                   lambda stream: fig.savefig(stream, format=suffix, dpi=300))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table-budget", type=int,
                        help="Scheduled total training steps for the LaTeX table (default: final budget)")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "Comparison_Conditions"):
        parser.error("Place report outputs in Comparison_Conditions or outside the checkout")
    expected, budgets, observations, availability = load_runs(args.runs)
    budget = args.table_budget if args.table_budget is not None else budgets[-1]
    if budget not in budgets:
        parser.error(f"Choose a scheduled table budget from {budgets}")
    if not observations:
        write_csv(out / "seed_status.csv", availability)
        parser.error("No evaluated checkpoints found. See seed_status.csv for missing results.")
    rows = summarize(expected, budgets, observations)
    write_csv(out / "success_by_budget.csv", rows)
    write_csv(out / "seed_status.csv", availability)
    tex = latex_table(rows, budget)
    atomic(out / "skill_success.tex", lambda stream: stream.write(tex.encode()))
    plot(out, rows, budgets)
    save(out / "report.json", {
        "runs": [str(path.resolve()) for path in args.runs],
        "table_budget": budget,
        "policy_metrics_only": True,
        "figure_caption": (
            "Full-chain success on held-out Crafter games versus real environment training steps. "
            "Points show the mean across training seeds. Error bars show one sample standard "
            "deviation across seeds when at least two seeds are available, clipped to 0–100%. "
            "Open markers indicate "
            "that some expected training seeds lack results. Missing checkpoints are omitted."
        ),
    })
    print(out)


if __name__ == "__main__":
    main()
