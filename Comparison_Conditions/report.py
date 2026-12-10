"""Publication plots and tables from saved native evaluations."""
import csv
from statistics import mean, stdev

from .artifacts import read
from .evidence import MAIN, PAIRED
from .scalar_runner import MILESTONES

LABELS = dict(zip(MAIN + PAIRED, (
    "Real video", "Shuffled stills", "Dream video", "50/50 mix", "Matched real", "Matched dream",
), strict=True))
CLIP_LABELS = {"real": "Real only", "world_model": "World model only", "mixed": "Mixed"}
GOAL_METRIC = {"goal_success": "SCALAR goal completion (%)"}
METRICS = {"mean_achievements": "Mean achievements", **{
    key: key.replace("_", " ").capitalize() + " (%)" for key in MILESTONES
}}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def budget_key(plan):
    return "vlm_clips" if plan.get("budget_unit") == "clips" else "vlm_frames"


def collect(out, cfg, plan):
    seeds = cfg["training"]["seeds"]
    checkpoints = set(cfg["training"]["checkpoints"])
    aggregate, statuses = [], []
    field = budget_key(plan)
    unit = plan.get("budget_unit", "frames")
    metrics = {**METRICS, **GOAL_METRIC} if unit == "clips" else METRICS
    for cell in plan["cells"]:
        condition, frames = cell["condition"], cell[field]
        outcomes = {}
        for seed in seeds:
            path = out / condition / f"{unit}-{frames}" / f"seed-{seed}/result.json"
            result = read(path) if path.exists() else {}
            statuses.append({
                "condition": condition, field: frames, "seed": seed,
                "status": result.get("status", "missing"), "reason": result.get("reason"),
                "last_rl_steps": result.get("last_rl_steps"), "ended_early": result.get("ended_early"),
                **({"unevaluable_steps": result.get("unevaluable_steps", [])} if unit == "clips" else {}),
            })
            for row in result.get("evaluations", []):
                step = row["rl_steps"]
                if seed in outcomes.setdefault(step, {}):
                    raise ValueError(f"Duplicate evaluation at {path} and step {step}")
                outcomes[step][seed] = row
        for step in sorted(checkpoints | outcomes.keys()):
            observed = list(outcomes.get(step, {}).values())
            for key in metrics:
                scale = 1 if key == "mean_achievements" else 100
                values = [scale * row[key] for row in observed if key in row]
                aggregate.append({
                    "condition": condition, field: frames, "rl_steps": step,
                    "scheduled": step in checkpoints, "metric": key,
                    "mean": mean(values) if values else None,
                    "seed_sd": stdev(values) if len(values) > 1 else None,
                    "evaluated_seeds": len(values), "expected_seeds": len(seeds),
                    "episodes": sum(row["episodes"] for row in observed if key in row),
                })
    return aggregate, statuses


def export_figure(fig, path, fixture=False):
    from matplotlib import pyplot as plt

    if fixture:
        fig.suptitle("Development smoke test · scripted model responses", fontsize=10)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix("." + extension), dpi=300)
    plt.close(fig)


def heatmap(path, rows, metric, conditions, budgets, checkpoints, fixture=False, unit="frames"):
    import numpy as np
    from matplotlib import pyplot as plt

    field = budget_key({"budget_unit": unit})
    labels = CLIP_LABELS if unit == "clips" else LABELS
    entries = {(x["condition"], x[field], x["rl_steps"]): x for x in rows}
    fig, axes = plt.subplots(1, len(conditions), figsize=(max(5, 3.1 * len(conditions)), 3.6),
                             layout="constrained", squeeze=False, sharex=True, sharey=True)
    percent = metric != "mean_achievements"
    high = 100 if percent else max((r["mean"] for r in rows if r["mean"] is not None), default=1)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e5e5e5")
    for ax, condition in zip(axes[0], conditions, strict=True):
        matrix = np.full((len(budgets), len(checkpoints)), np.nan)
        for i, frames in enumerate(budgets):
            for j, steps in enumerate(checkpoints):
                row = entries.get((condition, frames, steps))
                if row and row["mean"] is not None:
                    matrix[i, j] = row["mean"]
                    if row["evaluated_seeds"] < row["expected_seeds"]:
                        ax.text(j, i, f'{row["evaluated_seeds"]}/{row["expected_seeds"]}',
                                ha="center", va="center", color="white", fontsize=8)
        image = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=max(1, high))
        ax.set_title(labels[condition])
        ax.set_xticks(range(len(checkpoints)), [f"{v:,}" for v in checkpoints], rotation=35, ha="right")
        ax.set_yticks(range(len(budgets)), [f"{v:,}" for v in budgets])
    fig.supxlabel("RL environment steps")
    fig.supylabel("Rulebook input clips" if unit == "clips" else "VLM input frames")
    fig.colorbar(image, ax=axes.ravel().tolist(), label={**METRICS, **GOAL_METRIC}[metric])
    export_figure(fig, path, fixture)


def line_plot(path, rows, metric, conditions, fixture=False, labels=LABELS):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    for condition, color, marker in zip(conditions, COLORS, MARKERS):
        track = sorted((r for r in rows if r["condition"] == condition), key=lambda r: r["rl_steps"])
        if not any(r["mean"] is not None for r in track):
            continue
        fixed = [r for r in track if r["scheduled"]]
        ax.plot([r["rl_steps"] for r in fixed],
                [float("nan") if r["mean"] is None else r["mean"] for r in fixed],
                color=color, label=labels[condition])
        for row in track:
            if row["mean"] is None:
                continue
            ax.errorbar(row["rl_steps"], row["mean"], yerr=row["seed_sd"],
                        fmt=marker if row["scheduled"] else "x", color=color, capsize=3,
                        markerfacecolor=color if row["evaluated_seeds"] == row["expected_seeds"] else "white")
    ax.set(xlabel="RL environment steps", ylabel={**METRICS, **GOAL_METRIC}[metric])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    export_figure(fig, path, fixture)


def tex_file(path, rows, labels=LABELS):
    lines = [r"\begin{tabular}{lrrrr}", r"\hline",
             r"Condition & RL steps & Mean & SD & Seeds \\", r"\hline"]
    for row in rows:
        rate = "--" if row["mean"] is None else f'{row["mean"]:.3f}'
        sd = "--" if row["seed_sd"] is None else f'{row["seed_sd"]:.3f}'
        counts = f'{row["evaluated_seeds"]}/{row["expected_seeds"]}'
        lines.append(f'{labels[row["condition"]]} & {row["rl_steps"]:,} & {rate} & {sd} & {counts}' + r" \\")
    path.write_text("\n".join([*lines, r"\hline", r"\end{tabular}", ""]))


def report_experiment(out, line_frames=None):
    import matplotlib
    matplotlib.use("Agg")

    cfg = read(out / "config.json")
    plan = read(out / "selection.json")
    rows, statuses = collect(out, cfg, plan)
    fixture = cfg.get("development_fixture", False)
    analysis = out / "analysis"
    analysis.mkdir(exist_ok=True)
    if fixture:
        (analysis / "DEVELOPMENT_ONLY.txt").write_text(
            "Model responses were scripted. These exports verify the pipeline only.\n"
        )
    csv_file(analysis / "metrics.csv", rows)
    csv_file(analysis / "seed_status.csv", statuses)
    field = budget_key(plan)
    unit = plan.get("budget_unit", "frames")
    labels = CLIP_LABELS if unit == "clips" else LABELS
    metrics = {**METRICS, **GOAL_METRIC} if unit == "clips" else METRICS
    groups = (("main", CLIP_LABELS),) if unit == "clips" else (("main", MAIN), ("matched", PAIRED))
    budgets = sorted({cell[field] for cell in plan["cells"]})
    checkpoints = cfg["training"]["checkpoints"]
    slices = line_frames or [budgets[-1]]
    if set(slices) - set(budgets):
        raise ValueError("Line-plot evidence budgets must be in the experiment configuration")
    for name, group in groups:
        conditions = [condition for condition in group if any(r["condition"] == condition for r in rows)]
        if not conditions:
            continue
        for metric in metrics:
            subset = [r for r in rows if r["condition"] in conditions and r["metric"] == metric]
            heat_rows = [r for r in subset if r["scheduled"]]
            key = analysis / f"{name}-{metric}-heatmap"
            heatmap(key, heat_rows, metric, conditions, budgets, checkpoints, fixture, unit)
            csv_file(key.with_suffix(".csv"), heat_rows)
            for budget in slices:
                current = [r for r in subset if r[field] == budget]
                key = analysis / f"{name}-{metric}-{unit}-{budget}"
                line_plot(key, current, metric, conditions, fixture, labels)
                csv_file(key.with_suffix(".csv"), current)
                tex_file(key.with_suffix(".tex"), current, labels)
