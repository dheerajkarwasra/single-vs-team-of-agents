"""Analyze the paired MBPP runs: tables, paired statistics, six plots and the odd cases."""

import math
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .reporting import save_excel
from .runner import classify_error, read_log

SETUP_NAMES = ["A", "B", "C"]
SETUP_LABELS = {"A": "A\nsolo direct", "B": "B\nplan + code", "C": "C\nplanner → coder"}

# One meaning per color across every chart:
#   setups (points, lines) - blue / orange / aqua
#   roles (planner, coder) - violet / yellow
#   error types            - red / green / magenta, gray for the rest
#   two-part splits        - dark and light neutral (pass/fail, output/input)
SETUP_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
PLANNER_COLOR = "#6250d6"
CODER_COLOR = "#eda100"
ERROR_COLORS = {
    "AssertionError": "#e34948",
    "TypeError": "#008300",
    "NameError": "#e87ba4",
    "Other": "#8a939b",
}
DARK_NEUTRAL = "#3d4752"   # pass / output tokens
LIGHT_NEUTRAL = "#b8bec4"  # fail / input tokens
CHART_SIZE = (6.4, 3.8)    # every PNG is 1152 x 684 px at 180 dpi
INK = "#2b2f33"
MUTED = "#6b7178"
SURFACE = "#ffffff"


def _exact_mcnemar_p(wins, losses):
    """Exact two-sided McNemar test p-value from paired discordant counts."""
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def _normalize_row(row):
    """Keep the fields the analysis uses; fill role tokens for logs that lack them."""
    calls = row.get("calls") or []
    passed = bool(row["passed"])
    return {
        "setup": row["setup"],
        "task_id": row["task_id"],
        "seed": row["seed"],
        "passed": passed,
        "error_type": row.get("error_type") or classify_error(passed, row.get("error", "")),
        "error": row.get("error", ""),
        "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"],
        "tokens": row["tokens"],
        "planner_tokens": row.get("planner_tokens",
                                  sum(c["tokens"] for c in calls if c.get("role") == "planner")),
        "coder_tokens": row.get("coder_tokens",
                                sum(c["tokens"] for c in calls if c.get("role") == "coder")),
        "runtime_seconds": row.get("runtime_seconds"),
        "plan": row.get("plan", ""),
        "code": row.get("code", ""),
    }


def _paired_comparisons(results, summary):
    """B vs A, C vs A, C vs B: pass difference, task-bootstrap 95% CI, exact McNemar p, token cost."""
    paired = results.pivot(index=["task_id", "seed"], columns="setup", values="passed").dropna().astype(int)
    by_task = paired.groupby("task_id").sum()
    n_tasks = len(by_task)
    n_seeds = max(1, len(paired) // max(1, n_tasks))
    samples = np.random.default_rng(42).integers(0, n_tasks, (10_000, n_tasks))
    rows = []
    for left, right in [("B", "A"), ("C", "A"), ("C", "B")]:
        if left not in paired or right not in paired:
            continue
        difference = by_task[left] - by_task[right]
        delta_passes = int(difference.sum())
        low, high = np.quantile(difference.to_numpy()[samples].mean(axis=1) * 100.0 / n_seeds, [0.025, 0.975])
        wins = int((paired[left] > paired[right]).sum())
        losses = int((paired[right] > paired[left]).sum())
        delta_tokens = float(summary.at[left, "tokens"] - summary.at[right, "tokens"])
        rows.append({
            "comparison": f"{left} vs {right}",
            "delta_passes": delta_passes,
            "delta_pp": 100.0 * delta_passes / len(paired),
            "ci_low_pp": float(low),
            "ci_high_pp": float(high),
            "left_only_passes": wins,
            "right_only_passes": losses,
            "mcnemar_p": _exact_mcnemar_p(wins, losses),
            "token_ratio": float(summary.at[left, "tokens"] / summary.at[right, "tokens"]),
            "tokens_per_extra_pass": (delta_tokens / delta_passes) if delta_passes > 0 else None,
        })
    return pd.DataFrame(rows)


def _odd_cases(results, top_n=3):
    """Tasks where the setups disagreed most often on the same seed, plus their plans and code."""
    paired = results.pivot(index=["task_id", "seed"], columns="setup", values="passed").dropna().astype(int)
    disagreed = (paired.max(axis=1) != paired.min(axis=1)).groupby("task_id").sum()
    passes = paired.groupby("task_id").sum().add_suffix("_passes")
    passes.columns.name = None
    overview = passes.assign(seeds_disagreed=disagreed)
    overview = overview[overview["seeds_disagreed"] > 0].sort_values("seeds_disagreed", ascending=False, kind="stable")
    rank = {task_id: i for i, task_id in enumerate(overview.head(top_n).index)}
    details = (results[results["task_id"].isin(rank)]
               .loc[:, ["task_id", "seed", "setup", "passed", "error_type", "error", "plan", "code"]]
               .assign(_rank=lambda d: d["task_id"].map(rank))
               .sort_values(["_rank", "seed", "setup"]).drop(columns="_rank").reset_index(drop=True))
    return overview.reset_index(), details


def analyze(log_path, *, require_full=True):
    """Read runs.jsonl and return the result, summary, per-seed, error, comparison and odd-case tables."""
    metadata, raw_rows = read_log(log_path)
    tasks = metadata.get("task_ids") or sorted({row["task_id"] for row in raw_rows})
    seeds = metadata.get("seeds") or sorted({row["seed"] for row in raw_rows})
    if require_full:
        expected = set(product(SETUP_NAMES, tasks, seeds))
        actual = {(row["setup"], row["task_id"], row["seed"]) for row in raw_rows}
        if len(set(tasks)) != 20 or len(set(seeds)) != 3:
            raise ValueError("The study requires 20 distinct task IDs and three distinct seeds.")
        if actual != expected or len(raw_rows) != len(expected):
            raise ValueError(f"Expected 180 unique results. Missing {len(expected - actual)}, "
                             f"unexpected {len(actual - expected)}, duplicate {len(raw_rows) - len(actual)}.")

    results = pd.DataFrame([_normalize_row(row) for row in raw_rows])
    setups = [s for s in SETUP_NAMES if s in set(results["setup"])]
    results["failed"] = ~results["passed"]

    summary = results.groupby("setup").agg(
        attempts=("passed", "size"),
        passed=("passed", "sum"),
        failed=("failed", "sum"),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        tokens=("tokens", "sum"),
        planner_tokens=("planner_tokens", "sum"),
        coder_tokens=("coder_tokens", "sum"),
        mean_tokens=("tokens", "mean"),
        mean_input_tokens=("input_tokens", "mean"),
        mean_output_tokens=("output_tokens", "mean"),
        mean_planner_tokens=("planner_tokens", "mean"),
        mean_coder_tokens=("coder_tokens", "mean"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
    ).reindex(setups)
    summary["pass_pct"] = 100.0 * summary["passed"] / summary["attempts"]
    summary["fail_pct"] = 100.0 * summary["failed"] / summary["attempts"]

    by_seed = results.groupby(["setup", "seed"], as_index=False).agg(
        attempts=("passed", "size"),
        passed=("passed", "sum"),
        mean_tokens=("tokens", "mean"),
    )
    by_seed["pass_pct"] = 100.0 * by_seed["passed"] / by_seed["attempts"]
    summary["pass_pct_seed_sd"] = by_seed.groupby("setup")["pass_pct"].std().reindex(setups).fillna(0.0)

    failures = results[results["failed"]]
    error_breakdown = (failures.groupby(["setup", "error_type"]).size().rename("count").reset_index())
    error_breakdown["pct_of_attempts"] = (100.0 * error_breakdown["count"]
                                         / error_breakdown["setup"].map(summary["attempts"]))

    comparisons = _paired_comparisons(results, summary)
    odd_cases, odd_case_details = _odd_cases(results)
    return {
        "metadata": metadata,
        "results": results.sort_values(["setup", "seed", "task_id"]).reset_index(drop=True),
        "summary": summary.reset_index(),
        "by_seed": by_seed,
        "error_breakdown": error_breakdown,
        "comparisons": comparisons,
        "odd_cases": odd_cases,
        "odd_case_details": odd_case_details,
    }


def _new_chart(title):
    fig, ax = plt.subplots(figsize=CHART_SIZE, layout="constrained")
    ax.set_title(title, fontsize=11, loc="left", color=INK, pad=24)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c9ccd0")
    ax.tick_params(axis="y", length=0, labelcolor=MUTED, labelsize=8)
    ax.tick_params(axis="x", length=0, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color="#eceef0", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _legend_row(ax):
    """Legend as one row directly under the title, the same place on every chart."""
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=len(ax.get_legend_handles_labels()[0]), borderaxespad=0.2, handlelength=1.2,
              columnspacing=1.2)


def _save(fig, folder, name):
    path = Path(folder) / name
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def _stacked(ax, labels, parts, total_fmt):
    """Stacked bars from [(label, values, color), ...] with the total written above each bar."""
    bottom = np.zeros(len(labels))
    for name, values, color in parts:
        ax.bar(labels, values, bottom=bottom, width=0.5, color=color, edgecolor=SURFACE, linewidth=2, label=name)
        bottom = bottom + values
    for idx, total in enumerate(bottom):
        ax.text(idx, total, total_fmt(total), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, max(1, bottom.max() * 1.15))
    _legend_row(ax)


def plot_pass_fail(folder, summary):
    labels = [SETUP_LABELS[s] for s in summary["setup"]]
    fig, ax = _new_chart("Pass vs. fail (% of attempts)")
    ax.bar(labels, summary["pass_pct"], width=0.5, color=DARK_NEUTRAL, edgecolor=SURFACE, linewidth=2, label="Pass")
    ax.bar(labels, summary["fail_pct"], bottom=summary["pass_pct"], width=0.5, color=LIGHT_NEUTRAL,
           edgecolor=SURFACE, linewidth=2, label="Fail")
    for idx, row in enumerate(summary.itertuples()):
        ax.text(idx, row.pass_pct / 2, f"{row.pass_pct:.0f}%\n({row.passed}/{row.attempts})",
                ha="center", va="center", fontsize=9, color=SURFACE)
    ax.set_ylim(0, 100)
    _legend_row(ax)
    return _save(fig, folder, "pass_fail.png")


def plot_token_usage(folder, summary):
    labels = [SETUP_LABELS[s] for s in summary["setup"]]
    fig, ax = _new_chart("Token usage per task (input + output)")
    _stacked(ax, labels, [("Input (prompt)", summary["mean_input_tokens"].to_numpy(), LIGHT_NEUTRAL),
                          ("Output (generated)", summary["mean_output_tokens"].to_numpy(), DARK_NEUTRAL)],
             lambda v: f"{v:,.0f}")
    return _save(fig, folder, "token_usage.png")


def plot_token_usage_by_role(folder, summary):
    labels = [SETUP_LABELS[s] for s in summary["setup"]]
    fig, ax = _new_chart("Token usage per task by role")
    _stacked(ax, labels, [("Planner call", summary["mean_planner_tokens"].to_numpy(), PLANNER_COLOR),
                          ("Coder call", summary["mean_coder_tokens"].to_numpy(), CODER_COLOR)],
             lambda v: f"{v:,.0f}")
    return _save(fig, folder, "token_usage_by_role.png")


def plot_accuracy_vs_tokens(folder, summary):
    fig, ax = _new_chart("Accuracy vs. token cost")
    ax.grid(axis="x", color="#eceef0", linewidth=0.8)
    middle = summary["pass_pct"].median()
    for row in summary.itertuples():
        ax.scatter([row.mean_tokens], [row.pass_pct], s=80, color=SETUP_COLORS[row.setup],
                   edgecolor=SURFACE, linewidth=2, zorder=3, label=SETUP_LABELS[row.setup].replace("\n", ": "))
        above = row.pass_pct > middle
        ax.annotate(f"{row.setup}: {row.pass_pct:.0f}%, {row.mean_tokens:,.0f} tok",
                    (row.mean_tokens, row.pass_pct), textcoords="offset points",
                    xytext=(8, 7 if above else -9), va="bottom" if above else "top", fontsize=9, color=INK)
    ax.set_xlim(0, summary["mean_tokens"].max() * 1.45)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Mean tokens per task", fontsize=9, color=MUTED)
    ax.set_ylabel("Pass rate (%)", fontsize=9, color=MUTED)
    _legend_row(ax)
    return _save(fig, folder, "accuracy_vs_tokens.png")


def plot_failures_by_error(folder, summary, error_breakdown):
    labels = [SETUP_LABELS[s] for s in summary["setup"]]
    grouped = error_breakdown.assign(
        error_type=error_breakdown["error_type"].where(error_breakdown["error_type"].isin(ERROR_COLORS), "Other"))
    pivot = (grouped.groupby(["setup", "error_type"])["pct_of_attempts"].sum().unstack(fill_value=0.0)
             .reindex(index=summary["setup"], columns=list(ERROR_COLORS), fill_value=0.0))
    pivot = pivot.loc[:, pivot.sum() > 0]
    fig, ax = _new_chart("Failure rate by error type (% of attempts)")
    _stacked(ax, labels, [(name, pivot[name].to_numpy(), ERROR_COLORS[name]) for name in pivot.columns],
             lambda v: f"{v:.0f}%")
    return _save(fig, folder, "failures_by_error.png")


def plot_speed(folder, results):
    """Cumulative runtime over the 20 tasks (mean of the seeds), one line per setup."""
    per_task = results.groupby(["setup", "task_id"])["runtime_seconds"].mean().unstack("setup")
    cumulative = per_task.cumsum()
    steps = np.arange(1, len(cumulative) + 1)
    fig, ax = _new_chart("Speed: cumulative runtime over the 20 tasks")
    ax.grid(axis="x", color="#eceef0", linewidth=0.8)
    for setup in [s for s in SETUP_NAMES if s in cumulative]:
        values = cumulative[setup].to_numpy()
        ax.plot(steps, values, color=SETUP_COLORS[setup], linewidth=2, marker="o", markersize=4,
                markeredgecolor=SURFACE, label=SETUP_LABELS[setup].replace("\n", ": "))
        ax.annotate(f"{setup}: {values[-1]:.0f}s ({values[-1] / len(values):.1f}s/task)",
                    (steps[-1], values[-1]), textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=9, color=INK)
    ax.set_xlim(0.5, len(steps) + 6.5)
    ax.set_xticks(steps[::2] if len(steps) > 10 else steps)
    ax.set_ylim(0, None)
    ax.set_xlabel("Tasks completed (task_id order; the total does not depend on order)", fontsize=9, color=MUTED)
    ax.set_ylabel("Seconds (mean over seeds)", fontsize=9, color=MUTED)
    _legend_row(ax)
    return _save(fig, folder, "speed.png")


def export_analysis(folder, analysis):
    """Write results.xlsx and the six plots into folder; return their paths."""
    folder = Path(folder)
    summary = analysis["summary"]
    excel_path = folder / "results.xlsx"
    save_excel(excel_path, {
        "Summary": summary.round(2),
        "Paired comparisons": analysis["comparisons"].round(4),
        "Error breakdown": analysis["error_breakdown"].round(2),
        "By seed": analysis["by_seed"].round(2),
        "Odd cases": analysis["odd_cases"],
        "Odd case details": analysis["odd_case_details"],
        "All results": analysis["results"],
    })
    return {
        "excel": excel_path,
        "pass_fail": plot_pass_fail(folder, summary),
        "token_usage": plot_token_usage(folder, summary),
        "token_usage_by_role": plot_token_usage_by_role(folder, summary),
        "accuracy_vs_tokens": plot_accuracy_vs_tokens(folder, summary),
        "failures_by_error": plot_failures_by_error(folder, summary, analysis["error_breakdown"]),
        "speed": plot_speed(folder, analysis["results"]),
    }
