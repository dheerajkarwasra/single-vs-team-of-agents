"""Summary tables and Excel exports. Raw evidence remains in JSONL."""

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def summarize(results):
    """Quick per-setup table: pass/fail and token use."""
    return results.groupby("setup", sort=False).agg(
        tasks=("passed", "size"),
        passed=("passed", "sum"),
        pass_pct=("passed", lambda s: 100.0 * s.mean()),
        mean_tokens=("tokens", "mean"),
        mean_planner_tokens=("planner_tokens", "mean"),
        mean_coder_tokens=("coder_tokens", "mean"),
    ).reset_index().round(2)


def save_excel(path, tables):
    """Write each table to its own sheet, stripping characters Excel cannot store."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in tables.items():
            clean = table.copy()
            for column in clean.select_dtypes(include=["object", "string"]):
                clean[column] = clean[column].str.replace(ILLEGAL_CHARACTERS_RE, "", regex=True)
            clean.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.sheets.values():
            for row in sheet:
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"


SETUP_TITLES = {"A": "A · solo direct", "B": "B · plan + code", "C": "C · planner → coder"}
CHARTS = {
    "pass_fail": "Pass vs. fail",
    "token_usage": "Token usage (input + output)",
    "token_usage_by_role": "Token usage by role",
    "accuracy_vs_tokens": "Accuracy vs. token cost",
    "failures_by_error": "Failure rate by error type",
    "speed": "Speed",
}


def _summary_table(summary):
    return pd.DataFrame({
        "Passed": [f"{r.passed}/{r.attempts}" for r in summary.itertuples()],
        "Pass rate": [f"{r.pass_pct:.1f}% ± {r.pass_pct_seed_sd:.1f}" for r in summary.itertuples()],
        "Tokens / task": summary["mean_tokens"].map("{:,.0f}".format).to_numpy(),
        "Planner tokens": summary["mean_planner_tokens"].map("{:,.0f}".format).to_numpy(),
        "Coder tokens": summary["mean_coder_tokens"].map("{:,.0f}".format).to_numpy(),
        "Seconds / task": summary["mean_runtime_seconds"].map("{:.1f}".format).to_numpy(),
    }, index=pd.Index(summary["setup"].map(SETUP_TITLES), name="Setup"))


def _comparison_table(comparisons):
    def p_value(p):
        return f"{p:.3f}" + (" *" if p < 0.05 else "")

    return pd.DataFrame({
        "Extra passes": comparisons["delta_passes"].map("{:+d}".format).to_numpy(),
        "Difference": comparisons["delta_pp"].map("{:+.1f} pp".format).to_numpy(),
        "95% CI": [f"[{r.ci_low_pp:+.1f}, {r.ci_high_pp:+.1f}]" for r in comparisons.itertuples()],
        "Only first passed": comparisons["left_only_passes"].to_numpy(),
        "Only second passed": comparisons["right_only_passes"].to_numpy(),
        "McNemar p": comparisons["mcnemar_p"].map(p_value).to_numpy(),
        "Token ratio": comparisons["token_ratio"].map("{:.2f}×".format).to_numpy(),
        "Tokens / extra pass": comparisons["tokens_per_extra_pass"]
                               .map(lambda v: "–" if pd.isna(v) else f"{v:,.0f}").to_numpy(),
    }, index=pd.Index(comparisons["comparison"], name="Comparison"))


def _error_table(error_breakdown, summary):
    counts = error_breakdown.pivot(index="error_type", columns="setup", values="count")
    counts = counts.reindex(columns=summary["setup"]).fillna(0).astype(int)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    counts.loc["Total failures"] = counts.sum()
    attempts = summary.set_index("setup")["attempts"]
    table = counts.apply(lambda col: [f"{n} ({100 * n / attempts[col.name]:.0f}%)" if n else "–" for n in col])
    table.columns = [SETUP_TITLES[s] for s in table.columns]
    table.index.name = "Error type"
    return table


def _seed_table(by_seed):
    table = by_seed.assign(cell=[f"{r.passed}/{r.attempts} ({r.pass_pct:.0f}%)" for r in by_seed.itertuples()])
    table = table.pivot(index="setup", columns="seed", values="cell")
    table.index = pd.Index(table.index.map(SETUP_TITLES), name="Setup")
    table.columns = [f"Seed {s}" for s in table.columns]
    return table


def _odd_case_html(task_id, runs):
    """One task: a setup x seed pass/fail grid, then each run's plan and code in collapsible blocks."""
    import html

    seeds = sorted(runs["seed"].unique())
    header = "".join(f"<th style='padding:4px 12px'>Seed {s}</th>" for s in seeds)
    body = ""
    for setup, group in runs.groupby("setup"):
        cells = ""
        for seed in seeds:
            run = group[group["seed"] == seed].iloc[0]
            mark = "✅ pass" if run.passed else f"❌ {html.escape(run.error_type)}"
            cells += f"<td style='padding:4px 12px'>{mark}</td>"
        body += f"<tr><th style='text-align:left;padding:4px 12px'>{SETUP_TITLES[setup]}</th>{cells}</tr>"
    blocks = ""
    for run in runs.sort_values(["setup", "seed"]).itertuples():
        status = "PASS" if run.passed else f"FAIL · {run.error}"
        plan = (f"<b>Plan</b><pre style='white-space:pre-wrap'>{html.escape(run.plan)}</pre>"
                if run.plan else "")
        blocks += (f"<details><summary>{SETUP_TITLES[run.setup]} · seed {run.seed} · "
                   f"{html.escape(status)}</summary>{plan}"
                   f"<b>Code</b><pre>{html.escape(run.code)}</pre></details>")
    return (f"<h4>Task {task_id}</h4><table><tr><th></th>{header}</tr>{body}</table>"
            f"<p style='margin:8px 0 4px'>Plans and code (click to expand):</p>{blocks}")


def show_report(analysis, artifacts):
    """Display the Week 4 results in the notebook: tables, charts and the odd cases."""
    from IPython.display import HTML, Image, Markdown, display

    summary = analysis["summary"]
    meta = analysis["metadata"]
    display(Markdown(
        f"## Results\n{meta['model']} on {len(meta['task_ids'])} MBPP tasks × {len(meta['seeds'])} seeds "
        f"({len(analysis['results'])} runs, {meta['gpu']}, temperature {meta['temperature']})."))

    display(Markdown("### 1. Summary per setup\nPass rate ± standard deviation across seeds; "
                     "token and time figures are means per task."))
    display(_summary_table(summary))

    display(Markdown("### 2. Paired comparisons\nSame tasks and seeds. 95% CI from a task bootstrap; "
                     "\\* marks McNemar p < 0.05."))
    display(_comparison_table(analysis["comparisons"]))

    display(Markdown("### 3. Failures by error type\nCount (% of the setup's attempts)."))
    display(_error_table(analysis["error_breakdown"], summary))

    display(Markdown("### 4. Passes per seed"))
    display(_seed_table(analysis["by_seed"]))

    display(Markdown("### 5. Charts"))
    for name, title in CHARTS.items():
        display(Markdown(f"**{title}**"))
        display(Image(filename=str(artifacts[name])))

    overview = analysis["odd_cases"]
    display(Markdown("### 6. Odd cases\nTasks where the setups disagreed on the same seed, most often first."))
    odd = overview.rename(columns={"task_id": "Task", "A_passes": "A passes", "B_passes": "B passes",
                                   "C_passes": "C passes", "seeds_disagreed": "Seeds disagreed"})
    display(odd.set_index("Task"))
    details = analysis["odd_case_details"]
    for task_id in details["task_id"].unique():
        display(HTML(_odd_case_html(task_id, details[details["task_id"] == task_id])))
