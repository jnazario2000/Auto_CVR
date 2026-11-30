"""Aggregates experiment runs across seeds and produces transparent tables, plots,
paired improvement deltas, and a self-contained `EXPERIMENT_REPORT.md` write-up.

OUTPUT LAYOUT CREATED BY `analyze_experiment(experiment_dir)`:
--------------------------------------------------------------
<out_dir>/
  EXPERIMENT_REPORT.md                  # Executive summary + all tables + chart links
  tables/
    per_run_metrics.csv                 # One row per (task, condition, seed) run
    per_iteration_trajectory.csv        # One row per iteration across all runs
    condition_summary.csv               # Mean / std aggregates per condition
    condition_summary.md                # Markdown table for reports/papers
    paired_improvement.json             # Exact seed-matched (with - without) deltas
    paired_improvement.md               # Markdown improvement table with verdicts
  plots/
    01_pass_rate_comparison.png         # Functional & full verification pass rates
    02_findings_comparison.png          # Remaining total / static / security findings
    03_iteration_trajectory.png         # Learning curves over iterations 1..budget
    04_efficiency_and_regressions.png   # Token breakdown + regression rate
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tabulate import tabulate

from experiments.conditions import CONDITIONS
from experiments.metrics import (
    IterationTrajectoryRow,
    RunMetrics,
    compute_paired_improvement,
    load_all_run_metrics,
    load_all_trajectories,
)


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """Compute (mean, sample_stdev), returning stdev=0.0 for single-seed runs."""
    if not values:
        return None, None
    if len(values) == 1:
        return round(values[0], 4), 0.0
    return round(mean(values), 4), round(stdev(values), 4)


def _fmt_mean_std(m: float | None, s: float | None, *, pct: bool = False, decimals: int = 2) -> str:
    if m is None:
        return "N/A"
    scale = 100.0 if pct else 1.0
    unit = "%" if pct else ""
    if s is None or s == 0.0:
        return f"{m * scale:.{decimals}f}{unit}"
    return f"{m * scale:.{decimals}f}{unit} ± {s * scale:.{decimals}f}{unit}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_by_condition(runs: list[RunMetrics]) -> list[dict[str, Any]]:
    """Aggregate per-run metrics across seeds for each (task_id, condition)."""
    grouped: dict[tuple[str, str], list[RunMetrics]] = defaultdict(list)
    for r in runs:
        grouped[(r.task_id, r.condition)].append(r)

    # Order conditions consistently: structured_report (with) first, baseline_raw (without) second
    cond_order = {"structured_report": 0, "baseline_raw": 1, "structured_no_graph": 2}
    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (k[0], cond_order.get(k[1], 99), k[1]),
    )

    rows: list[dict[str, Any]] = []
    for task_id, condition in ordered_keys:
        items = grouped[(task_id, condition)]
        label = (
            CONDITIONS[condition].display_name
            if condition in CONDITIONS
            else items[0].condition_label or condition
        )

        func_solve_m, func_solve_s = _mean_std([1.0 if i.functional_succeeded else 0.0 for i in items])
        full_solve_m, full_solve_s = _mean_std([1.0 if i.succeeded else 0.0 for i in items])
        pass_rate_m, pass_rate_s = _mean_std([i.test_pass_rate for i in items])
        prog_m, prog_s = _mean_std([i.final_progress_score for i in items])
        reg_m, reg_s = _mean_std([i.regression_rate for i in items])
        iters_m, iters_s = _mean_std([float(i.iterations_completed) for i in items])

        func_conv = [
            float(i.iterations_to_functional_convergence)
            for i in items
            if i.iterations_to_functional_convergence is not None
        ]
        full_conv = [
            float(i.iterations_to_convergence)
            for i in items
            if i.iterations_to_convergence is not None
        ]
        cov_vals = [
            float(i.final_coverage_percent)
            for i in items
            if i.final_coverage_percent is not None
        ]
        cov_m, cov_s = _mean_std(cov_vals)

        find_m, find_s = _mean_std([float(i.remaining_findings) for i in items])
        stat_m, _ = _mean_std([float(i.remaining_static_findings) for i in items])
        sec_m, _ = _mean_std([float(i.remaining_security_findings) for i in items])
        code_tok_m, _ = _mean_std([float(i.code_agent_tokens) for i in items])
        ref_tok_m, _ = _mean_std([float(i.refinement_agent_tokens) for i in items])
        tot_tok_m, tot_tok_s = _mean_std([float(i.total_tokens) for i in items])

        rows.append(
            {
                "task_id": task_id,
                "condition": condition,
                "condition_display": label,
                "n_runs": len(items),
                "functional_solve_rate_mean": func_solve_m,
                "functional_solve_rate_std": func_solve_s,
                "full_verification_solve_rate_mean": full_solve_m,
                "full_verification_solve_rate_std": full_solve_s,
                "test_pass_rate_mean": pass_rate_m,
                "test_pass_rate_std": pass_rate_s,
                "progress_score_mean": prog_m,
                "progress_score_std": prog_s,
                "coverage_percent_mean": cov_m,
                "coverage_percent_std": cov_s,
                "iterations_completed_mean": iters_m,
                "iterations_completed_std": iters_s,
                "iters_to_functional_conv_mean": round(mean(func_conv), 2) if func_conv else None,
                "iters_to_full_conv_mean": round(mean(full_conv), 2) if full_conv else None,
                "regression_rate_mean": reg_m,
                "regression_rate_std": reg_s,
                "remaining_findings_mean": find_m,
                "remaining_findings_std": find_s,
                "remaining_static_findings_mean": stat_m,
                "remaining_security_findings_mean": sec_m,
                "code_agent_tokens_mean": code_tok_m,
                "refinement_agent_tokens_mean": ref_tok_m,
                "total_tokens_mean": tot_tok_m,
                "total_tokens_std": tot_tok_s,
            }
        )
    return rows


def _build_display_summary_table(agg_rows: list[dict[str, Any]]) -> str:
    """Format a compact, readable GitHub-Markdown table suitable for write-ups."""
    compact: list[dict[str, Any]] = []
    for r in agg_rows:
        compact.append(
            {
                "Task": r["task_id"],
                "Condition": r["condition_display"],
                "N": r["n_runs"],
                "Func Pass Rate": _fmt_mean_std(
                    r["test_pass_rate_mean"], r["test_pass_rate_std"], pct=True, decimals=1
                ),
                "Full Verify Solve": _fmt_mean_std(
                    r["full_verification_solve_rate_mean"],
                    r["full_verification_solve_rate_std"],
                    pct=True,
                    decimals=1,
                ),
                "Coverage": _fmt_mean_std(
                    r["coverage_percent_mean"], r["coverage_percent_std"], pct=False, decimals=1
                )
                + ("%" if r["coverage_percent_mean"] is not None else ""),
                "Iters (Conv)": (
                    f"{r['iterations_completed_mean']:.1f} "
                    f"({r['iters_to_full_conv_mean'] if r['iters_to_full_conv_mean'] is not None else '-'})"
                ),
                "Regression Rate": _fmt_mean_std(
                    r["regression_rate_mean"], r["regression_rate_std"], pct=True, decimals=1
                ),
                "Remaining Findings (Stat/Sec)": (
                    f"{r['remaining_findings_mean']:.1f} "
                    f"({r['remaining_static_findings_mean']:.1f}/{r['remaining_security_findings_mean']:.1f})"
                ),
                "Mean Tokens": f"{r['total_tokens_mean']:.0f}",
            }
        )
    return tabulate(compact, headers="keys", tablefmt="github")


def _build_paired_improvement_markdown(paired: dict[str, Any]) -> str:
    """Format exact paired improvement deltas (`with_verification - without_verification`)."""
    if paired.get("paired_count", 0) == 0:
        return (
            "_No seed-matched pairs found between "
            f"`{paired['treatment_condition']}` and `{paired['baseline_condition']}`._\n"
        )

    s = paired["summary"]

    def _verdict(delta: float | None, *, higher_is_better: bool) -> str:
        if delta is None:
            return "N/A"
        if abs(delta) < 1e-6:
            return "No change"
        good = (delta > 0) if higher_is_better else (delta < 0)
        return "Improved" if good else "Regressed"

    rows = [
        {
            "Metric": "Functional Test Pass Rate",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_test_pass_rate'] * 100:+.1f} pp",
            "Goal": "Higher is better",
            "Outcome": _verdict(s["mean_delta_test_pass_rate"], higher_is_better=True),
        },
        {
            "Metric": "Functional Task Solve Rate",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_functional_solve_rate'] * 100:+.1f} pp",
            "Goal": "Higher is better",
            "Outcome": _verdict(s["mean_delta_functional_solve_rate"], higher_is_better=True),
        },
        {
            "Metric": "Full Verification Solve Rate (All 4 Stages)",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_full_verification_solve_rate'] * 100:+.1f} pp",
            "Goal": "Higher is better",
            "Outcome": _verdict(
                s["mean_delta_full_verification_solve_rate"], higher_is_better=True
            ),
        },
        {
            "Metric": "Code Coverage",
            "Mean Paired Delta (With - Without)": (
                f"{s['mean_delta_coverage_percent']:+.2f} pp"
                if s["mean_delta_coverage_percent"] is not None
                else "N/A"
            ),
            "Goal": "Higher is better",
            "Outcome": _verdict(s["mean_delta_coverage_percent"], higher_is_better=True),
        },
        {
            "Metric": "Composite Progress Score",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_progress_score']:+.4f}",
            "Goal": "Higher is better",
            "Outcome": _verdict(s["mean_delta_progress_score"], higher_is_better=True),
        },
        {
            "Metric": "Remaining Total Findings",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_remaining_findings']:+.2f}",
            "Goal": "Lower is better",
            "Outcome": _verdict(s["mean_delta_remaining_findings"], higher_is_better=False),
        },
        {
            "Metric": "Remaining Static Findings (Ruff/mypy)",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_remaining_static_findings']:+.2f}",
            "Goal": "Lower is better",
            "Outcome": _verdict(
                s["mean_delta_remaining_static_findings"], higher_is_better=False
            ),
        },
        {
            "Metric": "Remaining Security Findings (Bandit)",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_remaining_security_findings']:+.2f}",
            "Goal": "Lower is better",
            "Outcome": _verdict(
                s["mean_delta_remaining_security_findings"], higher_is_better=False
            ),
        },
        {
            "Metric": "Regression Rate",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_regression_rate'] * 100:+.1f} pp",
            "Goal": "Lower is better",
            "Outcome": _verdict(s["mean_delta_regression_rate"], higher_is_better=False),
        },
        {
            "Metric": "Iterations Completed",
            "Mean Paired Delta (With - Without)": f"{s['mean_delta_iterations_completed']:+.2f}",
            "Goal": "Lower is faster",
            "Outcome": _verdict(s["mean_delta_iterations_completed"], higher_is_better=False),
        },
        {
            "Metric": "Total Token Cost",
            "Mean Paired Delta (With - Without)": (
                f"{s['mean_delta_total_tokens']:+.0f} tokens"
                + (
                    f" ({s['mean_token_overhead_ratio']:.2f}x)"
                    if s["mean_token_overhead_ratio"] is not None
                    else ""
                )
            ),
            "Goal": "Cost tradeoff",
            "Outcome": "Overhead" if s["mean_delta_total_tokens"] > 0 else "Savings",
        },
    ]
    return tabulate(rows, headers="keys", tablefmt="github") + "\n"


def generate_plots(
    agg_rows: list[dict[str, Any]],
    trajectories: list[IterationTrajectoryRow],
    plots_dir: Path,
) -> list[Path]:
    """Generate 4 publication-ready comparison charts saved as PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    if not agg_rows:
        return created

    labels = [r["condition_display"] for r in agg_rows]
    x = np.arange(len(labels))
    width = 0.34

    # ------------------------------------------------------------------
    # Plot 1: Functional Test Pass Rate vs. Full Verification Solve Rate
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    func_vals = [(r["test_pass_rate_mean"] or 0.0) * 100.0 for r in agg_rows]
    func_errs = [(r["test_pass_rate_std"] or 0.0) * 100.0 for r in agg_rows]
    full_vals = [(r["full_verification_solve_rate_mean"] or 0.0) * 100.0 for r in agg_rows]
    full_errs = [(r["full_verification_solve_rate_std"] or 0.0) * 100.0 for r in agg_rows]

    b1 = ax.bar(x - width / 2, func_vals, width, yerr=func_errs, capsize=4, label="Functional Test Pass Rate (%)", color="#2b6cb0")
    b2 = ax.bar(x + width / 2, full_vals, width, yerr=full_errs, capsize=4, label="Full 4-Stage Verification Pass Rate (%)", color="#2f855a")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_title("EduCollab Correctness & Verification Pass Rate: With vs. Without Pipeline")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p1 = plots_dir / "01_pass_rate_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # ------------------------------------------------------------------
    # Plot 2: Remaining Findings Breakdown (Total / Static / Security)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w3 = 0.25
    tot_f = [r["remaining_findings_mean"] or 0.0 for r in agg_rows]
    stat_f = [r["remaining_static_findings_mean"] or 0.0 for r in agg_rows]
    sec_f = [r["remaining_security_findings_mean"] or 0.0 for r in agg_rows]

    ax.bar(x - w3, tot_f, w3, label="Total Remaining Findings", color="#c53030")
    ax.bar(x, stat_f, w3, label="Static Findings (Ruff + mypy)", color="#dd6b20")
    ax.bar(x + w3, sec_f, w3, label="Security Findings (Bandit)", color="#805ad5")
    ax.set_ylabel("Mean Remaining Findings (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_title("Remaining Software Defects After Final Iteration")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p2 = plots_dir / "02_findings_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # ------------------------------------------------------------------
    # Plot 3: Per-Iteration Trajectory (Learning Curves Across Iterations)
    # ------------------------------------------------------------------
    if trajectories:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        by_cond_iter: dict[str, dict[int, list[IterationTrajectoryRow]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in trajectories:
            by_cond_iter[row.condition][row.iteration].append(row)

        palette = {
            "structured_report": "#2f855a",
            "baseline_raw": "#c53030",
            "structured_no_graph": "#2b6cb0",
        }
        for cond, iter_map in sorted(by_cond_iter.items()):
            iters = sorted(iter_map.keys())
            mean_pass = [mean(r.test_pass_rate * 100.0 for r in iter_map[it]) for it in iters]
            mean_prog = [mean(r.progress_score for r in iter_map[it]) for it in iters]
            disp = CONDITIONS[cond].display_name if cond in CONDITIONS else cond
            color = palette.get(cond, "#4a5568")

            ax1.plot(iters, mean_pass, marker="o", linewidth=2, label=disp, color=color)
            ax2.plot(iters, mean_prog, marker="s", linewidth=2, label=disp, color=color)

        ax1.set_title("Functional Test Pass Rate by Iteration")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Mean Pass Rate (%)")
        ax1.set_ylim(-5, 105)
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8)

        ax2.set_title("Composite Progress Score by Iteration")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Mean Progress Score [0..1]")
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8)

        fig.tight_layout()
        p3 = plots_dir / "03_iteration_trajectory.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        created.append(p3)

    # ------------------------------------------------------------------
    # Plot 4: Token Cost Breakdown (Code vs. Refinement) & Regression Rate
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    code_t = [r["code_agent_tokens_mean"] or 0.0 for r in agg_rows]
    ref_t = [r["refinement_agent_tokens_mean"] or 0.0 for r in agg_rows]
    reg_vals = [(r["regression_rate_mean"] or 0.0) * 100.0 for r in agg_rows]

    ax1.bar(x, code_t, width=0.5, label="Code Agent Tokens", color="#3182ce")
    ax1.bar(x, ref_t, width=0.5, bottom=code_t, label="Refinement Agent Tokens", color="#d69e2e")
    ax1.set_title("Mean Token Cost Breakdown")
    ax1.set_ylabel("Tokens per Run")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12, ha="right", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2.bar(x, reg_vals, width=0.5, color="#e53e3e")
    ax2.set_title("Mean Regression Rate Across Transitions")
    ax2.set_ylabel("Regression Rate (%) — Lower is Better")
    ax2.set_ylim(0, max(100.0, max(reg_vals, default=0.0) + 15.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=12, ha="right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    p4 = plots_dir / "04_efficiency_and_regressions.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4)

    return created


def analyze_experiment(
    experiment_dir: Path,
    *,
    out_dir: Path | None = None,
    treatment_condition: str = "structured_report",
    baseline_condition: str = "baseline_raw",
) -> Path:
    """Run full statistical aggregation, table/plot generation, and report writing.

    Returns the path to the generated `EXPERIMENT_REPORT.md`.
    """
    exp_dir = experiment_dir.resolve()
    target_out = out_dir.resolve() if out_dir is not None else exp_dir
    tables_dir = target_out / "tables"
    plots_dir = target_out / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    runs = load_all_run_metrics(exp_dir)
    trajectories = load_all_trajectories(exp_dir)
    agg_rows = aggregate_by_condition(runs)
    paired = compute_paired_improvement(
        runs,
        treatment_condition=treatment_condition,
        baseline_condition=baseline_condition,
    )

    # 1. Write flat CSV & JSON tables for full auditability
    _write_csv(tables_dir / "per_run_metrics.csv", [r.to_dict() for r in runs])
    _write_csv(
        tables_dir / "per_iteration_trajectory.csv",
        [t.to_dict() for t in trajectories],
    )
    _write_csv(tables_dir / "condition_summary.csv", agg_rows)
    (tables_dir / "paired_improvement.json").write_text(
        json.dumps(paired, indent=2), encoding="utf-8"
    )

    summary_md = _build_display_summary_table(agg_rows) if agg_rows else "_No completed runs._"
    paired_md = _build_paired_improvement_markdown(paired)
    (tables_dir / "condition_summary.md").write_text(summary_md + "\n", encoding="utf-8")
    (tables_dir / "paired_improvement.md").write_text(paired_md, encoding="utf-8")

    # 2. Generate publication-ready plots
    plot_paths = generate_plots(agg_rows, trajectories, plots_dir)

    # 3. Compose transparent executive `EXPERIMENT_REPORT.md`
    manifest_meta: dict[str, Any] = {}
    manifest_file = exp_dir / "experiment_manifest.json"
    if manifest_file.exists():
        try:
            manifest_meta = json.loads(manifest_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest_meta = {}

    per_run_rows = [
        {
            "Run ID": r.run_id,
            "Task": r.task_id,
            "Condition": r.condition_label,
            "Seed": r.seed,
            "Stop Reason": r.stop_reason,
            "Tests": f"{r.tests_passed}/{r.tests_total}",
            "Full Pass": "YES" if r.succeeded else "NO",
            "Cov%": f"{r.final_coverage_percent:.1f}" if r.final_coverage_percent is not None else "N/A",
            "Findings (S/Sec)": f"{r.remaining_findings} ({r.remaining_static_findings}/{r.remaining_security_findings})",
            "Iters": r.iterations_completed,
            "Regressions": r.regression_count,
            "Tokens": r.total_tokens,
            "Git Branch": r.git_branch,
        }
        for r in runs
    ]
    per_run_md = (
        tabulate(per_run_rows, headers="keys", tablefmt="github")
        if per_run_rows
        else "_No runs recorded._"
    )

    report_lines = [
        f"# Experiment Report: {manifest_meta.get('experiment_id', exp_dir.name)}",
        "",
        f"- **Generated At (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Experiment Directory**: `{exp_dir}`",
        f"- **Total Completed Runs**: `{len(runs)}`",
        f"- **Paired Seed Comparisons (`{treatment_condition}` vs `{baseline_condition}`)**: `{paired['paired_count']}`",
        "",
        "## 1. Experimental Design & Fairness Controls",
        "- **Treatment (`structured_report` / `with_verification`)**: "
        + CONDITIONS["structured_report"].description,
        "- **Baseline (`baseline_raw` / `without_verification`)**: "
        + CONDITIONS["baseline_raw"].description,
        "- **Controlled Invariants**: Both conditions share the exact same EduCollab task specification, functional test suite, Docker sandbox limits, LLM provider/model/temperature, iteration budget, and random seeds. All static and security checks are executed post-hoc on both conditions for apples-to-apples defect measurement, while remaining strictly hidden from the baseline agent.",
        "",
        "## 2. Condition Summary (Aggregated Across Seeds)",
        summary_md,
        "",
        "## 3. Paired Improvement Analysis (With Verification Pipeline − Without Verification Pipeline)",
        paired_md.strip(),
        "",
        "## 4. Per-Run Audit Table",
        per_run_md,
        "",
        "## 5. Generated Figures",
    ]
    for p in plot_paths:
        rel_p = p.relative_to(target_out).as_posix()
        report_lines.append(f"- ![{p.stem}]({rel_p})")

    report_lines.extend(
        [
            "",
            "## 6. Transparency & Audit Artifacts",
            "- `experiment_config.yaml`: Frozen snapshot of all hyperparameters from `config.yaml`.",
            "- `experiment_manifest.json`: Complete run order, Git branches, and execution status.",
            "- `runs/<task>/<condition_seed>/llm_calls.jsonl`: Every prompt, response, token count, and latency.",
            "- `runs/<task>/<condition_seed>/iterations/iter_XX/feedback_sent_to_code_agent.txt`: Exact feedback string sent to the code agent on each iteration.",
            "- `tables/*.csv`: Machine-readable per-run, per-iteration, and summary CSVs.",
        ]
    )

    report_path = target_out / "EXPERIMENT_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate experiment metrics and produce transparent tables, plots, and EXPERIMENT_REPORT.md."
    )
    parser.add_argument(
        "--experiment-dir",
        default="results",
        help="Path to a specific results/experiments/<exp_id> folder (or results/ root).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory for tables/plots/report (defaults to --experiment-dir).",
    )
    parser.add_argument(
        "--treatment",
        default="structured_report",
        help="Treatment condition canonical name (default: structured_report).",
    )
    parser.add_argument(
        "--baseline",
        default="baseline_raw",
        help="Baseline condition canonical name (default: baseline_raw).",
    )
    args = parser.parse_args(argv)

    exp_dir = Path(args.experiment_dir)
    out_dir = Path(args.out_dir) if args.out_dir else None
    report_path = analyze_experiment(
        exp_dir,
        out_dir=out_dir,
        treatment_condition=args.treatment,
        baseline_condition=args.baseline,
    )
    print(f"Analysis complete! Report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
