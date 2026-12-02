"""Compiles verifier outputs, knowledge graph localization, and iteration diffs
into a ranked, structured IterationReport (JSON and Markdown).
"""

from __future__ import annotations

import re

from harness.config import ReportConfig
from harness.report.diff import compute_report_diff
from harness.report.schema import (
    Finding,
    GraphSummary,
    IterationReport,
    SuspectRegion,
    VerificationResult,
)


def compute_progress_score(verification: VerificationResult) -> float:
    """Deterministic progress scalar in [0.0, 1.0] used for plateau detection.

    Weights:
      - Syntax stage pass:        0.15
      - Functional test pass rate: 0.65
      - Static stage quality:     0.10
      - Security stage quality:   0.10
    """
    syntax = verification.stage_by_name("syntax")
    static = verification.stage_by_name("static")
    security = verification.stage_by_name("security")

    score = 0.0
    if syntax and syntax.passed:
        score += 0.15

    if verification.tests_total > 0:
        score += 0.65 * (verification.tests_passed / verification.tests_total)
    elif syntax and syntax.passed:
        tests_stage = verification.stage_by_name("tests")
        if tests_stage and tests_stage.passed:
            score += 0.65

    if static and not static.skipped:
        if static.passed:
            score += 0.10
        else:
            err_n = len([f for f in static.findings if f.severity in ("error", "high", "critical")])
            score += 0.10 / (1.0 + err_n)

    if security and not security.skipped:
        if security.passed:
            score += 0.10
        else:
            sec_n = len(security.findings)
            score += 0.10 / (1.0 + sec_n)

    return round(min(1.0, max(0.0, score)), 4)


def _rank_findings(
    findings: list[Finding],
    suspects: list[SuspectRegion],
) -> list[Finding]:
    """Rank findings by category priority, severity, and graph suspicion score."""
    file_score: dict[str, float] = {}
    for s in suspects:
        file_score[s.file] = max(file_score.get(s.file, 0.0), s.score)

    cat_priority = {"syntax": 4, "test": 3, "security": 2, "static": 1}

    return sorted(
        findings,
        key=lambda f: (
            -cat_priority.get(f.category, 0),
            -f.severity_weight(),
            -file_score.get(f.file, 0.0),
            f.file,
            f.line or 0,
            f.rule,
        ),
    )


def generate_report(
    *,
    task_id: str,
    run_id: str,
    condition: str,
    seed: int,
    iteration: int,
    verification: VerificationResult,
    graph_summary: GraphSummary,
    suspect_regions: list[SuspectRegion],
    previous_report: IterationReport | None = None,
    report_config: ReportConfig | None = None,
) -> IterationReport:
    """Build a complete IterationReport with ranked findings and iteration diff."""
    cfg = report_config or ReportConfig()
    ranked_findings = _rank_findings(verification.findings, suspect_regions)
    failing_tests = [
        t for t in verification.test_results if t.outcome not in ("passed", "skipped")
    ]
    progress_score = compute_progress_score(verification)

    report = IterationReport(
        task_id=task_id,
        run_id=run_id,
        condition=condition,
        seed=seed,
        iteration=iteration,
        overall_passed=verification.all_passed,
        progress_score=progress_score,
        stages=verification.stages,
        tests_total=verification.tests_total,
        tests_passed=verification.tests_passed,
        tests_failed=verification.tests_failed,
        coverage_percent=verification.coverage_percent,
        failing_tests=failing_tests,
        ranked_findings=ranked_findings,
        graph_summary=graph_summary,
        suspect_regions=suspect_regions,
    )
    if cfg.include_diff:
        report.diff = compute_report_diff(report, previous_report)
    return report


def render_report_markdown(
    report: IterationReport,
    *,
    max_findings: int = 30,
    include_graph: bool = True,
) -> str:
    """Render a concise, deterministic Markdown report for Git archival and refinement_agent."""
    lines: list[str] = [
        f"# Verification Report - Iteration {report.iteration:02d}",
        "",
        f"- **Task**: `{report.task_id}`",
        f"- **Run ID**: `{report.run_id}` | **Condition**: `{report.condition}` | **Seed**: `{report.seed}`",
        f"- **Overall Status**: {'PASS' if report.overall_passed else 'FAIL'}",
        f"- **Progress Score**: `{report.progress_score:.4f}`",
        f"- **Functional Tests**: `{report.tests_passed}/{report.tests_total}` passed (`{report.tests_failed}` failed)",
        f"- **Coverage**: `{f'{report.coverage_percent:.1f}%' if report.coverage_percent is not None else 'N/A'}`",
        f"- **Total Findings**: `{len(report.ranked_findings)}`",
        "",
        "## 1. Verification Stages",
    ]
    for stage in report.stages:
        status = "SKIPPED" if stage.skipped else ("PASS" if stage.passed else "FAIL")
        lines.append(
            f"- **{stage.name.upper()}** [{status}] ({stage.duration_sec:.2f}s): {stage.summary}"
        )

    if report.diff is not None:
        d = report.diff
        lines.extend(
            [
                "",
                f"## 2. Diff vs. Iteration {d.previous_iteration:02d}",
                f"- **Has Regressions**: `{d.has_regressions}` | **Progress Delta**: `{d.progress_delta:+.4f}`",
            ]
        )
        if d.coverage_delta is not None:
            lines.append(f"- **Coverage Delta**: `{d.coverage_delta:+.2f}%`")
        if d.newly_failing_tests:
            lines.append("- **REGRESSIONS (Newly Failing Tests)**:")
            for tid in d.newly_failing_tests:
                lines.append(f"  - `{tid}`")
        if d.newly_passing_tests:
            lines.append("- **Fixes (Newly Passing Tests)**:")
            for tid in d.newly_passing_tests:
                lines.append(f"  - `{tid}`")
        if d.newly_introduced_findings:
            lines.append(
                f"- **Newly Introduced Findings ({len(d.newly_introduced_findings)})**:"
            )
            for item in d.newly_introduced_findings[:10]:
                first_line = item.splitlines()[0].strip()[:200]
                lines.append(f"  - {first_line}")
        if d.resolved_findings:
            lines.append(f"- **Resolved Findings**: `{len(d.resolved_findings)}`")

    lines.extend(["", "## 3. Failing Tests & Tracebacks"])
    if report.failing_tests:
        for tc in report.failing_tests:
            lines.append(
                f"### `{tc.nodeid}` [{tc.outcome.upper()}] ({tc.duration_sec:.2f}s)"
            )
            if tc.message:
                first_line = tc.message.splitlines()[0].strip()
                lines.append(f"- Summary: {first_line}")
            if tc.traceback:
                lines.append("```text")
                lines.append(tc.traceback.strip())
                lines.append("```")
    else:
        lines.append("- None.")

    if include_graph:
        gs = report.graph_summary
        lines.extend(
            [
                "",
                "## 4. Knowledge Graph & Localized Fault Regions",
                (
                    f"- Graph indexed: `{gs.files_indexed}` files, `{gs.classes_indexed}` classes, "
                    f"`{gs.functions_indexed}` functions, `{gs.tests_indexed}` tests "
                    f"(`{gs.import_edges}` import edges, `{gs.call_edges}` call edges, "
                    f"`{gs.coverage_edges}` test-coverage edges)."
                ),
            ]
        )
        if report.suspect_regions:
            for s in report.suspect_regions[:8]:
                loc = (
                    f"{s.file}:{s.start_line}-{s.end_line}"
                    if s.start_line
                    else s.file
                )
                lines.append(
                    f"### Suspect #{s.rank}: `{s.symbol}` (`{s.node_type}` @ `{loc}`) — score={s.score}, hop={s.hop_distance}"
                )
                cov_reasons = [r for r in s.reasons if r.startswith("Covered by failing test")]
                other_reasons = [r for r in s.reasons if not r.startswith("Covered by failing test")]
                for r in other_reasons[:3]:
                    lines.append(f"- Evidence: {r}")

                ochiai_suffix = ""
                if cov_reasons:
                    m = re.search(r"\(ochiai=([0-9.]+)\)", cov_reasons[0])
                    if m:
                        ochiai_suffix = f", ochiai={m.group(1)}"

                if s.related_tests:
                    short_tests = [t.split("::")[-1] for t in s.related_tests[:6]]
                    lines.append(
                        f"- Related failing tests ({len(s.related_tests)}{ochiai_suffix}): "
                        f"{', '.join(f'`{t}`' for t in short_tests)}"
                    )
                elif cov_reasons:
                    for r in cov_reasons[:2]:
                        lines.append(f"- Evidence: {r}")

                if s.neighbors:
                    lines.append(
                        f"- Structural neighbors: {', '.join(f'`{n}`' for n in s.neighbors[:4])}"
                    )
        else:
            lines.append("- No suspect regions localized.")

    lines.extend(["", "## 5. Ranked Findings (Syntax / Security / Static)"])
    non_test_findings = [f for f in report.ranked_findings if f.category != "test"]
    if non_test_findings:
        for idx, f in enumerate(non_test_findings[:max_findings], start=1):
            loc = f"{f.file}:{f.line}" if f.line else f.file
            lines.append(
                f"{idx}. **[{f.severity.upper()} | {f.category} | {f.tool} {f.rule}]** `{loc}` — {f.message}"
            )
        if len(non_test_findings) > max_findings:
            lines.append(
                f"... and {len(non_test_findings) - max_findings} additional lower-priority finding(s)."
            )
    else:
        lines.append("- None.")

    return "\n".join(lines) + "\n"
