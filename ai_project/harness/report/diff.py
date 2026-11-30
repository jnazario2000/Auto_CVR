"""Compares the current IterationReport against the previous iteration
to surface regressions (newly failing tests / newly introduced findings) and fixes.
"""

from __future__ import annotations

from harness.report.schema import IterationReport, ReportDiff


def compute_report_diff(
    current: IterationReport,
    previous: IterationReport | None,
) -> ReportDiff | None:
    """Compute regressions, fixes, coverage delta, and progress delta between iterations."""
    if previous is None:
        return None

    prev_test_outcomes = {
        t.nodeid: t.outcome
        for stage in previous.stages
        if stage.name == "tests"
        for t in stage.test_results
    }
    curr_test_outcomes = {
        t.nodeid: t.outcome
        for stage in current.stages
        if stage.name == "tests"
        for t in stage.test_results
    }

    newly_failing: list[str] = []
    newly_passing: list[str] = []
    persisting_failing: list[str] = []

    all_test_ids = sorted(set(prev_test_outcomes) | set(curr_test_outcomes))
    for tid in all_test_ids:
        prev_out = prev_test_outcomes.get(tid)
        curr_out = curr_test_outcomes.get(tid)
        prev_ok = prev_out == "passed"
        curr_ok = curr_out == "passed"
        curr_fail = curr_out not in (None, "passed", "skipped")
        prev_fail = prev_out not in (None, "passed", "skipped")

        if prev_ok and curr_fail:
            newly_failing.append(tid)
        elif prev_fail and curr_ok:
            newly_passing.append(tid)
        elif prev_fail and curr_fail:
            persisting_failing.append(tid)

    prev_fps = {f.fingerprint(): f for f in previous.ranked_findings}
    curr_fps = {f.fingerprint(): f for f in current.ranked_findings}

    newly_introduced_findings = [
        f"[{curr_fps[fp].tool}/{curr_fps[fp].rule}] {curr_fps[fp].file}:{curr_fps[fp].line or 0} - {curr_fps[fp].message[:140]}"
        for fp in sorted(set(curr_fps) - set(prev_fps))
    ]
    resolved_findings = [
        f"[{prev_fps[fp].tool}/{prev_fps[fp].rule}] {prev_fps[fp].file}:{prev_fps[fp].line or 0} - {prev_fps[fp].message[:140]}"
        for fp in sorted(set(prev_fps) - set(curr_fps))
    ]

    cov_delta: float | None = None
    if current.coverage_percent is not None and previous.coverage_percent is not None:
        cov_delta = round(current.coverage_percent - previous.coverage_percent, 2)

    progress_delta = round(current.progress_score - previous.progress_score, 4)
    has_regressions = bool(newly_failing or newly_introduced_findings)

    return ReportDiff(
        previous_iteration=previous.iteration,
        newly_failing_tests=newly_failing,
        newly_passing_tests=newly_passing,
        persisting_failing_tests=persisting_failing,
        newly_introduced_findings=newly_introduced_findings,
        resolved_findings=resolved_findings,
        coverage_delta=cov_delta,
        progress_delta=progress_delta,
        has_regressions=has_regressions,
    )
