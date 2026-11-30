"""Verification pipeline orchestrator: runs syntax -> static -> tests -> security in order."""

from __future__ import annotations

from pathlib import Path

from harness.config import HarnessConfig
from harness.report.schema import StageResult, VerificationResult
from harness.sandbox import DockerSandbox
from harness.task_loader import TaskSpec
from harness.verifier.stage_security import run_security_stage
from harness.verifier.stage_static import run_static_stage
from harness.verifier.stage_syntax import run_syntax_stage
from harness.verifier.stage_tests import run_tests_stage


class VerificationPipeline:
    """Executes all deterministic verification stages and aggregates results."""

    def __init__(self, config: HarnessConfig, sandbox: DockerSandbox) -> None:
        self.config = config
        self.sandbox = sandbox

    def run(self, workspace_dir: Path, task: TaskSpec) -> VerificationResult:
        stages: list[StageResult] = []
        test_line_coverage: dict[str, dict[str, list[int]]] = {}

        # Stage 1: Syntax & build/import check
        syntax_stage = run_syntax_stage(workspace_dir, task, self.sandbox)
        stages.append(syntax_stage)

        syntax_blocked = (
            not syntax_stage.passed and self.config.verifier.stop_on_syntax_failure
        )

        # Stage 2: Static analysis (Ruff + mypy)
        if syntax_blocked:
            stages.append(
                StageResult(
                    name="static",
                    passed=False,
                    skipped=True,
                    summary="Skipped due to syntax/build failure.",
                )
            )
        else:
            stages.append(
                run_static_stage(workspace_dir, self.config.verifier, self.sandbox)
            )

        # Stage 3: Functional tests + coverage
        if syntax_blocked:
            stages.append(
                StageResult(
                    name="tests",
                    passed=False,
                    skipped=True,
                    summary="Skipped due to syntax/build failure.",
                )
            )
        else:
            tests_stage, test_line_coverage = run_tests_stage(
                workspace_dir,
                task,
                self.config.verifier,
                self.sandbox,
                max_traceback_chars=self.config.report.max_traceback_chars,
            )
            stages.append(tests_stage)

        # Stage 4: Security (Bandit + optional exploit tests)
        if syntax_blocked:
            stages.append(
                StageResult(
                    name="security",
                    passed=False,
                    skipped=True,
                    summary="Skipped due to syntax/build failure.",
                )
            )
        else:
            stages.append(
                run_security_stage(
                    workspace_dir, task, self.config.verifier, self.sandbox
                )
            )

        all_findings = [f for stage in stages for f in stage.findings]
        tests_stage_obj = next((s for s in stages if s.name == "tests"), None)
        test_results = tests_stage_obj.test_results if tests_stage_obj else []
        tests_total = len(test_results)
        tests_passed = sum(1 for t in test_results if t.outcome == "passed")
        tests_failed = sum(
            1 for t in test_results if t.outcome not in ("passed", "skipped")
        )
        coverage_percent = tests_stage_obj.coverage_percent if tests_stage_obj else None

        all_passed = all(s.passed for s in stages)

        # Combine raw stdout/stderr across stages (used verbatim by baseline_raw condition)
        raw_sections: list[str] = []
        for s in stages:
            if s.skipped:
                continue
            block = [f"--- STAGE: {s.name.upper()} (exit={s.exit_code}) ---"]
            if s.stdout.strip():
                block.append(s.stdout.strip())
            if s.stderr.strip():
                block.append("STDERR:\n" + s.stderr.strip())
            raw_sections.append("\n".join(block))

        return VerificationResult(
            stages=stages,
            all_passed=all_passed,
            tests_total=tests_total,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            coverage_percent=coverage_percent,
            findings=all_findings,
            test_results=test_results,
            test_line_coverage=test_line_coverage,
            raw_combined_output="\n\n".join(raw_sections),
        )
