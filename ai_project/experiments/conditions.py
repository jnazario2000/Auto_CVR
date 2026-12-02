"""Experiment feedback conditions for controlled, fair ablation and baseline studies.

DESIGN PRINCIPLE (Why this module exists):
------------------------------------------
To isolate the causal effect of the deterministic verification pipeline, ALL experimental
conditions share the EXACT same outer loop (`harness/loop_controller.py`), the EXACT same
task requirements and test suite (`tasks/task_01/`), the EXACT same code-generation model,
temperature, token limits, random seed, Docker execution sandbox, and Git commit recorder.

The ONLY manipulated independent variable between conditions is what happens between
iteration `k` and iteration `k + 1`:
  1. `structured_report` ("with_verification" — PROPOSED SYSTEM):
     - Runs the full 4-stage deterministic verification pipeline (syntax -> Ruff/mypy ->
       pytest+coverage -> Bandit/security).
     - Builds the AST + per-test line-coverage knowledge graph and runs multi-hop fault
       localization to rank likely fault regions.
     - Computes an iteration diff flagging regressions and fixes.
     - Passes ONLY the ranked, structured report to the pure LLM Refinement Agent
       (`harness/refinement_agent.py`), which produces a prioritized repair prompt for
       the Code Generation Agent.
     - Stops only when ALL verification stages pass (or budget/plateau is reached).

  2. `baseline_raw` ("without_verification" — CONTROL BASELINE):
     - Does NOT give the Code Generation Agent any static analysis (Ruff/mypy), security
       analysis (Bandit), knowledge graph localization, structured report, or Refinement
       Agent prompt.
     - Feeds ONLY the raw build/pytest stdout + stderr directly back to the Code
       Generation Agent.
     - Stops as soon as syntax + functional tests pass (because without a verification
       pipeline, passing functional tests is the baseline's only success signal), or on
       budget exhaustion / functional-score plateau.
     - IMPORTANT FOR FAIR EVALUATION: The harness STILL executes static + security
       analyzers silently in the background strictly for post-hoc measurement (so
       `metrics.py` can compare remaining static & security findings apples-to-apples),
       and NEVER exposes those findings to the baseline agent.

  3. `structured_no_graph` (OPTIONAL ABLATION):
     - Same as `structured_report`, but omits the knowledge-graph fault localization
       section so future experiments can isolate the contribution of the knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from harness.config import ReportConfig
from harness.refinement_agent import RefinementAgent
from harness.report.schema import IterationReport, VerificationResult
from harness.task_loader import TaskSpec

ConditionName = Literal["baseline_raw", "structured_report", "structured_no_graph"]

# Human-friendly aliases accepted on the CLI so experiment commands read naturally.
CONDITION_ALIASES: dict[str, ConditionName] = {
    "with_verification": "structured_report",
    "with_pipeline": "structured_report",
    "proposed": "structured_report",
    "structured_report": "structured_report",
    "without_verification": "baseline_raw",
    "without_pipeline": "baseline_raw",
    "baseline": "baseline_raw",
    "baseline_raw": "baseline_raw",
    "no_graph": "structured_no_graph",
    "structured_no_graph": "structured_no_graph",
}


@dataclass(frozen=True)
class FeedbackCondition:
    """Immutable specification of a single experimental condition."""

    # Canonical internal key stored in JSON/CSV outputs
    name: ConditionName
    # Short human-readable folder/table label (e.g., "with_verification", "without_verification")
    label: str
    # Display title used in Markdown reports and Matplotlib chart axes
    display_name: str
    # Whether the deterministic structured report is generated for agent feedback
    use_structured_report: bool
    # Whether the AST + test-coverage knowledge graph & multi-hop localizer are enabled
    use_knowledge_graph: bool
    # Whether the pure LLM refinement agent translates reports into repair prompts
    use_refinement_agent: bool
    # If True (baseline), stop once syntax + functional tests pass (no static/security gate)
    stop_on_functional_pass: bool
    # Detailed explanation recorded in experiment manifests and reports
    description: str


CONDITIONS: dict[ConditionName, FeedbackCondition] = {
    "structured_report": FeedbackCondition(
        name="structured_report",
        label="with_verification",
        display_name="With Verification Pipeline",
        use_structured_report=True,
        use_knowledge_graph=True,
        use_refinement_agent=True,
        stop_on_functional_pass=False,
        description=(
            "Proposed system: deterministic 4-stage verification pipeline (syntax, Ruff/mypy, "
            "pytest+coverage, Bandit) + AST/coverage knowledge graph + multi-hop fault "
            "localization + iteration diff -> pure LLM refinement agent."
        ),
    ),
    "baseline_raw": FeedbackCondition(
        name="baseline_raw",
        label="without_verification",
        display_name="Without Verification Pipeline (Baseline)",
        use_structured_report=False,
        use_knowledge_graph=False,
        use_refinement_agent=False,
        stop_on_functional_pass=True,
        description=(
            "Baseline control without verification pipeline: feeds raw syntax/pytest stdout "
            "and stderr directly back to the code generation agent (no static/security "
            "feedback, no knowledge graph, no structured report, no refinement LLM)."
        ),
    ),
    "structured_no_graph": FeedbackCondition(
        name="structured_no_graph",
        label="with_verification_no_graph",
        display_name="With Verification Pipeline (No Graph Ablation)",
        use_structured_report=True,
        use_knowledge_graph=False,
        use_refinement_agent=True,
        stop_on_functional_pass=False,
        description=(
            "Ablation condition: deterministic 4-stage verification pipeline + structured "
            "report + pure LLM refinement agent, with knowledge-graph localization disabled."
        ),
    ),
}

# Default paired comparison order requested for EduCollab:
#   1) Run WITH the deterministic verification pipeline
#   2) Run WITHOUT the deterministic verification pipeline
DEFAULT_EXPERIMENT_CONDITIONS: list[ConditionName] = [
    "structured_report",
    "baseline_raw",
]


def resolve_condition_name(name: str) -> ConditionName:
    """Resolve canonical condition keys or human-friendly aliases."""
    key = name.strip().lower()
    if key not in CONDITION_ALIASES:
        valid = ", ".join(sorted(CONDITION_ALIASES))
        raise ValueError(f"Unknown condition '{name}'. Valid options: {valid}")
    return CONDITION_ALIASES[key]


def get_condition(name: str) -> FeedbackCondition:
    """Return the immutable FeedbackCondition definition for a condition name or alias."""
    canonical = resolve_condition_name(name)
    return CONDITIONS[canonical]


def compute_condition_stopping_signal(
    condition: FeedbackCondition,
    verification: VerificationResult,
    report: IterationReport,
) -> tuple[bool, float]:
    """Return `(goal_achieved, plateau_metric)` appropriate for the active condition.

    Why separate this helper?
    - In `structured_report` (with verification pipeline), the agent sees all 4 stages,
      so convergence means ALL stages passed (`report.overall_passed`), and plateau
      tracking uses the full composite `report.progress_score`.
    - In `baseline_raw` (without verification pipeline), the agent ONLY sees syntax +
      functional test execution output. Stopping when syntax + functional tests pass
      (and tracking plateau on functional test pass rate) keeps the baseline honest and
      prevents wasting iterations when the baseline cannot observe static/security errors.
    """
    syntax = verification.stage_by_name("syntax")
    tests = verification.stage_by_name("tests")
    functional_ok = bool(syntax and syntax.passed and tests and tests.passed)

    if condition.stop_on_functional_pass:
        # Functional-only progress scalar in [0.0, 1.0] for baseline plateau tracking
        func_score = 0.0
        if syntax and syntax.passed:
            func_score += 0.20
            if verification.tests_total > 0:
                func_score += 0.80 * (
                    verification.tests_passed / verification.tests_total
                )
            elif tests and tests.passed:
                func_score += 0.80
        return functional_ok, round(func_score, 4)

    return report.overall_passed, report.progress_score


def build_feedback_for_condition(
    *,
    condition: FeedbackCondition,
    task: TaskSpec,
    verification: VerificationResult,
    report: IterationReport,
    refinement_agent: RefinementAgent | None,
    report_config: ReportConfig,
    seed: int | None = None,
    max_raw_chars: int = 20000,
    warnings_out: list[str] | None = None,
) -> str:
    """Produce the exact feedback prompt passed to `code_agent.py` for the next iteration.

    Every feedback string returned here is also saved verbatim to disk inside
    `iterations/iter_XX/feedback_sent_to_code_agent.txt` for full experimental auditing.
    """
    if not condition.use_structured_report:
        # ------------------------------------------------------------------
        # BASELINE MODE (without verification pipeline):
        # Strictly expose ONLY raw syntax/build output OR raw pytest output.
        # NEVER leak Ruff, mypy, Bandit, graph suspects, or structured diffs.
        # ------------------------------------------------------------------
        syntax_stage = verification.stage_by_name("syntax")
        tests_stage = verification.stage_by_name("tests")

        header = (
            f"Iteration {report.iteration} did not pass all tests. "
            "Below is the raw test execution output (no verification report or refinement "
            "guidance); inspect what failed and output updated files."
        )
        parts: list[str] = [header]
        if syntax_stage and not syntax_stage.passed:
            raw_syntax = (syntax_stage.stdout + "\n" + syntax_stage.stderr).strip()
            parts.append("=== RAW SYNTAX / BUILD OUTPUT ===\n" + raw_syntax)
        elif tests_stage is not None:
            parts.append("=== RAW PYTEST STDOUT ===\n" + tests_stage.stdout.strip())
            if tests_stage.stderr.strip():
                parts.append("=== RAW PYTEST STDERR ===\n" + tests_stage.stderr.strip())
        else:
            parts.append("=== RAW EXECUTION OUTPUT ===\n" + verification.raw_combined_output)

        raw_text = "\n\n".join(parts)
        if len(raw_text) <= max_raw_chars:
            return raw_text
        # Preserve top header + test pass/fail listing and keep the tail failure tracebacks
        head_len = min(4000, max_raw_chars // 3)
        tail_len = max(500, max_raw_chars - head_len - 64)
        return (
            raw_text[:head_len].rstrip()
            + "\n\n... [middle of raw output truncated to fit budget] ...\n\n"
            + raw_text[-tail_len:].lstrip()
        )

    # ----------------------------------------------------------------------
    # VERIFICATION-GUIDED MODE (`structured_report` or `structured_no_graph`):
    # Invoke the pure LLM Refinement Agent strictly on the structured report.
    # ----------------------------------------------------------------------
    if refinement_agent is None:
        raise RuntimeError(
            f"Condition '{condition.name}' requires a RefinementAgent instance."
        )

    refined = refinement_agent.create_repair_prompt(
        task,
        report,
        seed=seed,
        max_findings=report_config.max_findings_in_prompt,
        include_graph=condition.use_knowledge_graph,
    )
    if warnings_out is not None and refined.token_warnings:
        warnings_out.extend(refined.token_warnings)
    return refined.repair_prompt
