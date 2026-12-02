"""Structured, machine-readable Pydantic schemas for verification, graph, diff, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

Severity = Literal["critical", "high", "error", "medium", "warning", "low", "info"]

SEVERITY_RANK: dict[str, int] = {
    "critical": 6,
    "high": 5,
    "error": 4,
    "medium": 3,
    "warning": 2,
    "low": 1,
    "info": 0,
}


class Finding(BaseModel):
    tool: str
    category: Literal["syntax", "static", "security", "test"]
    file: str
    line: int | None = None
    col: int | None = None
    rule: str = ""
    severity: Severity = "error"
    message: str
    symbol: str | None = None

    def fingerprint(self) -> str:
        """Stable identifier for diffing findings across iterations."""
        return f"{self.category}|{self.tool}|{self.file}|{self.rule}|{self.line or 0}|{self.message[:120]}"

    def severity_weight(self) -> int:
        return SEVERITY_RANK.get(self.severity, 0)


class TestCaseResult(BaseModel):
    __test__ = False
    nodeid: str
    name: str
    file: str = ""
    outcome: Literal["passed", "failed", "error", "skipped", "timeout"]
    duration_sec: float = 0.0
    message: str = ""
    traceback: str = ""


class StageResult(BaseModel):
    name: Literal["syntax", "static", "tests", "security"]
    passed: bool
    skipped: bool = False
    duration_sec: float = 0.0
    exit_code: int = 0
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)
    test_results: list[TestCaseResult] = Field(default_factory=list)
    coverage_percent: float | None = None
    stdout: str = ""
    stderr: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    stages: list[StageResult] = Field(default_factory=list)
    all_passed: bool = False
    tests_total: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    coverage_percent: float | None = None
    findings: list[Finding] = Field(default_factory=list)
    test_results: list[TestCaseResult] = Field(default_factory=list)
    # test_nodeid -> {relative_file_path: [covered_line_numbers]}
    test_line_coverage: dict[str, dict[str, list[int]]] = Field(default_factory=dict)
    raw_combined_output: str = ""

    def stage_by_name(self, name: str) -> StageResult | None:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None


class GraphSummary(BaseModel):
    node_count: int = 0
    edge_count: int = 0
    files_indexed: int = 0
    classes_indexed: int = 0
    functions_indexed: int = 0
    tests_indexed: int = 0
    import_edges: int = 0
    call_edges: int = 0
    coverage_edges: int = 0


class SuspectRegion(BaseModel):
    rank: int
    node_id: str
    node_type: Literal["function", "class", "file"]
    file: str
    symbol: str
    start_line: int | None = None
    end_line: int | None = None
    score: float
    hop_distance: int = 0
    reasons: list[str] = Field(default_factory=list)
    related_tests: list[str] = Field(default_factory=list)
    related_findings: list[str] = Field(default_factory=list)
    neighbors: list[str] = Field(default_factory=list)


class ReportDiff(BaseModel):
    previous_iteration: int
    newly_failing_tests: list[str] = Field(default_factory=list)
    newly_passing_tests: list[str] = Field(default_factory=list)
    persisting_failing_tests: list[str] = Field(default_factory=list)
    newly_introduced_findings: list[str] = Field(default_factory=list)
    resolved_findings: list[str] = Field(default_factory=list)
    coverage_delta: float | None = None
    progress_delta: float = 0.0
    has_regressions: bool = False


class IterationReport(BaseModel):
    task_id: str
    run_id: str
    condition: str
    seed: int
    iteration: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    overall_passed: bool = False
    progress_score: float = 0.0
    stages: list[StageResult] = Field(default_factory=list)
    tests_total: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    coverage_percent: float | None = None
    failing_tests: list[TestCaseResult] = Field(default_factory=list)
    ranked_findings: list[Finding] = Field(default_factory=list)
    graph_summary: GraphSummary = Field(default_factory=GraphSummary)
    suspect_regions: list[SuspectRegion] = Field(default_factory=list)
    diff: ReportDiff | None = None


class IterationRecord(BaseModel):
    iteration: int
    files_written: list[str] = Field(default_factory=list)
    commit_sha: str = ""
    git_tag: str = ""
    pushed_to_github: bool = False
    push_message: str = ""
    github_tree_url: str = ""
    github_commit_url: str = ""
    github_report_url: str = ""
    syntax_passed: bool = False
    static_passed: bool = False
    tests_stage_passed: bool = False
    security_passed: bool = False
    functional_passed: bool = False
    overall_passed: bool = False
    tests_passed: int = 0
    tests_total: int = 0
    coverage_percent: float | None = None
    findings_count: int = 0
    syntax_findings_count: int = 0
    static_findings_count: int = 0
    security_findings_count: int = 0
    has_regressions: bool = False
    newly_failing_tests_count: int = 0
    newly_introduced_findings_count: int = 0
    progress_score: float = 0.0
    report_json_path: str = ""
    report_md_path: str = ""
    feedback_path: str = ""
    token_limit_hit: bool = False
    token_limit_warnings: list[str] = Field(default_factory=list)
    code_finish_reason: str = ""
    code_prompt_tokens: int = 0
    code_completion_tokens: int = 0


class RunSummary(BaseModel):
    run_id: str
    task_id: str
    condition: str
    condition_label: str = ""
    seed: int
    started_at: str
    finished_at: str
    duration_sec: float = 0.0
    stop_reason: str
    functional_succeeded: bool = False
    succeeded: bool
    iterations_completed: int
    final_tests_passed: int
    final_tests_total: int
    final_coverage_percent: float | None = None
    final_findings_count: int = 0
    final_syntax_findings_count: int = 0
    final_static_findings_count: int = 0
    final_security_findings_count: int = 0
    total_regressions: int = 0
    token_limit_failures: int = 0
    error_kind: str = ""
    error_title: str = ""
    error_advice: str = ""
    error_message: str = ""
    git_branch: str = ""
    git_remote_url: str = ""
    workspace_dir: str = ""
    results_dir: str = ""
    code_agent_usage: dict[str, Any] = Field(default_factory=dict)
    refinement_agent_usage: dict[str, Any] = Field(default_factory=dict)
    iterations: list[IterationRecord] = Field(default_factory=list)
