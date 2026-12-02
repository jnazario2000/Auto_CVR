"""Experiment metrics computation from run logs, summaries, and iteration reports.

WHAT THIS MODULE COMPUTES (and where every number comes from):
--------------------------------------------------------------
Every metric in this module is derived deterministically from auditable on-disk artifacts
inside each run directory (`summary.json` and `llm_calls.jsonl`):

1. Correctness & Verification Quality:
   - `functional_test_pass_rate` = final_tests_passed / final_tests_total (in [0.0, 1.0])
   - `functional_succeeded`      = True iff syntax + all functional tests pass
   - `succeeded`                 = True iff ALL 4 stages pass (syntax, static, tests, security)
   - `final_coverage_percent`    = line coverage of generated code (%) from pytest-cov
   - `final_progress_score`      = composite progress score in [0.0, 1.0]

2. Convergence Speed:
   - `iterations_completed`                 = total iterations executed (1..budget)
   - `iterations_to_functional_convergence` = first iteration where functional tests all pass
   - `iterations_to_convergence`            = first iteration where full verification passes
   (None if the run never converged within the iteration budget.)

3. Reliability / Regression Rate:
   - `regression_count` = number of iteration transitions (iter k-1 -> iter k) where at
     least one previously passing test broke OR a new finding was introduced.
   - `regression_rate`  = regression_count / max(1, iterations_completed - 1)
     (0.0 when iterations_completed <= 1 because no transition occurred).

4. Remaining Findings (Post-Hoc Comparable Across Conditions):
   - `remaining_findings`          = total findings on final iteration
   - `remaining_syntax_findings`   = syntax/import errors remaining
   - `remaining_static_findings`   = Ruff + mypy findings remaining
   - `remaining_security_findings` = Bandit (+ optional exploit test) findings remaining

5. Token Cost & Compute Overhead (Audited directly from `llm_calls.jsonl`):
   - Separate prompt/completion/total token counts and call counts for `code_agent` vs
     `refinement_agent`, plus total LLM latency and wall-clock run duration.

6. Paired Improvement (`with_verification` minus `without_verification`):
   - Matches treatment and baseline runs on the exact same `(task_id, seed)` pair so
     variance across random seeds is controlled when measuring improvement.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.conditions import get_condition


@dataclass
class RunMetrics:
    """Flat, machine-readable evaluation record for one (task, condition, seed) run."""

    run_id: str
    task_id: str
    condition: str
    condition_label: str
    seed: int
    stop_reason: str
    # --- Correctness & verification ---
    functional_succeeded: bool
    succeeded: bool
    tests_passed: int
    tests_total: int
    test_pass_rate: float
    final_coverage_percent: float | None
    final_progress_score: float
    # --- Convergence ---
    iterations_completed: int
    iterations_to_functional_convergence: int | None
    iterations_to_convergence: int | None
    # --- Regressions ---
    regression_count: int
    regression_rate: float
    total_newly_failing_tests: int
    total_newly_introduced_findings: int
    # --- Remaining findings by category ---
    remaining_findings: int
    remaining_syntax_findings: int
    remaining_static_findings: int
    remaining_security_findings: int
    # --- Token cost & latency ---
    code_agent_calls: int
    code_agent_prompt_tokens: int
    code_agent_completion_tokens: int
    code_agent_tokens: int
    refinement_agent_calls: int
    refinement_agent_prompt_tokens: int
    refinement_agent_completion_tokens: int
    refinement_agent_tokens: int
    total_llm_calls: int
    total_tokens: int
    total_llm_latency_sec: float
    run_duration_sec: float
    # --- Traceability links ---
    git_branch: str
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IterationTrajectoryRow:
    """Single iteration point used to plot learning curves across iterations 1..budget."""

    run_id: str
    task_id: str
    condition: str
    condition_label: str
    seed: int
    iteration: int
    syntax_passed: bool
    static_passed: bool
    tests_stage_passed: bool
    security_passed: bool
    functional_passed: bool
    overall_passed: bool
    tests_passed: int
    tests_total: int
    test_pass_rate: float
    coverage_percent: float | None
    findings_count: int
    static_findings_count: int
    security_findings_count: int
    has_regressions: bool
    progress_score: float
    iteration_tokens: int
    cumulative_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairedSeedDelta:
    """Exact seed-matched difference: (with_verification - without_verification)."""

    task_id: str
    seed: int
    treatment_run_id: str
    baseline_run_id: str
    # Positive delta = improvement (higher is better)
    delta_test_pass_rate: float
    delta_functional_solved: int
    delta_full_verification_solved: int
    delta_coverage_percent: float | None
    delta_progress_score: float
    # Negative delta = improvement (lower is better)
    delta_remaining_findings: int
    delta_remaining_static_findings: int
    delta_remaining_security_findings: int
    delta_regression_rate: float
    delta_iterations_completed: int
    # Cost comparison
    delta_total_tokens: int
    token_overhead_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _audit_llm_calls(
    run_dir: Path, summary: dict[str, Any]
) -> tuple[dict[str, Any], dict[int, int]]:
    """Sum exact per-role and per-iteration token usage directly from `llm_calls.jsonl`.

    Falls back to `summary.json`'s usage dicts only if `llm_calls.jsonl` is absent.
    """
    stats = {
        "code_calls": 0,
        "code_prompt": 0,
        "code_completion": 0,
        "code_total": 0,
        "refine_calls": 0,
        "refine_prompt": 0,
        "refine_completion": 0,
        "refine_total": 0,
        "latency_sec": 0.0,
    }
    per_iter_tokens: dict[int, int] = {}

    log_path = run_dir / "llm_calls.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            role = rec.get("agent_role", "")
            p_tok = int(rec.get("prompt_tokens", 0))
            c_tok = int(rec.get("completion_tokens", 0))
            t_tok = int(rec.get("total_tokens", p_tok + c_tok))
            lat = float(rec.get("latency_sec", 0.0))
            it = int(rec.get("iteration", 0))

            stats["latency_sec"] += lat
            per_iter_tokens[it] = per_iter_tokens.get(it, 0) + t_tok

            if role == "code_agent":
                stats["code_calls"] += 1
                stats["code_prompt"] += p_tok
                stats["code_completion"] += c_tok
                stats["code_total"] += t_tok
            elif role == "refinement_agent":
                stats["refine_calls"] += 1
                stats["refine_prompt"] += p_tok
                stats["refine_completion"] += c_tok
                stats["refine_total"] += t_tok
        return stats, per_iter_tokens

    # Fallback to summary usage fields if JSONL log is unavailable
    c_use = summary.get("code_agent_usage") or {}
    r_use = summary.get("refinement_agent_usage") or {}
    stats["code_calls"] = int(c_use.get("calls", 0))
    stats["code_prompt"] = int(c_use.get("prompt_tokens", 0))
    stats["code_completion"] = int(c_use.get("completion_tokens", 0))
    stats["code_total"] = int(c_use.get("total_tokens", 0))
    stats["refine_calls"] = int(r_use.get("calls", 0))
    stats["refine_prompt"] = int(r_use.get("prompt_tokens", 0))
    stats["refine_completion"] = int(r_use.get("completion_tokens", 0))
    stats["refine_total"] = int(r_use.get("total_tokens", 0))
    stats["latency_sec"] = float(c_use.get("total_latency_sec", 0.0)) + float(
        r_use.get("total_latency_sec", 0.0)
    )
    return stats, per_iter_tokens


def compute_run_metrics(run_dir: Path) -> RunMetrics:
    """Compute all standardized evaluation metrics for a single completed run folder."""
    summary_path = run_dir / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))

    condition_name = str(summary.get("condition", ""))
    condition_label = str(summary.get("condition_label", ""))
    if not condition_label and condition_name:
        try:
            condition_label = get_condition(condition_name).label
        except ValueError:
            condition_label = condition_name

    iters: list[dict[str, Any]] = summary.get("iterations") or []
    n_iters = int(summary.get("iterations_completed", len(iters)))
    transitions = max(1, n_iters - 1)

    # Regression count & rate across iteration transitions (iter k-1 -> iter k)
    reg_count = int(summary.get("total_regressions", 0))
    reg_rate = (reg_count / transitions) if n_iters > 1 else 0.0
    newly_failing_total = sum(int(i.get("newly_failing_tests_count", 0)) for i in iters)
    newly_intro_total = sum(int(i.get("newly_introduced_findings_count", 0)) for i in iters)

    # Convergence iterations: earliest iteration reaching functional pass / full verification pass
    first_func_conv = next(
        (int(i["iteration"]) for i in iters if i.get("functional_passed")),
        None,
    )
    first_full_conv = next(
        (int(i["iteration"]) for i in iters if i.get("overall_passed")),
        None,
    )

    tests_total = int(summary.get("final_tests_total", 0))
    tests_passed = int(summary.get("final_tests_passed", 0))
    test_pass_rate = (tests_passed / tests_total) if tests_total > 0 else 0.0

    succeeded = bool(summary.get("succeeded", False))
    functional_succeeded = bool(
        summary.get("functional_succeeded", succeeded or (first_func_conv is not None))
    )
    final_progress = float(iters[-1].get("progress_score", 0.0)) if iters else 0.0

    if first_full_conv is None and succeeded:
        first_full_conv = n_iters

    llm_stats, _ = _audit_llm_calls(run_dir, summary)

    return RunMetrics(
        run_id=str(summary.get("run_id", run_dir.name)),
        task_id=str(summary.get("task_id", "")),
        condition=condition_name,
        condition_label=condition_label,
        seed=int(summary.get("seed", 0)),
        stop_reason=str(summary.get("stop_reason", "")),
        functional_succeeded=functional_succeeded,
        succeeded=succeeded,
        tests_passed=tests_passed,
        tests_total=tests_total,
        test_pass_rate=round(test_pass_rate, 4),
        final_coverage_percent=summary.get("final_coverage_percent"),
        final_progress_score=round(final_progress, 4),
        iterations_completed=n_iters,
        iterations_to_functional_convergence=first_func_conv,
        iterations_to_convergence=first_full_conv,
        regression_count=reg_count,
        regression_rate=round(reg_rate, 4),
        total_newly_failing_tests=newly_failing_total,
        total_newly_introduced_findings=newly_intro_total,
        remaining_findings=int(summary.get("final_findings_count", 0)),
        remaining_syntax_findings=int(summary.get("final_syntax_findings_count", 0)),
        remaining_static_findings=int(summary.get("final_static_findings_count", 0)),
        remaining_security_findings=int(summary.get("final_security_findings_count", 0)),
        code_agent_calls=llm_stats["code_calls"],
        code_agent_prompt_tokens=llm_stats["code_prompt"],
        code_agent_completion_tokens=llm_stats["code_completion"],
        code_agent_tokens=llm_stats["code_total"],
        refinement_agent_calls=llm_stats["refine_calls"],
        refinement_agent_prompt_tokens=llm_stats["refine_prompt"],
        refinement_agent_completion_tokens=llm_stats["refine_completion"],
        refinement_agent_tokens=llm_stats["refine_total"],
        total_llm_calls=llm_stats["code_calls"] + llm_stats["refine_calls"],
        total_tokens=llm_stats["code_total"] + llm_stats["refine_total"],
        total_llm_latency_sec=round(llm_stats["latency_sec"], 3),
        run_duration_sec=float(summary.get("duration_sec", 0.0)),
        git_branch=str(summary.get("git_branch", "")),
        run_dir=str(run_dir.resolve()),
    )


def extract_iteration_trajectory(run_dir: Path) -> list[IterationTrajectoryRow]:
    """Extract per-iteration trajectory points for learning-curve tables and plots."""
    summary: dict[str, Any] = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    condition_name = str(summary.get("condition", ""))
    condition_label = str(summary.get("condition_label", condition_name))
    _, per_iter_tokens = _audit_llm_calls(run_dir, summary)

    rows: list[IterationTrajectoryRow] = []
    cum_tokens = 0
    for rec in summary.get("iterations") or []:
        it = int(rec.get("iteration", 0))
        it_tok = per_iter_tokens.get(it, 0)
        cum_tokens += it_tok
        t_tot = int(rec.get("tests_total", 0))
        t_pass = int(rec.get("tests_passed", 0))
        rows.append(
            IterationTrajectoryRow(
                run_id=str(summary.get("run_id", run_dir.name)),
                task_id=str(summary.get("task_id", "")),
                condition=condition_name,
                condition_label=condition_label,
                seed=int(summary.get("seed", 0)),
                iteration=it,
                syntax_passed=bool(rec.get("syntax_passed", False)),
                static_passed=bool(rec.get("static_passed", False)),
                tests_stage_passed=bool(rec.get("tests_stage_passed", False)),
                security_passed=bool(rec.get("security_passed", False)),
                functional_passed=bool(rec.get("functional_passed", False)),
                overall_passed=bool(rec.get("overall_passed", False)),
                tests_passed=t_pass,
                tests_total=t_tot,
                test_pass_rate=round((t_pass / t_tot) if t_tot > 0 else 0.0, 4),
                coverage_percent=rec.get("coverage_percent"),
                findings_count=int(rec.get("findings_count", 0)),
                static_findings_count=int(rec.get("static_findings_count", 0)),
                security_findings_count=int(rec.get("security_findings_count", 0)),
                has_regressions=bool(rec.get("has_regressions", False)),
                progress_score=float(rec.get("progress_score", 0.0)),
                iteration_tokens=it_tok,
                cumulative_tokens=cum_tokens,
            )
        )
    return rows


def discover_run_dirs(root_dir: Path) -> list[Path]:
    """Recursively find every completed run folder containing `summary.json`.

    Supports both flat `results/<run_id>/summary.json` and organized
    `results/experiments/<exp_id>/runs/<task_id>/<condition_seed>/summary.json`.
    Uses `os.walk` with in-place directory pruning so `workspaces/` and `.git/`
    subtrees are never traversed.
    """
    if not root_dir.exists():
        return []
    skip_dirs = {"workspaces", ".git", "__pycache__", "iterations", "plots", "tables"}
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "summary.json" in filenames:
            found.append(Path(dirpath))
            # A run directory cannot contain nested run directories
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
    found.sort()
    return found


def load_all_run_metrics(root_dir: Path) -> list[RunMetrics]:
    """Load `RunMetrics` for every completed run discovered under `root_dir`."""
    return [compute_run_metrics(d) for d in discover_run_dirs(root_dir)]


def load_all_trajectories(root_dir: Path) -> list[IterationTrajectoryRow]:
    """Load per-iteration trajectories for every completed run discovered under `root_dir`."""
    rows: list[IterationTrajectoryRow] = []
    for d in discover_run_dirs(root_dir):
        rows.extend(extract_iteration_trajectory(d))
    return rows


def compute_paired_improvement(
    runs: list[RunMetrics],
    *,
    treatment_condition: str = "structured_report",
    baseline_condition: str = "baseline_raw",
) -> dict[str, Any]:
    """Compute seed-matched paired improvements (`treatment - baseline`).

    Why paired matching matters:
    Each `(task_id, seed)` pair starts from the same seed and identical EduCollab
    specification. Pairing isolates the impact of the deterministic verification pipeline
    from seed-to-seed LLM stochasticity.
    """
    treatment_by_key: dict[tuple[str, int], RunMetrics] = {}
    baseline_by_key: dict[tuple[str, int], RunMetrics] = {}

    for r in runs:
        key = (r.task_id, r.seed)
        if r.condition == treatment_condition:
            treatment_by_key[key] = r
        elif r.condition == baseline_condition:
            baseline_by_key[key] = r

    common_keys = sorted(set(treatment_by_key) & set(baseline_by_key))
    per_seed: list[PairedSeedDelta] = []

    for task_id, seed in common_keys:
        t = treatment_by_key[(task_id, seed)]
        b = baseline_by_key[(task_id, seed)]

        cov_delta: float | None = None
        if t.final_coverage_percent is not None and b.final_coverage_percent is not None:
            cov_delta = round(t.final_coverage_percent - b.final_coverage_percent, 2)

        tok_ratio: float | None = None
        if b.total_tokens > 0:
            tok_ratio = round(t.total_tokens / b.total_tokens, 3)

        per_seed.append(
            PairedSeedDelta(
                task_id=task_id,
                seed=seed,
                treatment_run_id=t.run_id,
                baseline_run_id=b.run_id,
                delta_test_pass_rate=round(t.test_pass_rate - b.test_pass_rate, 4),
                delta_functional_solved=int(t.functional_succeeded) - int(b.functional_succeeded),
                delta_full_verification_solved=int(t.succeeded) - int(b.succeeded),
                delta_coverage_percent=cov_delta,
                delta_progress_score=round(t.final_progress_score - b.final_progress_score, 4),
                delta_remaining_findings=t.remaining_findings - b.remaining_findings,
                delta_remaining_static_findings=t.remaining_static_findings - b.remaining_static_findings,
                delta_remaining_security_findings=t.remaining_security_findings - b.remaining_security_findings,
                delta_regression_rate=round(t.regression_rate - b.regression_rate, 4),
                delta_iterations_completed=t.iterations_completed - b.iterations_completed,
                delta_total_tokens=t.total_tokens - b.total_tokens,
                token_overhead_ratio=tok_ratio,
            )
        )

    if not per_seed:
        return {
            "treatment_condition": treatment_condition,
            "baseline_condition": baseline_condition,
            "paired_count": 0,
            "summary": {},
            "per_seed": [],
        }

    cov_deltas = [p.delta_coverage_percent for p in per_seed if p.delta_coverage_percent is not None]
    tok_ratios = [p.token_overhead_ratio for p in per_seed if p.token_overhead_ratio is not None]

    summary = {
        "mean_delta_test_pass_rate": round(mean(p.delta_test_pass_rate for p in per_seed), 4),
        "mean_delta_functional_solve_rate": round(mean(p.delta_functional_solved for p in per_seed), 4),
        "mean_delta_full_verification_solve_rate": round(
            mean(p.delta_full_verification_solved for p in per_seed), 4
        ),
        "mean_delta_coverage_percent": round(mean(cov_deltas), 2) if cov_deltas else None,
        "mean_delta_progress_score": round(mean(p.delta_progress_score for p in per_seed), 4),
        "mean_delta_remaining_findings": round(mean(p.delta_remaining_findings for p in per_seed), 2),
        "mean_delta_remaining_static_findings": round(
            mean(p.delta_remaining_static_findings for p in per_seed), 2
        ),
        "mean_delta_remaining_security_findings": round(
            mean(p.delta_remaining_security_findings for p in per_seed), 2
        ),
        "mean_delta_regression_rate": round(mean(p.delta_regression_rate for p in per_seed), 4),
        "mean_delta_iterations_completed": round(
            mean(p.delta_iterations_completed for p in per_seed), 2
        ),
        "mean_delta_total_tokens": round(mean(p.delta_total_tokens for p in per_seed), 1),
        "mean_token_overhead_ratio": round(mean(tok_ratios), 3) if tok_ratios else None,
    }

    return {
        "treatment_condition": treatment_condition,
        "baseline_condition": baseline_condition,
        "paired_count": len(per_seed),
        "summary": summary,
        "per_seed": [p.to_dict() for p in per_seed],
    }
