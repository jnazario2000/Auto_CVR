"""Loop Controller: orchestrates the generate -> write -> verify -> graph ->
report -> diff -> Git commit/push -> stop check -> [optional user review pause] -> refine cycle.

Supports:
- Real-time event callbacks (`on_event`) for live GUI progress streaming.
- Thread-safe step-by-step pause/resume/auto-continue/stop (`IterationControl`) so users
  can inspect the newest GitHub version and report before prompting the code agent again,
  OR let the loop continue automatically without pausing.
- Direct clickable GitHub links for every iteration's code tree, commit diff, and report.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from experiments.conditions import (
    build_feedback_for_condition,
    compute_condition_stopping_signal,
    get_condition,
)
from harness.code_agent import CodeAgent
from harness.config import HarnessConfig
from harness.graph.builder import build_knowledge_graph
from harness.graph.localizer import localize_faults
from harness.llm_client import LLMClient, LLMMessage, RunCancelledError, TokenLimitError
from harness.refinement_agent import RefinementAgent
from harness.report.generator import generate_report, render_report_markdown
from harness.report.schema import (
    GraphSummary,
    IterationRecord,
    IterationReport,
    RunSummary,
)
from harness.sandbox import DockerSandbox
from harness.task_loader import TaskSpec
from harness.verifier.pipeline import VerificationPipeline
from harness.workspace import WorkspaceManager


def build_github_links(
    remote_url: str,
    branch: str,
    commit_sha: str,
    iteration: int,
    *,
    pushed: bool,
) -> dict[str, str]:
    """Convert a GitHub remote URL + commit metadata into clickable browser URLs."""
    if not remote_url:
        return {}
    base = remote_url.strip()
    if base.startswith("git@github.com:"):
        base = "https://github.com/" + base[len("git@github.com:"):]
    if base.endswith(".git"):
        base = base[:-4]
    base = base.rstrip("/")
    if not base.startswith(("http://", "https://")):
        return {}

    links: dict[str, str] = {"repo_url": base}
    if pushed and branch:
        links["branch_url"] = f"{base}/tree/{branch}"
    if pushed and commit_sha:
        links["tree_url"] = f"{base}/tree/{commit_sha}"
        links["commit_url"] = f"{base}/commit/{commit_sha}"
        links["report_url"] = (
            f"{base}/blob/{commit_sha}/reports/iteration_{iteration:02d}_report.md"
        )
    return links


class IterationControl:
    """Thread-safe pause / continue / auto-continue / plateau-override / cancel controller."""

    def __init__(
        self,
        *,
        pause_between_iterations: bool = False,
        ignore_plateau: bool = False,
        push_to_github: bool | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._pause_between_iterations = pause_between_iterations
        self._ignore_plateau = ignore_plateau
        self._push_to_github = push_to_github
        self._cancelled = False
        self._waiting = False
        self._gate = threading.Event()
        self._gate.set()
        self._cancel_hooks: list[Callable[[], None]] = []

    @property
    def pause_between_iterations(self) -> bool:
        with self._lock:
            return self._pause_between_iterations

    @property
    def ignore_plateau(self) -> bool:
        with self._lock:
            return self._ignore_plateau

    @property
    def push_to_github(self) -> bool | None:
        with self._lock:
            return self._push_to_github

    def set_push_to_github(self, enabled: bool) -> None:
        """Toggle per-iteration GitHub uploading live while a run is active."""
        with self._lock:
            self._push_to_github = bool(enabled)

    def set_pause_between_iterations(self, enabled: bool) -> None:
        """Toggle pause behavior live (disabling pause while waiting resumes immediately)."""
        with self._lock:
            self._pause_between_iterations = enabled
            if not enabled and self._waiting:
                self._waiting = False
                self._gate.set()

    @property
    def is_waiting(self) -> bool:
        with self._lock:
            return self._waiting

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def resume(
        self,
        *,
        auto_continue: bool = False,
        ignore_plateau: bool = False,
    ) -> None:
        """Unblock a paused loop to proceed to the next iteration."""
        with self._lock:
            if auto_continue:
                self._pause_between_iterations = False
            if ignore_plateau:
                self._ignore_plateau = True
            self._waiting = False
            self._gate.set()

    def register_cancel_hook(self, hook: Callable[[], None]) -> None:
        """Register a callback invoked immediately if the run is cancelled (e.g. closing an HTTP client)."""
        invoke_now = False
        with self._lock:
            if self._cancelled:
                invoke_now = True
            elif hook not in self._cancel_hooks:
                self._cancel_hooks.append(hook)
        if invoke_now:
            try:
                hook()
            except Exception:  # noqa: BLE001
                pass

    def unregister_cancel_hook(self, hook: Callable[[], None]) -> None:
        """Remove a previously registered cancel callback."""
        with self._lock:
            try:
                self._cancel_hooks.remove(hook)
            except ValueError:
                pass

    def cancel(self) -> None:
        """Request immediate graceful termination (wakes pauses & invokes active cancel hooks)."""
        with self._lock:
            self._cancelled = True
            self._waiting = False
            self._gate.set()
            hooks = list(self._cancel_hooks)
        for hook in hooks:
            try:
                hook()
            except Exception:  # noqa: BLE001
                pass

    def wait_before_next_iteration(self, *, force_pause: bool = False) -> bool:
        """Block if pause mode is enabled or force_pause is set. Returns True to continue, False if stopped."""
        with self._lock:
            if self._cancelled:
                return False
            if not force_pause and not self._pause_between_iterations:
                return True
            self._waiting = True
            self._gate.clear()

        self._gate.wait()

        with self._lock:
            self._waiting = False
            return not self._cancelled


class LoopController:
    """Runs the bounded iterative code generation & deterministic verification loop."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        sandbox: DockerSandbox | None = None,
        code_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
        refinement_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
    ) -> None:
        self.config = config
        self.sandbox = sandbox or DockerSandbox(config.sandbox)
        self.code_mock_handler = code_mock_handler
        self.refinement_mock_handler = refinement_mock_handler

    def run_task(
        self,
        task: TaskSpec,
        *,
        condition_name: str | None = None,
        seed: int | None = None,
        run_id: str | None = None,
        push_override: bool | None = None,
        output_dir: Path | None = None,
        workspace_dir: Path | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        iteration_control: IterationControl | None = None,
    ) -> RunSummary:
        """Execute a complete generate-verify-refine run for a single task, condition, and seed."""

        def _emit(event_type: str, **payload: Any) -> None:
            if on_event is not None:
                on_event(
                    {
                        "type": event_type,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        **payload,
                    }
                )

        cond_key = condition_name or self.config.experiment.condition
        condition = get_condition(cond_key)
        run_seed = (
            seed
            if seed is not None
            else (self.config.experiment.seeds[0] if self.config.experiment.seeds else 42)
        )
        started_at = datetime.now(timezone.utc)
        t_start = time.monotonic()
        short_id = uuid.uuid4().hex[:8]
        effective_run_id = (
            run_id
            or f"{task.task_id}_{condition.name}_s{run_seed}_{started_at.strftime('%Y%m%d_%H%M%S')}_{short_id}"
        )

        # Output directory for run logs, summaries, snapshots, and organized iterations/
        results_dir = (
            output_dir.resolve()
            if output_dir is not None
            else (
                self.config.resolve_path(self.config.paths.results_dir)
                / effective_run_id
            )
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        iterations_root = results_dir / "iterations"
        iterations_root.mkdir(parents=True, exist_ok=True)
        llm_log_path = results_dir / "llm_calls.jsonl"

        (results_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(self.config.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )

        ws_root = (
            workspace_dir.resolve()
            if workspace_dir is not None
            else (
                self.config.resolve_path(self.config.paths.workspaces_dir)
                / effective_run_id
            )
        )
        branch_name = (
            f"{self.config.git.branch_prefix}/{task.task_id}/{condition.name}/{effective_run_id}"
        )
        workspace = WorkspaceManager(ws_root, self.config.git, branch_name=branch_name)
        workspace.initialize()

        cancel_check = (
            (lambda: iteration_control.is_cancelled)
            if iteration_control is not None
            else None
        )
        reg_hook = (
            iteration_control.register_cancel_hook
            if iteration_control is not None
            else None
        )
        unreg_hook = (
            iteration_control.unregister_cancel_hook
            if iteration_control is not None
            else None
        )

        code_llm = LLMClient(
            self.config.llm.code_agent,
            log_path=llm_log_path,
            mock_handler=self.code_mock_handler,
            cancel_check=cancel_check,
            register_cancel_hook=reg_hook,
            unregister_cancel_hook=unreg_hook,
        )
        refinement_llm = LLMClient(
            self.config.llm.refinement_agent,
            log_path=llm_log_path,
            mock_handler=self.refinement_mock_handler,
            cancel_check=cancel_check,
            register_cancel_hook=reg_hook,
            unregister_cancel_hook=unreg_hook,
        )

        prompts_dir = self.config.resolve_path(self.config.paths.prompts_dir)
        code_agent = CodeAgent(code_llm, prompts_dir / "code_agent.txt")
        refinement_agent = RefinementAgent(
            refinement_llm, prompts_dir / "repair_template.txt"
        )
        pipeline = VerificationPipeline(self.config, self.sandbox)

        budget = self.config.experiment.iteration_budget
        plateau_patience = self.config.experiment.plateau_patience
        plateau_min_delta = self.config.experiment.plateau_min_delta

        base_links = build_github_links(
            self.config.git.remote_url, branch_name, "", 0, pushed=False
        )
        _emit(
            "run_started",
            run_id=effective_run_id,
            task_id=task.task_id,
            task_name=task.name,
            condition=condition.name,
            condition_label=condition.label,
            seed=run_seed,
            budget=budget,
            git_branch=branch_name,
            github_repo_url=base_links.get("repo_url", ""),
        )

        current_files: dict[str, str] = {}
        feedback: str | None = None
        priority_files: list[str] = []
        previous_report: IterationReport | None = None
        best_stopping_score = -1.0
        stagnant_iters = 0
        total_regressions = 0
        stop_reason = "budget_exhausted"
        iteration_records: list[IterationRecord] = []
        last_report: IterationReport | None = None
        last_functional_ok = False
        fatal_token_error: TokenLimitError | None = None

        def _check_cancelled() -> None:
            if iteration_control is not None and iteration_control.is_cancelled:
                raise RunCancelledError("Run stopped by user.")

        for iteration in range(1, budget + 1):
            if iteration_control and iteration_control.is_cancelled:
                stop_reason = "stopped_by_user"
                break

            try:
                iter_dir = iterations_root / f"iter_{iteration:02d}"
                iter_dir.mkdir(parents=True, exist_ok=True)
                _emit("iteration_started", iteration=iteration, budget=budget)

                # 1. Code Generation Agent builds (iter 1) or repairs (iter > 1) software
                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="generating_code",
                    message=(
                        f"Iteration {iteration}: Code Generation Agent building initial software..."
                        if iteration == 1
                        else (
                            f"Iteration {iteration}: Code Generation Agent applying repair instructions..."
                            if condition.use_refinement_agent
                            else f"Iteration {iteration}: Code Generation Agent repairing from raw test failures (no report/refinement)..."
                        )
                    ),
                )
                gen_result = code_agent.generate(
                    task,
                    iteration=iteration,
                    seed=run_seed,
                    current_files=current_files if iteration > 1 else None,
                    feedback=feedback,
                    priority_files=priority_files if iteration > 1 else None,
                )
                _check_cancelled()
                current_files = gen_result.files

                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="writing_files",
                    message=f"Iteration {iteration}: Writing {len(current_files)} generated file(s) to workspace...",
                )
                written = workspace.write_files(current_files, clean_existing=True)

                # 2. Deterministic Verification Pipeline (inside Docker sandbox)
                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="verifying",
                    message=(
                        f"Iteration {iteration}: Running Docker sandbox verification (syntax, Ruff/mypy, pytest, Bandit)..."
                        if condition.use_structured_report
                        else f"Iteration {iteration}: Running pytest in Docker sandbox (post-hoc static/security checks recorded for evaluation only — NOT shown to code agent)..."
                    ),
                )
                verification = pipeline.run(workspace.repo_dir, task)
                _check_cancelled()

                # 3. Knowledge Graph Construction & Multi-Hop Fault Localization
                if condition.use_knowledge_graph:
                    _emit(
                        "phase_update",
                        iteration=iteration,
                        phase="building_graph",
                        message=f"Iteration {iteration}: Building AST + coverage knowledge graph & localizing faults...",
                    )
                    kg = build_knowledge_graph(
                        workspace.repo_dir,
                        verification.test_line_coverage,
                        include_coverage_edges=self.config.graph.include_test_coverage_edges,
                    )
                    suspects = localize_faults(kg, verification, self.config.graph)
                    graph_summary = kg.summary
                    graph_json = json.dumps(kg.to_dict(), indent=2)
                else:
                    graph_summary = GraphSummary()
                    suspects = []
                    graph_json = None

                # 4. Structured Report & Diff vs Previous Iteration
                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="generating_report",
                    message=(
                        f"Iteration {iteration}: Compiling structured verification report and iteration diff..."
                        if condition.use_structured_report
                        else f"Iteration {iteration}: Recording post-hoc evaluation metrics (NOT shown to code agent)..."
                    ),
                )
                report = generate_report(
                    task_id=task.task_id,
                    run_id=effective_run_id,
                    condition=condition.name,
                    seed=run_seed,
                    iteration=iteration,
                    verification=verification,
                    graph_summary=graph_summary,
                    suspect_regions=suspects,
                    previous_report=previous_report,
                    report_config=self.config.report,
                )
                report_json = report.model_dump_json(indent=2)
                report_md = render_report_markdown(
                    report,
                    max_findings=self.config.report.max_findings_in_prompt,
                    include_graph=condition.use_knowledge_graph,
                )

                iter_json_path = iter_dir / "report.json"
                iter_md_path = iter_dir / "report.md"
                iter_json_path.write_text(report_json, encoding="utf-8")
                iter_md_path.write_text(report_md, encoding="utf-8")
                (results_dir / f"iteration_{iteration:02d}_report.json").write_text(
                    report_json, encoding="utf-8"
                )
                (results_dir / f"iteration_{iteration:02d}_report.md").write_text(
                    report_md, encoding="utf-8"
                )
                if graph_json is not None:
                    (iter_dir / "graph.json").write_text(graph_json, encoding="utf-8")
                    (results_dir / f"iteration_{iteration:02d}_graph.json").write_text(
                        graph_json, encoding="utf-8"
                    )

                repo_report_paths: dict[str, Path] = {}
                if self.config.git.include_reports_in_repo:
                    repo_report_paths = workspace.write_iteration_report(
                        iteration,
                        report_json,
                        report_md,
                        graph_json=graph_json,
                    )

                _check_cancelled()

                # 5. Commit iteration code + report to Git & push to GitHub
                syntax_s = verification.stage_by_name("syntax")
                static_s = verification.stage_by_name("static")
                tests_s = verification.stage_by_name("tests")
                security_s = verification.stage_by_name("security")
                functional_ok = bool(syntax_s and syntax_s.passed and tests_s and tests_s.passed)

                status_word = (
                    "PASS"
                    if report.overall_passed
                    else ("FUNC_PASS" if functional_ok else "FAIL")
                )
                commit_summary = (
                    f"[{condition.label}] {status_word} | "
                    f"tests={report.tests_passed}/{report.tests_total} | "
                    f"findings={len(report.ranked_findings)} | "
                    f"progress={report.progress_score:.3f}"
                )
                should_push_iter = (
                    iteration_control.push_to_github
                    if (iteration_control is not None and iteration_control.push_to_github is not None)
                    else (
                        push_override
                        if push_override is not None
                        else self.config.git.push_to_remote
                    )
                )
                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="committing_git",
                    message=(
                        f"Iteration {iteration}: Committing snapshot & report to Git and pushing to GitHub..."
                        if should_push_iter
                        else f"Iteration {iteration}: Saving snapshot & report locally to Git (GitHub upload off)..."
                    ),
                )
                commit_res = workspace.commit_iteration(
                    iteration,
                    commit_summary,
                    push=should_push_iter,
                )
                gh_links = build_github_links(
                    self.config.git.remote_url,
                    commit_res.branch,
                    commit_res.commit_sha,
                    iteration,
                    pushed=commit_res.pushed,
                )

                has_regressions = bool(report.diff and report.diff.has_regressions)
                if has_regressions:
                    total_regressions += 1

                syntax_findings_n = sum(1 for f in report.ranked_findings if f.category == "syntax")
                static_findings_n = sum(1 for f in report.ranked_findings if f.category == "static")
                security_findings_n = sum(1 for f in report.ranked_findings if f.category == "security")

                # 6. Check Condition-Appropriate Stopping Criteria
                goal_achieved, stopping_score = compute_condition_stopping_signal(
                    condition, verification, report
                )

                will_stop = False
                plateau_triggered = False
                if goal_achieved:
                    stop_reason = (
                        "all_passed" if report.overall_passed else "functional_tests_passed"
                    )
                    will_stop = True
                elif iteration >= budget:
                    stop_reason = "budget_exhausted"
                    will_stop = True
                elif stopping_score > best_stopping_score + plateau_min_delta:
                    best_stopping_score = stopping_score
                    stagnant_iters = 0
                else:
                    stagnant_iters += 1
                    if stagnant_iters >= plateau_patience:
                        if iteration_control is not None:
                            if not iteration_control.ignore_plateau:
                                # Interactive GUI run: pause and let the user decide whether to push past the plateau
                                plateau_triggered = True
                        else:
                            stop_reason = "progress_plateau"
                            will_stop = True

                record = IterationRecord(
                    iteration=iteration,
                    files_written=written,
                    commit_sha=commit_res.commit_sha,
                    git_tag=commit_res.tag,
                    pushed_to_github=commit_res.pushed,
                    push_message=commit_res.push_message,
                    github_tree_url=gh_links.get("tree_url", ""),
                    github_commit_url=gh_links.get("commit_url", ""),
                    github_report_url=gh_links.get("report_url", ""),
                    syntax_passed=bool(syntax_s and syntax_s.passed),
                    static_passed=bool(static_s and static_s.passed),
                    tests_stage_passed=bool(tests_s and tests_s.passed),
                    security_passed=bool(security_s and security_s.passed),
                    functional_passed=functional_ok,
                    overall_passed=report.overall_passed,
                    tests_passed=report.tests_passed,
                    tests_total=report.tests_total,
                    coverage_percent=report.coverage_percent,
                    findings_count=len(report.ranked_findings),
                    syntax_findings_count=syntax_findings_n,
                    static_findings_count=static_findings_n,
                    security_findings_count=security_findings_n,
                    has_regressions=has_regressions,
                    newly_failing_tests_count=(
                        len(report.diff.newly_failing_tests) if report.diff else 0
                    ),
                    newly_introduced_findings_count=(
                        len(report.diff.newly_introduced_findings) if report.diff else 0
                    ),
                    progress_score=report.progress_score,
                    report_json_path=str(repo_report_paths.get("json", iter_json_path)),
                    report_md_path=str(repo_report_paths.get("markdown", iter_md_path)),
                    feedback_path="",
                    token_limit_hit=bool(gen_result.truncated_by_tokens),
                    token_limit_warnings=list(gen_result.token_warnings),
                    code_finish_reason=gen_result.llm_response.finish_reason,
                    code_prompt_tokens=gen_result.llm_response.prompt_tokens,
                    code_completion_tokens=gen_result.llm_response.completion_tokens,
                )
                iteration_records.append(record)
                last_report = report
                last_functional_ok = functional_ok
                previous_report = report

                _emit(
                    "iteration_completed",
                    iteration=iteration,
                    record=record.model_dump(mode="json"),
                    github_links=gh_links,
                    report_markdown=report_md,
                    suspect_regions=[s.model_dump(mode="json") for s in suspects[:5]],
                    will_stop=will_stop,
                    stop_reason=stop_reason if will_stop else "",
                    token_limit_hit=record.token_limit_hit,
                    token_limit_warnings=record.token_limit_warnings,
                )

                if will_stop:
                    break

                # 7. Optional User Review Pause (or Plateau Override Pause when progress plateaus
                #    in an interactive GUI run with remaining budget)
                if iteration_control is not None:
                    if iteration_control.is_cancelled:
                        stop_reason = "stopped_by_user"
                        break
                    if plateau_triggered or iteration_control.pause_between_iterations:
                        pause_reason = "progress_plateau" if plateau_triggered else "review"
                        pause_msg = (
                            f"Progress plateau detected after Iteration {iteration} "
                            f"({stagnant_iters} consecutive iteration(s) without beating best score "
                            f"{best_stopping_score:.3f}). Click Continue Anyway to run Iteration "
                            f"{iteration + 1}, Continue Automatically to ignore further plateaus, "
                            f"or Stop Here to finish."
                            if plateau_triggered
                            else (
                                f"Paused after Iteration {iteration}. "
                                + (
                                    "Inspect the latest version and report on GitHub, "
                                    if commit_res.pushed
                                    else "Inspect the latest local files and report, "
                                )
                                + f"then click Continue to prompt the agent for Iteration {iteration + 1}."
                            )
                        )
                        _emit(
                            "waiting_for_user",
                            iteration=iteration,
                            next_iteration=iteration + 1,
                            pause_reason=pause_reason,
                            github_links=gh_links,
                            message=pause_msg,
                        )
                        should_continue = iteration_control.wait_before_next_iteration(
                            force_pause=plateau_triggered
                        )
                        if not should_continue:
                            stop_reason = (
                                "progress_plateau" if plateau_triggered else "stopped_by_user"
                            )
                            break
                        if plateau_triggered:
                            # User explicitly chose to continue past the plateau -> reset stagnation window
                            stagnant_iters = 0
                        _emit(
                            "resumed_by_user",
                            iteration=iteration,
                            next_iteration=iteration + 1,
                            pause_between_iterations=iteration_control.pause_between_iterations,
                            continued_past_plateau=plateau_triggered,
                        )

                _check_cancelled()

                # 8. Produce & archive exact next-iteration feedback
                _emit(
                    "phase_update",
                    iteration=iteration,
                    phase="refining_prompt",
                    message=(
                        f"Iteration {iteration}: Refinement LLM synthesizing repair prompt for Iteration {iteration + 1}..."
                        if condition.use_refinement_agent
                        else f"Iteration {iteration}: Packaging raw test output for Iteration {iteration + 1}..."
                    ),
                )
                refinement_warnings: list[str] = []
                feedback = build_feedback_for_condition(
                    condition=condition,
                    task=task,
                    verification=verification,
                    report=report,
                    refinement_agent=(
                        refinement_agent if condition.use_refinement_agent else None
                    ),
                    report_config=self.config.report,
                    seed=run_seed,
                    warnings_out=refinement_warnings,
                )
                _check_cancelled()
                if refinement_warnings:
                    record.token_limit_hit = True
                    record.token_limit_warnings.extend(refinement_warnings)
                # In verification-guided modes, prioritize files flagged by the knowledge graph
                # & ranked findings so repair prompts stay focused and under API token limits.
                if condition.use_structured_report:
                    next_priority: list[str] = []
                    for s in suspects:
                        if s.file and s.file not in next_priority:
                            next_priority.append(s.file)
                    for f in report.ranked_findings:
                        if f.file and f.file not in next_priority:
                            next_priority.append(f.file)
                    priority_files = next_priority
                else:
                    priority_files = []
                fb_file = iter_dir / "feedback_sent_to_code_agent.txt"
                fb_file.write_text(feedback, encoding="utf-8")
                (results_dir / f"iteration_{iteration:02d}_feedback.txt").write_text(
                    feedback, encoding="utf-8"
                )
                record.feedback_path = str(fb_file)
                _emit(
                    "feedback_ready",
                    iteration=iteration,
                    feedback_text=feedback,
                    feedback_mode=(
                        "refinement_agent"
                        if condition.use_refinement_agent
                        else "raw_test_output"
                    ),
                    token_warnings=refinement_warnings,
                )
            except RunCancelledError:
                stop_reason = "stopped_by_user"
                break
            except TokenLimitError as exc:
                stop_reason = exc.kind
                fatal_token_error = exc
                break

        finished_at = datetime.now(timezone.utc)
        final_syntax_n = (
            sum(1 for f in last_report.ranked_findings if f.category == "syntax")
            if last_report
            else 0
        )
        final_static_n = (
            sum(1 for f in last_report.ranked_findings if f.category == "static")
            if last_report
            else 0
        )
        final_security_n = (
            sum(1 for f in last_report.ranked_findings if f.category == "security")
            if last_report
            else 0
        )
        token_limit_failures_n = sum(1 for r in iteration_records if r.token_limit_hit) + (
            1 if fatal_token_error is not None else 0
        )

        summary = RunSummary(
            run_id=effective_run_id,
            task_id=task.task_id,
            condition=condition.name,
            condition_label=condition.label,
            seed=run_seed,
            started_at=started_at.isoformat(),
            finished_at=finished_at.isoformat(),
            duration_sec=round(time.monotonic() - t_start, 3),
            stop_reason=stop_reason,
            functional_succeeded=last_functional_ok,
            succeeded=bool(last_report and last_report.overall_passed and fatal_token_error is None),
            iterations_completed=len(iteration_records),
            final_tests_passed=last_report.tests_passed if last_report else 0,
            final_tests_total=last_report.tests_total if last_report else 0,
            final_coverage_percent=last_report.coverage_percent if last_report else None,
            final_findings_count=len(last_report.ranked_findings) if last_report else 0,
            final_syntax_findings_count=final_syntax_n,
            final_static_findings_count=final_static_n,
            final_security_findings_count=final_security_n,
            total_regressions=total_regressions,
            token_limit_failures=token_limit_failures_n,
            error_kind=fatal_token_error.kind if fatal_token_error else "",
            error_title=fatal_token_error.user_title if fatal_token_error else "",
            error_advice=fatal_token_error.user_advice if fatal_token_error else "",
            error_message=fatal_token_error.raw_error if fatal_token_error else "",
            git_branch=branch_name,
            git_remote_url=self.config.git.remote_url,
            workspace_dir=str(workspace.repo_dir),
            results_dir=str(results_dir),
            code_agent_usage=code_llm.get_usage_summary(),
            refinement_agent_usage=refinement_llm.get_usage_summary(),
            iterations=iteration_records,
        )
        (results_dir / "summary.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        if fatal_token_error is not None:
            raise fatal_token_error
        _emit(
            "run_completed",
            run_id=effective_run_id,
            summary=summary.model_dump(mode="json"),
        )
        return summary
