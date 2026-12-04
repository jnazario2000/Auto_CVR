"""Thread-safe background RunManager for live GUI monitoring, step-by-step pause/resume,
GitHub iteration links, and historical run inspection.
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from experiments.conditions import CONDITIONS
from experiments.metrics import compute_run_metrics, discover_run_dirs
from harness.config import HarnessConfig
from harness.llm_client import LLMMessage, TokenLimitError, classify_token_error
from harness.loop_controller import (
    IterationControl,
    LoopController,
    build_github_links,
)
from harness.sandbox import DockerSandbox
from harness.task_loader import load_task


@dataclass
class ActiveRun:
    run_id: str
    task_id: str
    task_name: str
    condition: str
    seed: int
    budget: int
    push_to_github: bool
    control: IterationControl
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finished_at: str | None = None
    status: str = "starting"  # starting | running | waiting_for_user | completed | stopped | failed
    current_iteration: int = 0
    current_phase: str = "initializing"
    phase_message: str = "Preparing workspace..."
    pause_reason: str = ""  # "" | "review" | "progress_plateau"
    git_branch: str = ""
    github_repo_url: str = ""
    workspace_dir: str = ""
    results_dir: str = ""
    iterations: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    error: str | None = None
    error_kind: str = ""
    error_title: str = ""
    error_advice: str = ""
    _event_cv: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def to_dict(self, *, include_events: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "condition": self.condition,
            "seed": self.seed,
            "budget": self.budget,
            "push_to_github": self.push_to_github,
            "pause_between_iterations": self.control.pause_between_iterations,
            "ignore_plateau": self.control.ignore_plateau,
            "waiting_for_user": self.status == "waiting_for_user",
            "pause_reason": self.pause_reason,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "current_iteration": self.current_iteration,
            "current_phase": self.current_phase,
            "phase_message": self.phase_message,
            "git_branch": self.git_branch,
            "github_repo_url": self.github_repo_url,
            "workspace_dir": self.workspace_dir,
            "results_dir": self.results_dir,
            "iterations": self.iterations,
            "summary": self.summary,
            "error": self.error,
            "error_kind": self.error_kind,
            "error_title": self.error_title,
            "error_advice": self.error_advice,
        }
        if include_events:
            payload["events"] = self.events[-100:]
        return payload


class RunManager:
    """Spawns, tracks, pauses, resumes, and inspects harness runs for the web GUI."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        sandbox_factory: Callable[[HarnessConfig], DockerSandbox] | None = None,
        code_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
        refinement_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
    ) -> None:
        self.base_config = config
        self.sandbox_factory = sandbox_factory
        self.code_mock_handler = code_mock_handler
        self.refinement_mock_handler = refinement_mock_handler
        self._lock = threading.Lock()
        self._active: dict[str, ActiveRun] = {}

    def start_run(
        self,
        *,
        task_id: str,
        condition: str = "structured_report",
        budget: int | None = None,
        seed: int | None = None,
        pause_between_iterations: bool = True,
        push_to_github: bool | None = None,
        ignore_static_warnings: bool | None = None,
        code_model_override: dict[str, Any] | None = None,
        refinement_model_override: dict[str, Any] | None = None,
    ) -> ActiveRun:
        cfg = self.base_config.model_copy(deep=True)
        if budget is not None:
            cfg.experiment.iteration_budget = max(1, min(20, int(budget)))
        if push_to_github is not None:
            cfg.git.push_to_remote = bool(push_to_github)
        if ignore_static_warnings is not None:
            cfg.verifier.ignore_static_warnings = bool(ignore_static_warnings)

        if code_model_override:
            for k in ("provider", "model", "base_url", "temperature"):
                if code_model_override.get(k) not in (None, ""):
                    setattr(cfg.llm.code_agent, k, code_model_override[k])
        if refinement_model_override:
            for k in ("provider", "model", "base_url", "temperature"):
                if refinement_model_override.get(k) not in (None, ""):
                    setattr(cfg.llm.refinement_agent, k, refinement_model_override[k])

        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        task = load_task(tasks_dir, task_id)

        run_seed = (
            int(seed)
            if seed is not None
            else (cfg.experiment.seeds[0] if cfg.experiment.seeds else 42)
        )
        now = datetime.now(timezone.utc)
        run_id = (
            f"gui_{task.task_id}_{condition}_s{run_seed}_"
            f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        control = IterationControl(
            pause_between_iterations=pause_between_iterations,
            push_to_github=cfg.git.push_to_remote,
        )
        active = ActiveRun(
            run_id=run_id,
            task_id=task.task_id,
            task_name=task.name,
            condition=condition,
            seed=run_seed,
            budget=cfg.experiment.iteration_budget,
            push_to_github=cfg.git.push_to_remote,
            control=control,
        )

        with self._lock:
            self._active[run_id] = active

        thread = threading.Thread(
            target=self._run_worker,
            args=(cfg, task, active),
            name=f"run-{run_id}",
            daemon=True,
        )
        thread.start()
        return active

    def _run_worker(self, cfg: HarnessConfig, task: Any, active: ActiveRun) -> None:
        def _on_event(evt: dict[str, Any]) -> None:
            etype = evt.get("type", "")
            with active._event_cv:
                active.events.append(evt)
                if etype == "run_started":
                    if not active.control.is_cancelled:
                        active.status = "running"
                    active.git_branch = str(evt.get("git_branch", ""))
                    active.github_repo_url = str(evt.get("github_repo_url", ""))
                elif etype == "iteration_started":
                    if not active.control.is_cancelled:
                        active.status = "running"
                    active.pause_reason = ""
                    active.current_iteration = int(evt.get("iteration", active.current_iteration))
                elif etype == "phase_update":
                    if not active.control.is_cancelled:
                        active.status = "running"
                        active.current_phase = str(evt.get("phase", ""))
                        active.phase_message = str(evt.get("message", ""))
                    active.pause_reason = ""
                elif etype == "iteration_completed":
                    rec = dict(evt.get("record") or {})
                    rec["github_links"] = evt.get("github_links") or {}
                    rec["report_markdown"] = evt.get("report_markdown") or ""
                    rec["suspect_regions"] = evt.get("suspect_regions") or []
                    rec["feedback_sent"] = ""
                    rec["feedback_mode"] = (
                        "raw_test_output"
                        if active.condition == "baseline_raw"
                        else "refinement_agent"
                    )
                    active.iterations.append(rec)
                    active.current_phase = "iteration_done"
                    tok_note = (
                        " — TOKEN LIMIT HIT (model output was truncated)"
                        if rec.get("token_limit_hit")
                        else ""
                    )
                    active.phase_message = (
                        f"Iteration {rec.get('iteration')} complete "
                        f"({rec.get('tests_passed', 0)}/{rec.get('tests_total', 0)} tests passed){tok_note}."
                    )
                elif etype == "feedback_ready":
                    fb_iter = int(evt.get("iteration", 0))
                    fb_text = str(evt.get("feedback_text") or "")
                    fb_mode = str(evt.get("feedback_mode") or "")
                    fb_warns = list(evt.get("token_warnings") or [])
                    for it_rec in reversed(active.iterations):
                        if int(it_rec.get("iteration", 0)) == fb_iter:
                            it_rec["feedback_sent"] = fb_text
                            if fb_mode:
                                it_rec["feedback_mode"] = fb_mode
                            if fb_warns:
                                it_rec["token_limit_hit"] = True
                                existing = list(it_rec.get("token_limit_warnings") or [])
                                existing.extend(fb_warns)
                                it_rec["token_limit_warnings"] = existing
                            break
                elif etype == "waiting_for_user":
                    active.status = "waiting_for_user"
                    active.pause_reason = str(evt.get("pause_reason") or "review")
                    active.current_phase = "paused_for_review"
                    active.phase_message = str(evt.get("message", "Waiting for user..."))
                elif etype == "resumed_by_user":
                    active.status = "running"
                    active.pause_reason = ""
                    active.current_phase = "resumed"
                    active.phase_message = (
                        f"Resumed — starting Iteration {evt.get('next_iteration')}..."
                    )
                elif etype == "run_completed":
                    summary = evt.get("summary") or {}
                    active.summary = summary
                    active.pause_reason = ""
                    active.workspace_dir = str(summary.get("workspace_dir", ""))
                    active.results_dir = str(summary.get("results_dir", ""))
                    active.finished_at = str(
                        summary.get("finished_at") or datetime.now(timezone.utc).isoformat()
                    )
                    active.status = (
                        "stopped"
                        if summary.get("stop_reason") == "stopped_by_user"
                        else "completed"
                    )
                    active.current_phase = "finished"
                    active.phase_message = (
                        f"Run finished ({summary.get('stop_reason', 'done')})."
                    )
                active._event_cv.notify_all()

        try:
            sandbox = (
                self.sandbox_factory(cfg)
                if self.sandbox_factory is not None
                else DockerSandbox(cfg.sandbox)
            )
            controller = LoopController(
                cfg,
                sandbox=sandbox,
                code_mock_handler=self.code_mock_handler,
                refinement_mock_handler=self.refinement_mock_handler,
            )
            controller.run_task(
                task,
                condition_name=active.condition,
                seed=active.seed,
                run_id=active.run_id,
                push_override=active.push_to_github,
                on_event=_on_event,
                iteration_control=active.control,
            )
        except TokenLimitError as exc:
            with active._event_cv:
                active.status = "failed"
                active.error_kind = exc.kind
                active.error_title = exc.user_title
                active.error_advice = exc.user_advice
                active.error = (
                    f"{exc.user_title} (Iteration {exc.iteration}, {exc.agent_role} / "
                    f"{exc.provider}:{exc.model})\n\n{exc.user_advice}\n\n"
                    f"Provider error: {exc.raw_error}"
                )
                active.current_phase = "error"
                active.phase_message = (
                    f"{exc.user_title} on Iteration {exc.iteration} ({exc.model})."
                )
                active.finished_at = datetime.now(timezone.utc).isoformat()
                active.events.append(
                    {
                        "type": "run_failed",
                        "timestamp": active.finished_at,
                        "error_kind": exc.kind,
                        "error_title": exc.user_title,
                        "error_advice": exc.user_advice,
                        "error": active.error,
                    }
                )
                active._event_cv.notify_all()
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            classified = classify_token_error(exc, err_msg)
            with active._event_cv:
                active.status = "failed"
                if classified is not None:
                    kind, title, advice = classified
                    active.error_kind = kind
                    active.error_title = title
                    active.error_advice = advice
                    active.phase_message = f"{title} — {err_msg}"
                else:
                    active.error_kind = "error"
                    active.phase_message = err_msg
                active.error = f"{err_msg}\n{tb[-1500:]}"
                active.current_phase = "error"
                active.finished_at = datetime.now(timezone.utc).isoformat()
                active.events.append(
                    {
                        "type": "run_failed",
                        "timestamp": active.finished_at,
                        "error_kind": active.error_kind,
                        "error_title": active.error_title,
                        "error_advice": active.error_advice,
                        "error": err_msg,
                    }
                )
                active._event_cv.notify_all()

    def get_active(self, run_id: str) -> ActiveRun | None:
        with self._lock:
            return self._active.get(run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        active = self.get_active(run_id)
        if active is not None:
            return active.to_dict(include_events=True)
        return self._load_historical_run(run_id)

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        seen: set[str] = set()
        items: list[dict[str, Any]] = []

        with self._lock:
            active_list = list(self._active.values())

        for a in sorted(active_list, key=lambda x: x.started_at, reverse=True):
            seen.add(a.run_id)
            last_iter = a.iterations[-1] if a.iterations else {}
            s_obj = a.summary or {}
            items.append(
                {
                    "run_id": a.run_id,
                    "folder_name": Path(a.results_dir).name if a.results_dir else a.run_id,
                    "task_id": a.task_id,
                    "condition": a.condition,
                    "condition_display": (
                        CONDITIONS[a.condition].display_name
                        if a.condition in CONDITIONS
                        else a.condition
                    ),
                    "seed": a.seed,
                    "status": a.status,
                    "started_at": a.started_at,
                    "iterations_completed": len(a.iterations),
                    "budget": a.budget,
                    "succeeded": bool(s_obj.get("succeeded", last_iter.get("overall_passed", False))),
                    "functional_succeeded": bool(
                        s_obj.get("functional_succeeded", last_iter.get("functional_passed", False))
                    ),
                    "tests_passed": int(
                        s_obj.get("final_tests_passed", last_iter.get("tests_passed", 0))
                    ),
                    "tests_total": int(
                        s_obj.get("final_tests_total", last_iter.get("tests_total", 0))
                    ),
                    "final_findings_count": int(
                        s_obj.get("final_findings_count", last_iter.get("findings_count", 0))
                    ),
                    "token_limit_failures": int(
                        s_obj.get(
                            "token_limit_failures",
                            sum(1 for it in a.iterations if it.get("token_limit_hit"))
                            + (1 if a.error_kind in ("quota_exhausted", "context_length_exceeded") else 0),
                        )
                    ),
                    "error_kind": a.error_kind or str(s_obj.get("error_kind", "")),
                    "git_branch": a.git_branch,
                    "live": True,
                }
            )

        results_dir = self.base_config.resolve_path(self.base_config.paths.results_dir)
        historical: list[dict[str, Any]] = []
        for run_dir in discover_run_dirs(results_dir):
            try:
                summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            rid = str(summary.get("run_id", run_dir.name))
            if rid in seen:
                continue
            seen.add(rid)
            cond_name = str(summary.get("condition", ""))
            stop_reason = str(summary.get("stop_reason", ""))
            err_kind = str(summary.get("error_kind", ""))
            hist_status = (
                "failed"
                if err_kind or stop_reason in ("quota_exhausted", "context_length_exceeded")
                else ("stopped" if stop_reason == "stopped_by_user" else "completed")
            )
            historical.append(
                {
                    "run_id": rid,
                    "folder_name": run_dir.name,
                    "task_id": str(summary.get("task_id", "")),
                    "condition": cond_name,
                    "condition_display": (
                        CONDITIONS[cond_name].display_name
                        if cond_name in CONDITIONS
                        else cond_name
                    ),
                    "seed": int(summary.get("seed", 0)),
                    "status": hist_status,
                    "started_at": str(summary.get("started_at", "")),
                    "iterations_completed": int(summary.get("iterations_completed", 0)),
                    "succeeded": bool(summary.get("succeeded", False)),
                    "functional_succeeded": bool(summary.get("functional_succeeded", False)),
                    "tests_passed": int(summary.get("final_tests_passed", 0)),
                    "tests_total": int(summary.get("final_tests_total", 0)),
                    "final_findings_count": int(summary.get("final_findings_count", 0)),
                    "token_limit_failures": int(summary.get("token_limit_failures", 0)),
                    "error_kind": err_kind,
                    "git_branch": str(summary.get("git_branch", "")),
                    "live": False,
                }
            )
        historical.sort(key=lambda r: r.get("started_at", ""), reverse=True)
        items.extend(historical)
        return items[:limit]

    def continue_run(
        self,
        run_id: str,
        *,
        auto_continue: bool = False,
        ignore_plateau: bool = False,
    ) -> dict[str, Any]:
        active = self.get_active(run_id)
        if active is None:
            raise KeyError(f"Active run '{run_id}' not found.")
        with active._event_cv:
            effective_ignore_plateau = ignore_plateau or (
                auto_continue and active.pause_reason == "progress_plateau"
            )
            if active.status == "waiting_for_user":
                active.status = "running"
                active.pause_reason = ""
                active.current_phase = "resumed"
                active.phase_message = (
                    f"Resumed — starting Iteration {active.current_iteration + 1}..."
                )
            active.control.resume(
                auto_continue=auto_continue,
                ignore_plateau=effective_ignore_plateau,
            )
            active._event_cv.notify_all()
            return active.to_dict()

    def stop_run(self, run_id: str) -> dict[str, Any]:
        active = self.get_active(run_id)
        if active is None:
            raise KeyError(f"Active run '{run_id}' not found.")
        with active._event_cv:
            if active.status not in ("completed", "stopped", "failed"):
                active.status = "stopping"
                active.pause_reason = ""
                active.current_phase = "stopping"
                active.phase_message = "Stopping run — aborting active LLM/verification step..."
                active.events.append(
                    {
                        "type": "stop_requested",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "message": active.phase_message,
                    }
                )
            active._event_cv.notify_all()
            snapshot = active.to_dict()
        # Invoke cancel() outside _event_cv so abort hooks (e.g. closing active HTTP streams) never deadlock
        active.control.cancel()
        return snapshot

    def update_settings(
        self,
        run_id: str,
        *,
        pause: bool | None = None,
        push_to_github: bool | None = None,
    ) -> dict[str, Any]:
        active = self.get_active(run_id)
        if active is None:
            raise KeyError(f"Active run '{run_id}' not found.")
        with active._event_cv:
            if pause is not None:
                active.control.set_pause_between_iterations(bool(pause))
            if push_to_github is not None:
                active.push_to_github = bool(push_to_github)
                active.control.set_push_to_github(bool(push_to_github))
            active._event_cv.notify_all()
            return active.to_dict()

    def set_pause_setting(self, run_id: str, *, pause: bool) -> dict[str, Any]:
        return self.update_settings(run_id, pause=pause)

    def get_iteration_report(self, run_id: str, iteration: int) -> dict[str, Any] | None:
        run_data = self.get_run(run_id)
        if not run_data:
            return None
        for it in run_data.get("iterations", []):
            if int(it.get("iteration", 0)) == iteration:
                md = it.get("report_markdown") or ""
                if not md:
                    md_path = Path(it.get("report_md_path", ""))
                    if md_path.exists():
                        md = md_path.read_text(encoding="utf-8", errors="replace")
                return {
                    "iteration": iteration,
                    "record": it,
                    "markdown": md,
                }
        return None

    def list_workspace_files(self, run_id: str) -> dict[str, str]:
        run_data = self.get_run(run_id)
        if not run_data:
            return {}
        ws_str = run_data.get("workspace_dir") or ""
        if not ws_str:
            ws_str = str(
                self.base_config.resolve_path(self.base_config.paths.workspaces_dir)
                / run_id
            )
        ws = Path(ws_str)
        if not ws.exists():
            return {}
        files: dict[str, str] = {}
        skip = {".git", "reports", "__pycache__", ".pytest_cache", "data"}
        for p in sorted(ws.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ws)
            if rel.parts[0] in skip or rel.name == ".gitignore":
                continue
            try:
                files[rel.as_posix()] = p.read_text(encoding="utf-8")[:20000]
            except UnicodeDecodeError:
                continue
        return files

    def _load_historical_run(self, run_id: str) -> dict[str, Any] | None:
        results_dir = self.base_config.resolve_path(self.base_config.paths.results_dir)
        for run_dir in discover_run_dirs(results_dir):
            try:
                summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if str(summary.get("run_id", run_dir.name)) != run_id:
                continue

            remote = str(summary.get("git_remote_url", ""))
            branch = str(summary.get("git_branch", ""))
            iters_enriched: list[dict[str, Any]] = []
            for rec in summary.get("iterations") or []:
                it_num = int(rec.get("iteration", 0))
                links = build_github_links(
                    remote,
                    branch,
                    str(rec.get("commit_sha", "")),
                    it_num,
                    pushed=bool(rec.get("pushed_to_github", False)),
                )
                md = ""
                for candidate in (
                    run_dir / "iterations" / f"iter_{it_num:02d}" / "report.md",
                    run_dir / f"iteration_{it_num:02d}_report.md",
                ):
                    if candidate.exists():
                        md = candidate.read_text(encoding="utf-8", errors="replace")
                        break
                fb_text = ""
                for fb_candidate in (
                    run_dir / "iterations" / f"iter_{it_num:02d}" / "feedback_sent_to_code_agent.txt",
                    run_dir / f"iteration_{it_num:02d}_feedback.txt",
                ):
                    if fb_candidate.exists():
                        fb_text = fb_candidate.read_text(encoding="utf-8", errors="replace")
                        break
                cond_str = str(summary.get("condition", ""))
                enriched = dict(rec)
                enriched["github_links"] = links
                enriched["report_markdown"] = md
                enriched["feedback_sent"] = fb_text
                enriched["feedback_mode"] = (
                    "raw_test_output" if cond_str == "baseline_raw" else "refinement_agent"
                )
                iters_enriched.append(enriched)

            base_links = build_github_links(remote, branch, "", 0, pushed=False)
            stop_reason = str(summary.get("stop_reason", "completed"))
            err_kind = str(summary.get("error_kind", ""))
            err_title = str(summary.get("error_title", ""))
            err_advice = str(summary.get("error_advice", ""))
            err_msg = str(summary.get("error_message", "")) or None
            hist_status = (
                "failed"
                if err_kind or stop_reason in ("quota_exhausted", "context_length_exceeded")
                else ("stopped" if stop_reason == "stopped_by_user" else "completed")
            )
            return {
                "run_id": run_id,
                "task_id": str(summary.get("task_id", "")),
                "task_name": str(summary.get("task_id", "")),
                "condition": str(summary.get("condition", "")),
                "seed": int(summary.get("seed", 0)),
                "budget": len(iters_enriched),
                "push_to_github": True,
                "pause_between_iterations": False,
                "waiting_for_user": False,
                "status": hist_status,
                "started_at": summary.get("started_at"),
                "finished_at": summary.get("finished_at"),
                "current_iteration": len(iters_enriched),
                "current_phase": "error" if hist_status == "failed" else "finished",
                "phase_message": (
                    f"{err_title} ({stop_reason})"
                    if err_title
                    else f"Loaded historical run ({stop_reason})."
                ),
                "git_branch": branch,
                "github_repo_url": base_links.get("repo_url", ""),
                "workspace_dir": str(summary.get("workspace_dir", "")),
                "results_dir": str(run_dir),
                "folder_name": run_dir.name,
                "iterations": iters_enriched,
                "summary": summary,
                "error": err_msg,
                "error_kind": err_kind,
                "error_title": err_title,
                "error_advice": err_advice,
                "events": [],
            }
        return None

    def _find_completed_run_dir(self, run_id: str) -> Path | None:
        active = self.get_active(run_id)
        if active is not None and active.results_dir:
            p = Path(active.results_dir)
            if (p / "summary.json").exists():
                return p
        results_dir = self.base_config.resolve_path(self.base_config.paths.results_dir)
        for run_dir in discover_run_dirs(results_dir):
            if run_dir.name == run_id:
                return run_dir
            try:
                summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if str(summary.get("run_id", run_dir.name)) == run_id:
                return run_dir
        return None

    def compare_runs(self, run_a_id: str, run_b_id: str) -> dict[str, Any]:
        """Compute standardized side-by-side metrics and deltas for any two completed runs."""
        dir_a = self._find_completed_run_dir(run_a_id)
        if dir_a is None:
            raise KeyError(
                f"Completed run '{run_a_id}' not found (wait for the run to finish before comparing)."
            )
        dir_b = self._find_completed_run_dir(run_b_id)
        if dir_b is None:
            raise KeyError(
                f"Completed run '{run_b_id}' not found (wait for the run to finish before comparing)."
            )

        def _pack(rdir: Path) -> dict[str, Any]:
            m = compute_run_metrics(rdir)
            summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            links = build_github_links(
                str(summary.get("git_remote_url", "")),
                str(summary.get("git_branch", "")),
                "",
                0,
                pushed=any(bool(it.get("pushed_to_github")) for it in (summary.get("iterations") or [])),
            )
            cond_meta = CONDITIONS.get(m.condition)
            return {
                **m.to_dict(),
                "folder_name": rdir.name,
                "condition_display": cond_meta.display_name if cond_meta else m.condition,
                "github_branch_url": links.get("branch_url", ""),
                "github_repo_url": links.get("repo_url", ""),
                "trajectory": [
                    {
                        "iteration": int(it.get("iteration", 0)),
                        "tests_passed": int(it.get("tests_passed", 0)),
                        "tests_total": int(it.get("tests_total", 0)),
                        "findings_count": int(it.get("findings_count", 0)),
                        "static_findings_count": int(it.get("static_findings_count", 0)),
                        "security_findings_count": int(it.get("security_findings_count", 0)),
                        "coverage_percent": it.get("coverage_percent"),
                        "progress_score": float(it.get("progress_score", 0.0)),
                        "functional_passed": bool(it.get("functional_passed", False)),
                        "overall_passed": bool(it.get("overall_passed", False)),
                    }
                    for it in (summary.get("iterations") or [])
                ],
            }

        a = _pack(dir_a)
        b = _pack(dir_b)
        cov_delta = (
            round(float(a["final_coverage_percent"]) - float(b["final_coverage_percent"]), 2)
            if a["final_coverage_percent"] is not None and b["final_coverage_percent"] is not None
            else None
        )
        deltas = {
            "test_pass_rate": round(float(a["test_pass_rate"]) - float(b["test_pass_rate"]), 4),
            "tests_passed": int(a["tests_passed"]) - int(b["tests_passed"]),
            "functional_succeeded": int(bool(a["functional_succeeded"])) - int(bool(b["functional_succeeded"])),
            "succeeded": int(bool(a["succeeded"])) - int(bool(b["succeeded"])),
            "final_coverage_percent": cov_delta,
            "final_progress_score": round(
                float(a["final_progress_score"]) - float(b["final_progress_score"]), 4
            ),
            "remaining_findings": int(a["remaining_findings"]) - int(b["remaining_findings"]),
            "remaining_syntax_findings": int(a["remaining_syntax_findings"]) - int(b["remaining_syntax_findings"]),
            "remaining_static_findings": int(a["remaining_static_findings"]) - int(b["remaining_static_findings"]),
            "remaining_security_findings": int(a["remaining_security_findings"]) - int(b["remaining_security_findings"]),
            "regression_count": int(a["regression_count"]) - int(b["regression_count"]),
            "regression_rate": round(float(a["regression_rate"]) - float(b["regression_rate"]), 4),
            "iterations_completed": int(a["iterations_completed"]) - int(b["iterations_completed"]),
            "total_tokens": int(a["total_tokens"]) - int(b["total_tokens"]),
            "run_duration_sec": round(float(a["run_duration_sec"]) - float(b["run_duration_sec"]), 2),
        }
        return {"run_a": a, "run_b": b, "deltas": deltas}
