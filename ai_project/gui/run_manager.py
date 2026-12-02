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

from experiments.metrics import discover_run_dirs
from harness.config import HarnessConfig
from harness.llm_client import LLMMessage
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
        control = IterationControl(pause_between_iterations=pause_between_iterations)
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
                    active.iterations.append(rec)
                    active.current_phase = "iteration_done"
                    active.phase_message = (
                        f"Iteration {rec.get('iteration')} complete "
                        f"({rec.get('tests_passed', 0)}/{rec.get('tests_total', 0)} tests passed)."
                    )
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
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            with active._event_cv:
                active.status = "failed"
                active.error = f"{err_msg}\n{tb[-1500:]}"
                active.current_phase = "error"
                active.phase_message = err_msg
                active.finished_at = datetime.now(timezone.utc).isoformat()
                active.events.append(
                    {
                        "type": "run_failed",
                        "timestamp": active.finished_at,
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
            items.append(
                {
                    "run_id": a.run_id,
                    "task_id": a.task_id,
                    "condition": a.condition,
                    "seed": a.seed,
                    "status": a.status,
                    "started_at": a.started_at,
                    "iterations_completed": len(a.iterations),
                    "budget": a.budget,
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
            historical.append(
                {
                    "run_id": rid,
                    "task_id": str(summary.get("task_id", "")),
                    "condition": str(summary.get("condition", "")),
                    "seed": int(summary.get("seed", 0)),
                    "status": (
                        "stopped"
                        if summary.get("stop_reason") == "stopped_by_user"
                        else "completed"
                    ),
                    "started_at": str(summary.get("started_at", "")),
                    "iterations_completed": int(summary.get("iterations_completed", 0)),
                    "succeeded": bool(summary.get("succeeded", False)),
                    "tests_passed": int(summary.get("final_tests_passed", 0)),
                    "tests_total": int(summary.get("final_tests_total", 0)),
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

    def set_pause_setting(self, run_id: str, *, pause: bool) -> dict[str, Any]:
        active = self.get_active(run_id)
        if active is None:
            raise KeyError(f"Active run '{run_id}' not found.")
        active.control.set_pause_between_iterations(pause)
        return active.to_dict()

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
                enriched = dict(rec)
                enriched["github_links"] = links
                enriched["report_markdown"] = md
                iters_enriched.append(enriched)

            base_links = build_github_links(remote, branch, "", 0, pushed=False)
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
                "status": (
                    "stopped"
                    if summary.get("stop_reason") == "stopped_by_user"
                    else "completed"
                ),
                "started_at": summary.get("started_at"),
                "finished_at": summary.get("finished_at"),
                "current_iteration": len(iters_enriched),
                "current_phase": "finished",
                "phase_message": f"Loaded historical run ({summary.get('stop_reason', 'completed')}).",
                "git_branch": branch,
                "github_repo_url": base_links.get("repo_url", ""),
                "workspace_dir": str(summary.get("workspace_dir", "")),
                "results_dir": str(run_dir),
                "iterations": iters_enriched,
                "summary": summary,
                "error": None,
                "events": [],
            }
        return None
