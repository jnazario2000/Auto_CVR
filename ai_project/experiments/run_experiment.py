"""Controlled EduCollab Benchmark Experiment Runner.

WHAT THIS SCRIPT DOES (Step-by-Step):
-------------------------------------
Runs the paired comparison experiment specified in `instructions.txt`:
  1. First executes the EduCollab benchmark (`task_01`) **WITH** the deterministic
     verification pipeline (`structured_report` / `with_verification`).
  2. Next executes the exact same EduCollab benchmark **WITHOUT** the deterministic
     verification pipeline (`baseline_raw` / `without_verification`).
  3. Repeats cleanly across every configured seed in `config.yaml` (or `--seeds`),
     ensuring every single hyperparameter, prompt, test suite, and Docker sandbox limit
     is identical between conditions.
  4. Saves every artifact in a transparent, self-contained directory tree under
     `results/experiments/<experiment_id>/`, checkpointing `experiment_manifest.json`
     after each run so partial progress is never lost.
  5. Automatically invokes `experiments.analyze.analyze_experiment()` at the end to
     compute paired improvement deltas, CSV/Markdown tables, 4 comparison PNG charts,
     and the executive `EXPERIMENT_REPORT.md`.

USAGE (inside Docker — zero local installations):
-------------------------------------------------
  # Run default EduCollab paired experiment (with verification -> without verification):
  docker compose run --rm --no-deps --entrypoint python harness -m experiments.run_experiment

  # Run multi-seed experiment with custom budget and local commits only:
  docker compose run --rm --no-deps --entrypoint python harness -m experiments.run_experiment \
      --tasks task_01 --seeds 42 123 --budget 5 --no-push
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from experiments.analyze import analyze_experiment
from experiments.conditions import (
    DEFAULT_EXPERIMENT_CONDITIONS,
    get_condition,
)
from experiments.metrics import compute_run_metrics
from harness.config import HarnessConfig, load_config
from harness.llm_client import LLMMessage
from harness.loop_controller import LoopController
from harness.sandbox import DockerSandbox
from harness.task_loader import load_task


def _build_run_folder_name(order_idx: int, condition_label: str, seed: int) -> str:
    """Return a clean, sortable folder name such as `01_with_verification__seed_42`."""
    return f"{order_idx:02d}_{condition_label}__seed_{seed}"


def _write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_experiments(
    *,
    config_path: str | Path = "config.yaml",
    config_override: HarnessConfig | None = None,
    task_ids: list[str] | None = None,
    conditions: list[str] | None = None,
    seeds: list[int] | None = None,
    budget_override: int | None = None,
    experiment_id: str | None = None,
    no_push: bool = False,
    run_analysis: bool = True,
    sandbox: DockerSandbox | None = None,
    code_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
    refinement_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
) -> Path:
    """Execute the full controlled experiment and return the experiment directory path."""
    cfg = config_override or load_config(config_path)
    if budget_override is not None:
        cfg.experiment.iteration_budget = budget_override

    effective_tasks = task_ids or ["task_01"]
    raw_conditions = conditions or list(DEFAULT_EXPERIMENT_CONDITIONS)
    resolved_conditions = [get_condition(c) for c in raw_conditions]
    effective_seeds = seeds if seeds is not None else list(cfg.experiment.seeds)

    started_at = datetime.now(timezone.utc)
    exp_id = (
        experiment_id
        or f"{cfg.experiment.name}_{started_at.strftime('%Y%m%d_%H%M%S')}"
    )

    tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
    results_root = cfg.resolve_path(cfg.paths.results_dir)
    exp_dir = results_root / "experiments" / exp_id
    runs_root = exp_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    # 1. Freeze the exact configuration used for this entire experiment
    (exp_dir / "experiment_config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "experiment_id": exp_id,
        "started_at": started_at.isoformat(),
        "finished_at": None,
        "status": "running",
        "tasks": effective_tasks,
        "conditions": [
            {
                "order": idx,
                "name": c.name,
                "label": c.label,
                "display_name": c.display_name,
                "use_structured_report": c.use_structured_report,
                "use_knowledge_graph": c.use_knowledge_graph,
                "use_refinement_agent": c.use_refinement_agent,
                "stop_on_functional_pass": c.stop_on_functional_pass,
                "description": c.description,
            }
            for idx, c in enumerate(resolved_conditions, start=1)
        ],
        "seeds": effective_seeds,
        "iteration_budget": cfg.experiment.iteration_budget,
        "code_agent_model": f"{cfg.llm.code_agent.provider}:{cfg.llm.code_agent.model}",
        "refinement_agent_model": f"{cfg.llm.refinement_agent.provider}:{cfg.llm.refinement_agent.model}",
        "git_remote_url": cfg.git.remote_url,
        "push_enabled": (False if no_push else cfg.git.push_to_remote),
        "runs": [],
    }
    manifest_path = exp_dir / "experiment_manifest.json"
    _write_manifest(manifest_path, manifest)

    controller = LoopController(
        cfg,
        sandbox=sandbox,
        code_mock_handler=code_mock_handler,
        refinement_mock_handler=refinement_mock_handler,
    )

    total_planned = len(effective_tasks) * len(resolved_conditions) * len(effective_seeds)
    run_counter = 0

    print("=" * 78)
    print(f"[EXPERIMENT] {exp_id}")
    print(f"  Tasks:      {effective_tasks}")
    print(f"  Conditions: {[f'{c.label} ({c.name})' for c in resolved_conditions]}")
    print(f"  Seeds:      {effective_seeds}")
    print(f"  Budget:     {cfg.experiment.iteration_budget} iterations/run")
    print(f"  Output Dir: {exp_dir}")
    print("=" * 78, flush=True)

    # 2. Execute each task -> condition (WITH verification first, then WITHOUT) -> seed
    for task_id in effective_tasks:
        task = load_task(tasks_dir, task_id)
        for cond_idx, cond in enumerate(resolved_conditions, start=1):
            for seed in effective_seeds:
                run_counter += 1
                folder_name = _build_run_folder_name(cond_idx, cond.label, seed)
                run_output_dir = runs_root / task_id / folder_name
                run_id = f"{exp_id}__{task_id}__{cond.label}__s{seed}"
                ws_dir = (
                    cfg.resolve_path(cfg.paths.workspaces_dir)
                    / exp_id
                    / task_id
                    / folder_name
                )

                print(
                    f"\n[{run_counter}/{total_planned}] Starting task={task_id} | "
                    f"condition={cond.label} ({cond.name}) | seed={seed}",
                    flush=True,
                )

                try:
                    summary = controller.run_task(
                        task,
                        condition_name=cond.name,
                        seed=seed,
                        run_id=run_id,
                        push_override=False if no_push else None,
                        output_dir=run_output_dir,
                        workspace_dir=ws_dir,
                    )
                    # Immediately compute & save per-run metrics right next to summary.json
                    metrics = compute_run_metrics(run_output_dir)
                    (run_output_dir / "metrics.json").write_text(
                        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
                    )

                    manifest["runs"].append(
                        {
                            "order": run_counter,
                            "status": "completed",
                            "run_id": summary.run_id,
                            "task_id": task_id,
                            "condition": cond.name,
                            "condition_label": cond.label,
                            "seed": seed,
                            "run_dir": str(run_output_dir),
                            "workspace_dir": summary.workspace_dir,
                            "git_branch": summary.git_branch,
                            "stop_reason": summary.stop_reason,
                            "functional_succeeded": summary.functional_succeeded,
                            "succeeded": summary.succeeded,
                            "tests_passed": summary.final_tests_passed,
                            "tests_total": summary.final_tests_total,
                            "remaining_findings": summary.final_findings_count,
                            "iterations_completed": summary.iterations_completed,
                            "total_tokens": metrics.total_tokens,
                            "duration_sec": summary.duration_sec,
                        }
                    )
                    print(
                        f"  -> DONE ({summary.stop_reason}) | "
                        f"tests={summary.final_tests_passed}/{summary.final_tests_total} | "
                        f"findings={summary.final_findings_count} | "
                        f"iters={summary.iterations_completed} | "
                        f"tokens={metrics.total_tokens} | "
                        f"branch={summary.git_branch}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    # Record failure transparently without aborting remaining conditions/seeds
                    tb = traceback.format_exc()
                    run_output_dir.mkdir(parents=True, exist_ok=True)
                    (run_output_dir / "error.log").write_text(tb, encoding="utf-8")
                    manifest["runs"].append(
                        {
                            "order": run_counter,
                            "status": "failed",
                            "run_id": run_id,
                            "task_id": task_id,
                            "condition": cond.name,
                            "condition_label": cond.label,
                            "seed": seed,
                            "run_dir": str(run_output_dir),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    print(f"  -> ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

                # Checkpoint manifest after EVERY single run
                _write_manifest(manifest_path, manifest)

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    any_failed = any(r["status"] != "completed" for r in manifest["runs"])
    manifest["status"] = "completed_with_errors" if any_failed else "completed"
    _write_manifest(manifest_path, manifest)

    # 3. Automatically generate comparison tables, paired improvement deltas, plots, and report
    if run_analysis:
        report_path = analyze_experiment(exp_dir)
        manifest["report_path"] = str(report_path)
        _write_manifest(manifest_path, manifest)
        print("\n" + "=" * 78)
        print(f"[EXPERIMENT COMPLETE] Report: {report_path}")
        print(f"  Tables:   {exp_dir / 'tables'}")
        print(f"  Plots:    {exp_dir / 'plots'}")
        print(f"  Manifest: {manifest_path}")
        print("=" * 78, flush=True)

    return exp_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the controlled EduCollab benchmark experiment: "
            "WITH verification pipeline vs. WITHOUT verification pipeline."
        )
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to central config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["task_01"],
        help="Benchmark tasks to evaluate (default: task_01 = EduCollab).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_EXPERIMENT_CONDITIONS),
        help=(
            "Ordered conditions to run (default: structured_report baseline_raw). "
            "Aliases supported: with_verification, without_verification, no_graph."
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override experiment.seeds from config.yaml (e.g., --seeds 42 123 7).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Override experiment.iteration_budget from config.yaml.",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional custom folder name under results/experiments/.",
    )
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Commit iterations locally to Git without pushing branches to GitHub.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip automatic tables/plots/EXPERIMENT_REPORT.md generation after runs finish.",
    )
    args = parser.parse_args(argv)

    run_experiments(
        config_path=args.config,
        task_ids=args.tasks,
        conditions=args.conditions,
        seeds=args.seeds,
        budget_override=args.budget,
        experiment_id=args.experiment_id,
        no_push=args.no_push,
        run_analysis=not args.skip_analysis,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
