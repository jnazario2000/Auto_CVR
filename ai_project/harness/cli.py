"""Command-line interface for running and inspecting the verification-guided harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from harness.config import load_config
from harness.graph.builder import build_knowledge_graph
from harness.graph.localizer import localize_faults
from harness.loop_controller import LoopController
from harness.report.generator import generate_report, render_report_markdown
from harness.sandbox import DockerSandbox
from harness.task_loader import load_task
from harness.verifier.pipeline import VerificationPipeline


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sandbox = DockerSandbox(cfg.sandbox)
    ok_docker, msg_docker = sandbox.check_available()
    print(f"[Docker Sandbox] {'OK' if ok_docker else 'FAIL'}: {msg_docker}")

    # Check local Ollama connectivity if configured
    for role_name, mcfg in (
        ("code_agent", cfg.llm.code_agent),
        ("refinement_agent", cfg.llm.refinement_agent),
    ):
        if mcfg.provider == "ollama":
            base = (mcfg.base_url or "http://ollama:11434").rstrip("/")
            try:
                resp = httpx.get(f"{base}/api/tags", timeout=5.0)
                resp.raise_for_status()
                models = [m.get("name") for m in resp.json().get("models", [])]
                has_model = any(
                    m == mcfg.model or m.startswith(f"{mcfg.model}:") for m in models if m
                )
                status = "OK" if has_model else "WARN (model not pulled yet)"
                print(
                    f"[LLM {role_name}] {status}: ollama={base}, target='{mcfg.model}', installed={models}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[LLM {role_name}] FAIL: cannot reach ollama at {base}: {exc}")
        else:
            print(f"[LLM {role_name}] provider={mcfg.provider}, model={mcfg.model}")

    # Check task_01
    tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
    try:
        t = load_task(tasks_dir, "task_01")
        print(
            f"[Task task_01] OK: '{t.name}', {len(t.collect_test_files())} test file(s) found."
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[Task task_01] FAIL: {exc}")

    # Check GitHub token
    has_token = bool(os.environ.get("GITHUB_TOKEN", "").strip())
    print(
        f"[Git/GitHub] remote={cfg.git.remote_url}, push_enabled={cfg.git.push_to_remote}, "
        f"GITHUB_TOKEN={'SET' if has_token else 'NOT SET'}"
    )
    return 0 if ok_docker else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Run ONLY the deterministic verification pipeline + graph + report on an existing project."""
    cfg = load_config(args.config)
    tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
    task = load_task(tasks_dir, args.task)
    project_dir = Path(args.project_dir).resolve()
    if not project_dir.exists():
        print(f"Project directory does not exist: {project_dir}", file=sys.stderr)
        return 2

    sandbox = DockerSandbox(cfg.sandbox)
    pipeline = VerificationPipeline(cfg, sandbox)
    verification = pipeline.run(project_dir, task)

    kg = build_knowledge_graph(
        project_dir,
        verification.test_line_coverage,
        include_coverage_edges=cfg.graph.include_test_coverage_edges,
    )
    suspects = localize_faults(kg, verification, cfg.graph)
    report = generate_report(
        task_id=task.task_id,
        run_id="standalone_verify",
        condition="structured_report",
        seed=0,
        iteration=1,
        verification=verification,
        graph_summary=kg.summary,
        suspect_regions=suspects,
        report_config=cfg.report,
    )
    md = render_report_markdown(report, max_findings=cfg.report.max_findings_in_prompt)
    print(md)
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")
    return 0 if report.overall_passed else 1


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.budget is not None:
        cfg.experiment.iteration_budget = args.budget
    tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
    task = load_task(tasks_dir, args.task)
    controller = LoopController(cfg)
    push_override = False if args.no_push else None
    summary = controller.run_task(
        task,
        condition_name=args.condition,
        seed=args.seed,
        run_id=args.run_id,
        push_override=push_override,
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    return 0 if summary.succeeded else 1


def cmd_experiment(args: argparse.Namespace) -> int:
    from experiments.run_experiment import run_experiments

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Automatic code generation, deterministic verification, and refinement harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Docker sandbox, local LLM, tasks, and Git config.")
    p_doc.add_argument("--config", default="config.yaml")
    p_doc.set_defaults(func=cmd_doctor)

    p_ver = sub.add_parser("verify", help="Verify an existing project directory against a task.")
    p_ver.add_argument("--task", required=True, help="Task ID (e.g. task_01)")
    p_ver.add_argument("--project-dir", required=True, help="Path to Python project to verify")
    p_ver.add_argument("--config", default="config.yaml")
    p_ver.add_argument("--out", default=None, help="Optional path to write JSON report")
    p_ver.set_defaults(func=cmd_verify)

    p_run = sub.add_parser("run", help="Run the generate-verify-refine loop on a single task.")
    p_run.add_argument("--task", required=True, help="Task ID (e.g. task_01)")
    p_run.add_argument(
        "--condition",
        default=None,
        choices=["baseline_raw", "structured_report", "structured_no_graph"],
    )
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--budget", type=int, default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--no-push", action="store_true", help="Commit locally without pushing to GitHub")
    p_run.add_argument("--config", default="config.yaml")
    p_run.set_defaults(func=cmd_run)

    p_exp = sub.add_parser(
        "experiment",
        help="Run paired EduCollab experiment (with verification pipeline vs without) and generate report/plots.",
    )
    p_exp.add_argument("--config", default="config.yaml")
    p_exp.add_argument("--tasks", nargs="+", default=["task_01"])
    p_exp.add_argument(
        "--conditions",
        nargs="+",
        default=["structured_report", "baseline_raw"],
    )
    p_exp.add_argument("--seeds", nargs="+", type=int, default=None)
    p_exp.add_argument("--budget", type=int, default=None)
    p_exp.add_argument("--experiment-id", default=None)
    p_exp.add_argument("--no-push", action="store_true")
    p_exp.add_argument("--skip-analysis", action="store_true")
    p_exp.set_defaults(func=cmd_experiment)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
