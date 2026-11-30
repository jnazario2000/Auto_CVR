"""End-to-end tests for the controlled paired experiment pipeline:
conditions -> run_experiment -> organized results -> metrics -> paired deltas -> analyze/plots.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.analyze import analyze_experiment
from experiments.conditions import (
    DEFAULT_EXPERIMENT_CONDITIONS,
    get_condition,
    resolve_condition_name,
)
from experiments.metrics import compute_paired_improvement, load_all_run_metrics
from experiments.run_experiment import run_experiments
from harness.config import HarnessConfig, ModelConfig
from harness.llm_client import LLMMessage
from harness.sandbox import DockerSandbox, SandboxResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ExperimentFakeSandbox(DockerSandbox):
    """Simulates a realistic benchmark project with functional, static, and security defects.

    Code state markers embedded in generated `app.py`:
      - `FUNC_OK`   -> all 5 functional tests pass
      - `STATIC_OK` -> 0 Ruff / mypy findings (otherwise 2 Ruff errors)
      - `SEC_OK`    -> 0 Bandit findings (otherwise 1 HIGH Bandit finding)
    """

    def run(
        self,
        workspace_dir: Path,
        command: list[str],
        *,
        extra_files=None,
        collect_artifacts=None,
        timeout_sec=None,
        env=None,
    ) -> SandboxResult:
        app_path = workspace_dir / "app.py"
        text = app_path.read_text(encoding="utf-8") if app_path.exists() else ""
        func_ok = "FUNC_OK" in text
        static_ok = "STATIC_OK" in text
        sec_ok = "SEC_OK" in text
        cmd_str = " ".join(command)

        if "py_compile" in cmd_str:
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout=json.dumps({"files_checked": 1, "findings": []}),
                stderr="",
                timed_out=False,
                duration_sec=0.02,
            )

        if command[0] == "ruff":
            findings = (
                []
                if static_ok
                else [
                    {
                        "code": "F401",
                        "message": "unused import `os`",
                        "filename": "/app/app.py",
                        "location": {"row": 1, "column": 8},
                    },
                    {
                        "code": "F841",
                        "message": "local variable `tmp` is assigned to but never used",
                        "filename": "/app/app.py",
                        "location": {"row": 4, "column": 5},
                    },
                ]
            )
            return SandboxResult(
                command=command,
                exit_code=0 if static_ok else 1,
                stdout=json.dumps(findings),
                stderr="",
                timed_out=False,
                duration_sec=0.02,
            )

        if command[0] == "mypy":
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout="",
                stderr="",
                timed_out=False,
                duration_sec=0.02,
            )

        if command[0] == "bandit":
            results = (
                []
                if sec_ok
                else [
                    {
                        "filename": "./app.py",
                        "line_number": 8,
                        "test_id": "B201",
                        "test_name": "flask_debug_true",
                        "issue_severity": "HIGH",
                        "issue_confidence": "HIGH",
                        "issue_text": "Flask app run with debug=True.",
                    }
                ]
            )
            return SandboxResult(
                command=command,
                exit_code=0 if sec_ok else 1,
                stdout=json.dumps({"results": results}),
                stderr="",
                timed_out=False,
                duration_sec=0.02,
            )

        # Pytest stage: 5 functional tests mirroring EduCollab's 5 requirement suites
        tests_list = []
        for idx in range(1, 6):
            passed = func_ok or idx <= 2  # Iter 1 passes 2/5; after fix passes 5/5
            tests_list.append(
                {
                    "nodeid": f"tests/functional_tests/test_req_0{idx}.py::test_req_0{idx}",
                    "outcome": "passed" if passed else "failed",
                    "call": {
                        "duration": 0.01,
                        "longrepr": "" if passed else f'File "/app/app.py", line 5, in route_0{idx}\nAssertionError: req {idx} failed',
                        "crash": {} if passed else {"path": "/app/app.py", "lineno": 5, "message": f"AssertionError: req {idx} failed"},
                    },
                }
            )
        cov_pct = 84.0 if func_ok else 42.0
        cov_map = {
            t["nodeid"]: {"app.py": [1, 2, 3, 4, 5]} for t in tests_list
        }
        return SandboxResult(
            command=command,
            exit_code=0 if func_ok else 1,
            stdout="5 passed" if func_ok else "2 passed, 3 failed\nAssertionError: req 3 failed",
            stderr="",
            timed_out=False,
            duration_sec=0.05,
            artifacts={
                "/artifacts/pytest_report.json": json.dumps({"tests": tests_list}).encode("utf-8"),
                "/artifacts/coverage.json": json.dumps({"totals": {"percent_covered": cov_pct}}).encode("utf-8"),
                "/artifacts/test_coverage_map.json": json.dumps(cov_map).encode("utf-8"),
            },
        )


def test_condition_aliases_and_default_order():
    assert DEFAULT_EXPERIMENT_CONDITIONS == ["structured_report", "baseline_raw"]
    assert resolve_condition_name("with_verification") == "structured_report"
    assert resolve_condition_name("without_verification") == "baseline_raw"
    assert get_condition("with_verification").stop_on_functional_pass is False
    assert get_condition("without_verification").stop_on_functional_pass is True


def test_paired_educollab_experiment_generates_organized_results_tables_and_plots(tmp_path: Path):
    cfg = HarnessConfig()
    cfg.project_root = tmp_path
    cfg.paths.tasks_dir = str(PROJECT_ROOT / "tasks")
    cfg.paths.prompts_dir = str(PROJECT_ROOT / "harness" / "prompts")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.workspaces_dir = str(tmp_path / "results" / "workspaces")
    cfg.llm.code_agent = ModelConfig(provider="mock", model="mock-coder")
    cfg.llm.refinement_agent = ModelConfig(provider="mock", model="mock-refiner")
    cfg.git.enabled = True
    cfg.git.push_to_remote = False
    cfg.experiment.iteration_budget = 4
    cfg.experiment.plateau_patience = 2

    refinement_prompts_seen = 0

    def code_mock(messages: list[LLMMessage], meta: dict) -> str:
        user_text = messages[-1].content
        if not meta.get("has_feedback"):
            # Initial generation has functional, static, and security defects
            return (
                "<<<FILE: app.py>>>\n"
                "import os\n"
                "def route_03():\n"
                "    tmp = 1\n"
                "    return False\n"
                "<<<END_FILE>>>\n"
            )
        # If refinement prompt includes static & security fixes (from verification pipeline),
        # code agent resolves ALL defects; baseline raw pytest output only fixes functional tests!
        if "FIX_STATIC_AND_SECURITY" in user_text:
            return (
                "<<<FILE: app.py>>>\n"
                "# FUNC_OK STATIC_OK SEC_OK\n"
                "def route_03():\n"
                "    return True\n"
                "<<<END_FILE>>>\n"
            )
        # Baseline mode: verify the feedback section NEVER leaks Bandit/Ruff/graph findings
        feedback_section = user_text.split("## Feedback / Repair Instructions", 1)[1].lower()
        assert "bandit" not in feedback_section
        assert "ruff" not in feedback_section
        assert "b201" not in feedback_section
        assert "suspect #1" not in feedback_section
        return (
            "<<<FILE: app.py>>>\n"
            "# FUNC_OK\n"
            "import os\n"
            "def route_03():\n"
            "    tmp = 1\n"
            "    return True\n"
            "<<<END_FILE>>>\n"
        )

    def refine_mock(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal refinement_prompts_seen
        refinement_prompts_seen += 1
        assert "Verification Report" in messages[-1].content
        assert "B201" in messages[-1].content
        return "FIX_STATIC_AND_SECURITY: Fix route_03, remove unused imports, disable flask debug=True."

    exp_dir = run_experiments(
        config_override=cfg,
        task_ids=["task_01"],
        conditions=["with_verification", "without_verification"],
        seeds=[42, 123],
        experiment_id="educollab_paired_test",
        no_push=True,
        run_analysis=True,
        sandbox=ExperimentFakeSandbox(cfg.sandbox),
        code_mock_handler=code_mock,
        refinement_mock_handler=refine_mock,
    )

    # 1. Verify organized folder layout & order (01_with_verification before 02_without_verification)
    assert (exp_dir / "experiment_config.yaml").exists()
    assert (exp_dir / "experiment_manifest.json").exists()
    assert (exp_dir / "EXPERIMENT_REPORT.md").exists()

    with_s42 = exp_dir / "runs" / "task_01" / "01_with_verification__seed_42"
    without_s42 = exp_dir / "runs" / "task_01" / "02_without_verification__seed_42"
    assert (with_s42 / "summary.json").exists()
    assert (with_s42 / "metrics.json").exists()
    assert (with_s42 / "llm_calls.jsonl").exists()
    assert (with_s42 / "iterations" / "iter_01" / "feedback_sent_to_code_agent.txt").exists()
    assert (with_s42 / "iterations" / "iter_01" / "graph.json").exists()
    assert (without_s42 / "summary.json").exists()
    assert (without_s42 / "iterations" / "iter_01" / "feedback_sent_to_code_agent.txt").exists()
    assert not (without_s42 / "iterations" / "iter_01" / "graph.json").exists()

    # Baseline feedback must contain raw pytest output and NEVER leak Bandit/Ruff
    baseline_fb = (
        without_s42 / "iterations" / "iter_01" / "feedback_sent_to_code_agent.txt"
    ).read_text(encoding="utf-8")
    assert "RAW PYTEST STDOUT" in baseline_fb
    assert "B201" not in baseline_fb

    # Refinement agent called ONLY for with_verification (once per seed = 2 calls total)
    assert refinement_prompts_seen == 2

    # 2. Verify metrics & paired improvement calculations
    runs = load_all_run_metrics(exp_dir)
    assert len(runs) == 4
    paired = compute_paired_improvement(runs)
    assert paired["paired_count"] == 2
    assert paired["summary"]["mean_delta_full_verification_solve_rate"] == 1.0
    assert paired["summary"]["mean_delta_remaining_findings"] == -3.0
    assert paired["summary"]["mean_delta_remaining_static_findings"] == -2.0
    assert paired["summary"]["mean_delta_remaining_security_findings"] == -1.0

    # Baseline stopped cleanly once functional tests passed (2 iterations, not wasting budget)
    without_summary = json.loads((without_s42 / "summary.json").read_text(encoding="utf-8"))
    assert without_summary["stop_reason"] == "functional_tests_passed"
    assert without_summary["functional_succeeded"] is True
    assert without_summary["succeeded"] is False
    assert without_summary["final_static_findings_count"] == 2
    assert without_summary["final_security_findings_count"] == 1

    # 3. Verify CSV tables, Markdown tables, plots, and EXPERIMENT_REPORT.md
    tables_dir = exp_dir / "tables"
    plots_dir = exp_dir / "plots"
    for fname in (
        "per_run_metrics.csv",
        "per_iteration_trajectory.csv",
        "condition_summary.csv",
        "condition_summary.md",
        "paired_improvement.json",
        "paired_improvement.md",
    ):
        assert (tables_dir / fname).exists(), f"Missing table: {fname}"

    with (tables_dir / "per_run_metrics.csv").open(encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 4

    for pname in (
        "01_pass_rate_comparison.png",
        "02_findings_comparison.png",
        "03_iteration_trajectory.png",
        "04_efficiency_and_regressions.png",
    ):
        p = plots_dir / pname
        assert p.exists() and p.stat().st_size > 5000, f"Plot missing or empty: {pname}"

    report_md = (exp_dir / "EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
    assert "Paired Improvement Analysis" in report_md
    assert "With Verification Pipeline" in report_md
    assert "Without Verification Pipeline" in report_md
    assert "01_pass_rate_comparison.png" in report_md

    # Standalone re-analysis also succeeds cleanly
    reanalyzed = analyze_experiment(exp_dir)
    assert reanalyzed.exists()
