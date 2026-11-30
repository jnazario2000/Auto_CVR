"""End-to-end tests for Git workspace commits, LoopController stopping criteria,
baseline vs structured conditions, and metrics extraction (using fake sandbox + mock LLMs).
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.metrics import compute_run_metrics
from harness.config import HarnessConfig, ModelConfig
from harness.llm_client import LLMMessage
from harness.loop_controller import LoopController
from harness.sandbox import DockerSandbox, SandboxResult
from harness.task_loader import TaskSpec
from harness.workspace import WorkspaceManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeSandbox(DockerSandbox):
    """Deterministic fake sandbox simulating verifier commands without Docker daemon."""

    def __init__(self, config) -> None:
        super().__init__(config)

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
        app_file = workspace_dir / "app.py"
        app_text = app_file.read_text(encoding="utf-8") if app_file.exists() else ""
        is_fixed = "FIXED_BUG = True" in app_text

        cmd_str = " ".join(command)

        # Syntax check
        if "py_compile" in cmd_str:
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout=json.dumps({"files_checked": 1, "findings": []}),
                stderr="",
                timed_out=False,
                duration_sec=0.05,
            )

        # Ruff
        if command[0] == "ruff":
            findings = (
                []
                if is_fixed
                else [
                    {
                        "code": "F401",
                        "message": "unused import",
                        "filename": "/app/app.py",
                        "location": {"row": 1, "column": 1},
                    }
                ]
            )
            return SandboxResult(
                command=command,
                exit_code=0 if is_fixed else 1,
                stdout=json.dumps(findings),
                stderr="",
                timed_out=False,
                duration_sec=0.05,
            )

        # mypy
        if command[0] == "mypy":
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout="",
                stderr="",
                timed_out=False,
                duration_sec=0.05,
            )

        # Bandit
        if command[0] == "bandit":
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout=json.dumps({"results": []}),
                stderr="",
                timed_out=False,
                duration_sec=0.05,
            )

        # Pytest stage
        report_payload = {
            "tests": [
                {
                    "nodeid": "tests/test_demo.py::test_feature",
                    "outcome": "passed" if is_fixed else "failed",
                    "call": {
                        "duration": 0.02,
                        "longrepr": "" if is_fixed else 'File "/app/app.py", line 2, in handler\nAssertionError: broken',
                        "crash": {} if is_fixed else {"path": "/app/app.py", "lineno": 2, "message": "AssertionError: broken"},
                    },
                }
            ]
        }
        cov_payload = {"totals": {"percent_covered": 100.0 if is_fixed else 50.0}}
        cov_map = {"tests/test_demo.py::test_feature": {"app.py": [1, 2, 3]}}
        return SandboxResult(
            command=command,
            exit_code=0 if is_fixed else 1,
            stdout="1 passed" if is_fixed else "1 failed: AssertionError: broken",
            stderr="",
            timed_out=False,
            duration_sec=0.1,
            artifacts={
                "/artifacts/pytest_report.json": json.dumps(report_payload).encode("utf-8"),
                "/artifacts/coverage.json": json.dumps(cov_payload).encode("utf-8"),
                "/artifacts/test_coverage_map.json": json.dumps(cov_map).encode("utf-8"),
            },
        )


def _make_demo_task(tmp_path: Path) -> TaskSpec:
    tdir = tmp_path / "demo_task"
    (tdir / "tests").mkdir(parents=True)
    (tdir / "tests" / "test_demo.py").write_text("def test_feature(): pass\n", encoding="utf-8")
    return TaskSpec(
        task_id="demo_task",
        name="Demo App",
        entrypoint="app.py",
        requirements="Implement handler() cleanly.",
        task_dir=tdir,
        tests_root=tdir / "tests",
        functional_test_relpath="tests",
    )


def _make_test_config(tmp_path: Path) -> HarnessConfig:
    cfg = HarnessConfig()
    cfg.project_root = tmp_path
    cfg.paths.prompts_dir = str(PROJECT_ROOT / "harness" / "prompts")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.workspaces_dir = str(tmp_path / "workspaces")
    cfg.llm.code_agent = ModelConfig(provider="mock", model="mock-coder")
    cfg.llm.refinement_agent = ModelConfig(provider="mock", model="mock-refiner")
    cfg.git.enabled = True
    cfg.git.push_to_remote = False
    cfg.git.remote_url = "https://github.com/jnazario2000/ai_capstone_tests.git"
    cfg.experiment.iteration_budget = 4
    cfg.experiment.plateau_patience = 2
    return cfg


def test_structured_loop_converges_and_commits_reports(tmp_path: Path):
    cfg = _make_test_config(tmp_path)
    task = _make_demo_task(tmp_path)

    code_calls = 0
    refine_calls = 0

    def code_mock(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal code_calls
        code_calls += 1
        if code_calls == 1:
            return (
                "<<<FILE: app.py>>>\n"
                "import unused_mod\n"
                "def handler():\n"
                "    return False\n"
                "<<<END_FILE>>>\n"
            )
        assert "REPAIR_GUIDANCE_TOKEN" in messages[-1].content
        return (
            "<<<FILE: app.py>>>\n"
            "FIXED_BUG = True\n"
            "def handler():\n"
            "    return True\n"
            "<<<END_FILE>>>\n"
        )

    def refine_mock(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal refine_calls
        refine_calls += 1
        assert "Suspect #1" in messages[-1].content
        return "REPAIR_GUIDANCE_TOKEN: fix handler() in app.py and remove unused import."

    controller = LoopController(
        cfg,
        sandbox=FakeSandbox(cfg.sandbox),
        code_mock_handler=code_mock,
        refinement_mock_handler=refine_mock,
    )
    summary = controller.run_task(task, condition_name="structured_report", seed=7)

    assert summary.succeeded is True
    assert summary.stop_reason == "all_passed"
    assert summary.iterations_completed == 2
    assert code_calls == 2
    assert refine_calls == 1

    # Verify Git repo committed both iterations and embedded both reports
    repo_dir = Path(summary.workspace_dir)
    assert (repo_dir / ".git").exists()
    assert (repo_dir / "reports" / "iteration_01_report.json").exists()
    assert (repo_dir / "reports" / "iteration_02_report.md").exists()
    assert (repo_dir / "reports" / "iteration_01_graph.json").exists()

    ws = WorkspaceManager(repo_dir, cfg.git, branch_name=summary.git_branch)
    diff_text = ws.diff_iterations(1, 2)
    assert "FIXED_BUG = True" in diff_text

    # Verify metrics computation from results/
    run_dir = Path(cfg.paths.results_dir) / summary.run_id
    metrics = compute_run_metrics(run_dir)
    assert metrics.succeeded is True
    assert metrics.iterations_to_convergence == 2
    assert metrics.test_pass_rate == 1.0
    assert metrics.code_agent_tokens > 0
    assert metrics.refinement_agent_tokens > 0


def test_baseline_raw_skips_refinement_llm_and_hits_plateau(tmp_path: Path):
    cfg = _make_test_config(tmp_path)
    cfg.experiment.iteration_budget = 5
    cfg.experiment.plateau_patience = 2
    task = _make_demo_task(tmp_path)

    refine_calls = 0

    def code_mock_always_broken(messages: list[LLMMessage], meta: dict) -> str:
        return (
            "<<<FILE: app.py>>>\n"
            "import os\n"
            "def handler():\n"
            "    return False\n"
            "<<<END_FILE>>>\n"
        )

    def refine_mock(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal refine_calls
        refine_calls += 1
        return "should not be called"

    controller = LoopController(
        cfg,
        sandbox=FakeSandbox(cfg.sandbox),
        code_mock_handler=code_mock_always_broken,
        refinement_mock_handler=refine_mock,
    )
    summary = controller.run_task(task, condition_name="baseline_raw", seed=7)

    assert summary.succeeded is False
    assert summary.stop_reason == "progress_plateau"
    assert summary.iterations_completed == 3  # iter 1 sets best, iter 2 & 3 stagnant -> plateau
    assert refine_calls == 0  # baseline_raw never invokes refinement LLM
