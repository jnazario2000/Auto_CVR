"""Tests for the 3rd-LLM SpecEnhancerAgent, IterationControl pause/resume gates,
GitHub iteration URL generation, and the Flask Web GUI endpoints.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

from gui.app import create_app
from harness.config import HarnessConfig, ModelConfig
from harness.llm_client import LLMClient, LLMMessage
from harness.loop_controller import build_github_links
from harness.sandbox import DockerSandbox, SandboxResult
from harness.spec_enhancer_agent import SpecEnhancementRequest, SpecEnhancerAgent

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GuiFakeSandbox(DockerSandbox):
    """Lightweight deterministic sandbox for testing GUI live runs & pause/resume."""

    def check_available(self) -> tuple[bool, str]:
        return True, "Fake sandbox ready"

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
        fixed = "PASS_ALL" in text
        cmd_str = " ".join(command)

        if "py_compile" in cmd_str:
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout=json.dumps({"files_checked": 1, "findings": []}),
                stderr="",
                timed_out=False,
                duration_sec=0.01,
            )
        if command[0] == "ruff":
            return SandboxResult(command=command, exit_code=0, stdout="[]", stderr="", timed_out=False, duration_sec=0.01)
        if command[0] == "mypy":
            return SandboxResult(command=command, exit_code=0, stdout="", stderr="", timed_out=False, duration_sec=0.01)
        if command[0] == "bandit":
            return SandboxResult(
                command=command,
                exit_code=0,
                stdout=json.dumps({"results": []}),
                stderr="",
                timed_out=False,
                duration_sec=0.01,
            )

        pytest_report = {
            "tests": [
                {
                    "nodeid": "tests/test_app.py::test_feature",
                    "outcome": "passed" if fixed else "failed",
                    "call": {
                        "duration": 0.01,
                        "longrepr": "" if fixed else 'File "/app/app.py", line 2, in greet\nAssertionError: wrong',
                        "crash": {} if fixed else {"path": "/app/app.py", "lineno": 2, "message": "AssertionError: wrong"},
                    },
                }
            ]
        }
        return SandboxResult(
            command=command,
            exit_code=0 if fixed else 1,
            stdout="1 passed" if fixed else "1 failed",
            stderr="",
            timed_out=False,
            duration_sec=0.02,
            artifacts={
                "/artifacts/pytest_report.json": json.dumps(pytest_report).encode("utf-8"),
                "/artifacts/coverage.json": json.dumps({"totals": {"percent_covered": 100.0 if fixed else 50.0}}).encode("utf-8"),
                "/artifacts/test_coverage_map.json": json.dumps({"tests/test_app.py::test_feature": {"app.py": [1, 2]}}).encode("utf-8"),
            },
        )


def test_build_github_links_formatting():
    links = build_github_links(
        "https://github.com/jnazario2000/ai_capstone_tests.git",
        "run/task_01/structured_report/r1",
        "abc1234",
        2,
        pushed=True,
    )
    assert links["repo_url"] == "https://github.com/jnazario2000/ai_capstone_tests"
    assert links["tree_url"] == "https://github.com/jnazario2000/ai_capstone_tests/tree/abc1234"
    assert links["commit_url"] == "https://github.com/jnazario2000/ai_capstone_tests/commit/abc1234"
    assert (
        links["report_url"]
        == "https://github.com/jnazario2000/ai_capstone_tests/blob/abc1234/reports/iteration_02_report.md"
    )

    unpushed = build_github_links(
        "https://github.com/jnazario2000/ai_capstone_tests.git",
        "run/b",
        "abc1234",
        1,
        pushed=False,
    )
    assert "tree_url" not in unpushed
    assert unpushed["repo_url"] == "https://github.com/jnazario2000/ai_capstone_tests"


def test_third_llm_spec_enhancer_agent(tmp_path: Path):
    def mock_enhancer(messages: list[LLMMessage], meta: dict) -> str:
        assert "Todo CLI" in messages[-1].content
        return (
            "<<<SUMMARY>>>\n"
            "- Added explicit JSON storage path and empty-title validation.\n"
            "- Added edge-case pytest tests for nonexistent task IDs.\n"
            "<<<END_SUMMARY>>>\n\n"
            "<<<REQUIREMENTS>>>\n"
            "Build a Todo CLI supporting add, list, and done commands with JSON persistence.\n"
            "<<<END_REQUIREMENTS>>>\n\n"
            "<<<INTERFACE_CONTRACT>>>\n"
            "main.py exports main(argv) -> int.\n"
            "<<<END_INTERFACE_CONTRACT>>>\n\n"
            "<<<DEPENDENCIES>>>\n\n<<<END_DEPENDENCIES>>>\n\n"
            "<<<SATISFACTION_CRITERIA>>>\n"
            "All CLI and edge-case tests pass.\n"
            "<<<END_SATISFACTION_CRITERIA>>>\n\n"
            "<<<TEST_FILE: tests/test_todo_cli.py>>>\n"
            "```python\n"
            "import main\n"
            "def test_add_todo():\n"
            "    assert main.main(['add', 'Buy milk']) == 0\n"
            "```\n"
            "<<<END_TEST_FILE>>>\n"
        )

    log_path = tmp_path / "enhancer.jsonl"
    client = LLMClient(
        ModelConfig(provider="mock", model="unrelated-3rd-llm"),
        log_path=log_path,
        mock_handler=mock_enhancer,
    )
    agent = SpecEnhancerAgent(
        client, PROJECT_ROOT / "harness" / "prompts" / "spec_enhancer.txt"
    )
    result = agent.enhance(
        SpecEnhancementRequest(
            software_type="CLI Tool",
            project_name="Todo CLI",
            entrypoint="main.py",
            raw_requirements="Make a simple todo app.",
        )
    )
    assert len(result.improvement_notes) == 2
    assert "JSON persistence" in result.enhanced_requirements
    assert "main(argv)" in result.enhanced_interface_contract
    assert "tests/test_todo_cli.py" in result.generated_tests
    assert "```" not in result.generated_tests["tests/test_todo_cli.py"]
    assert log_path.exists()


def _build_test_gui_app(tmp_path: Path):
    cfg = HarnessConfig()
    cfg.project_root = tmp_path
    cfg.paths.tasks_dir = str(tmp_path / "tasks")
    cfg.paths.prompts_dir = str(PROJECT_ROOT / "harness" / "prompts")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.workspaces_dir = str(tmp_path / "results" / "workspaces")
    cfg.llm.code_agent = ModelConfig(provider="mock", model="mock-coder")
    cfg.llm.refinement_agent = ModelConfig(provider="mock", model="mock-refiner")
    cfg.llm.spec_enhancer = ModelConfig(provider="mock", model="mock-3rd-llm")
    cfg.git.enabled = True
    cfg.git.push_to_remote = False

    calls = {"code": 0}

    def code_mock(messages: list[LLMMessage], meta: dict) -> str:
        calls["code"] += 1
        if calls["code"] == 1:
            return "<<<FILE: app.py>>>\ndef greet():\n    return 'bad'\n<<<END_FILE>>>\n"
        return "<<<FILE: app.py>>>\n# PASS_ALL\ndef greet():\n    return 'ok'\n<<<END_FILE>>>\n"

    def refine_mock(messages: list[LLMMessage], meta: dict) -> str:
        return "Fix greet() in app.py to return 'ok' and mark PASS_ALL."

    def enhancer_mock(messages: list[LLMMessage], meta: dict) -> str:
        return (
            "<<<SUMMARY>>>\n- Added edge-case tests.\n<<<END_SUMMARY>>>\n"
            "<<<REQUIREMENTS>>>\nEnhanced greeting app spec.\n<<<END_REQUIREMENTS>>>\n"
            "<<<INTERFACE_CONTRACT>>>\napp.py exposes greet().\n<<<END_INTERFACE_CONTRACT>>>\n"
            "<<<TEST_FILE: tests/test_enhanced.py>>>\ndef test_ok(): assert True\n<<<END_TEST_FILE>>>\n"
        )

    app = create_app(
        config_override=cfg,
        sandbox_factory=lambda c: GuiFakeSandbox(c.sandbox),
        code_mock_handler=code_mock,
        refinement_mock_handler=refine_mock,
        enhancer_mock_handler=enhancer_mock,
    )
    app.config.update(TESTING=True)
    return app, calls


def test_gui_task_creation_upload_and_3rd_llm_enhancement(tmp_path: Path):
    app, _ = _build_test_gui_app(tmp_path)
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/health").get_json()["docker_sandbox_ok"] is True
    assert len(client.get("/api/software-templates").get_json()["templates"]) >= 5

    # Call 3rd LLM enhancer
    enh = client.post(
        "/api/enhance-spec",
        json={
            "task_id": "task_gui_demo",
            "name": "Greeting App",
            "software_type": "python_library",
            "requirements": "Write greet().",
            "enhance_requirements": True,
            "enhance_tests": True,
        },
    )
    assert enh.status_code == 200
    enh_data = enh.get_json()
    assert enh_data["ok"] is True
    assert "tests/test_enhanced.py" in enh_data["generated_tests"]

    # Save task + tests
    save = client.post(
        "/api/tasks",
        json={
            "task_id": "task_gui_demo",
            "name": "Greeting App",
            "software_type": "python_library",
            "entrypoint": "app.py",
            "requirements": enh_data["enhanced_requirements"],
            "interface_contract": enh_data["enhanced_interface_contract"],
            "tests": enh_data["generated_tests"],
        },
    )
    assert save.status_code == 200
    assert "tests/test_enhanced.py" in save.get_json()["all_tests"]

    # Upload an additional test file
    up = client.post(
        "/api/tasks/task_gui_demo/tests/upload",
        data={"files": (io.BytesIO(b"def test_extra():\n    assert 1 == 1\n"), "test_extra.py")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 200
    assert "tests/test_extra.py" in up.get_json()["uploaded"]

    # Reload task and verify both tests exist
    loaded = client.get("/api/tasks/task_gui_demo").get_json()
    assert "tests/test_enhanced.py" in loaded["tests"]
    assert "tests/test_extra.py" in loaded["tests"]


def test_gui_live_run_pauses_before_next_iteration_and_resumes_cleanly(tmp_path: Path):
    app, calls = _build_test_gui_app(tmp_path)
    client = app.test_client()

    # Create task first
    client.post(
        "/api/tasks",
        json={
            "task_id": "task_pause_demo",
            "name": "Pause Demo",
            "entrypoint": "app.py",
            "requirements": "Implement greet().",
            "tests": {"tests/test_app.py": "def test_feature(): assert True\n"},
        },
    )

    # Start run with pause_between_iterations=True
    start_resp = client.post(
        "/api/runs",
        json={
            "task_id": "task_pause_demo",
            "condition": "structured_report",
            "budget": 3,
            "seed": 42,
            "pause_between_iterations": True,
            "push_to_github": False,
        },
    )
    assert start_resp.status_code == 201
    run_id = start_resp.get_json()["run"]["run_id"]

    # Poll until the loop finishes Iteration 1 and pauses BEFORE prompting code agent for Iteration 2
    deadline = time.time() + 10.0
    run_state = None
    while time.time() < deadline:
        run_state = client.get(f"/api/runs/{run_id}").get_json()["run"]
        if run_state["status"] == "waiting_for_user":
            break
        time.sleep(0.05)

    assert run_state is not None
    assert run_state["status"] == "waiting_for_user"
    assert len(run_state["iterations"]) == 1
    assert calls["code"] == 1  # Code agent NOT prompted for iteration 2 yet!

    # User inspects workspace files while paused
    files_resp = client.get(f"/api/runs/{run_id}/files").get_json()
    assert "app.py" in files_resp["files"]

    # User clicks Continue -> immediate response must already flip out of waiting_for_user
    cont = client.post(f"/api/runs/{run_id}/continue", json={"auto_continue": False})
    assert cont.status_code == 200
    cont_run = cont.get_json()["run"]
    assert cont_run["status"] == "running"
    assert cont_run["waiting_for_user"] is False

    deadline = time.time() + 10.0
    while time.time() < deadline:
        run_state = client.get(f"/api/runs/{run_id}").get_json()["run"]
        if run_state["status"] == "completed":
            break
        time.sleep(0.05)

    assert run_state["status"] == "completed"
    assert len(run_state["iterations"]) == 2
    assert run_state["summary"]["succeeded"] is True
    assert calls["code"] == 2


def test_gui_live_run_pauses_on_plateau_and_allows_user_to_continue(tmp_path: Path):
    cfg = HarnessConfig()
    cfg.project_root = tmp_path
    cfg.paths.tasks_dir = str(tmp_path / "tasks")
    cfg.paths.prompts_dir = str(PROJECT_ROOT / "harness" / "prompts")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.workspaces_dir = str(tmp_path / "results" / "workspaces")
    cfg.llm.code_agent = ModelConfig(provider="mock", model="mock-coder")
    cfg.llm.refinement_agent = ModelConfig(provider="mock", model="mock-refiner")
    cfg.experiment.plateau_patience = 2
    cfg.git.enabled = True
    cfg.git.push_to_remote = False

    calls = {"code": 0}

    def code_mock(messages: list[LLMMessage], meta: dict) -> str:
        calls["code"] += 1
        # Stay failing for iterations 1-3 (each slightly different so no-op retry doesn't fire),
        # then succeed on iteration 4 after the user overrides the plateau!
        if calls["code"] <= 3:
            return f"<<<FILE: app.py>>>\ndef greet():\n    return 'bad_{calls['code']}'\n<<<END_FILE>>>\n"
        return "<<<FILE: app.py>>>\n# PASS_ALL\ndef greet():\n    return 'ok'\n<<<END_FILE>>>\n"

    def refine_mock(messages: list[LLMMessage], meta: dict) -> str:
        return "Fix greet() in app.py to return 'ok' and mark PASS_ALL."

    app = create_app(
        config_override=cfg,
        sandbox_factory=lambda c: GuiFakeSandbox(c.sandbox),
        code_mock_handler=code_mock,
        refinement_mock_handler=refine_mock,
    )
    app.config.update(TESTING=True)
    client = app.test_client()

    client.post(
        "/api/tasks",
        json={
            "task_id": "task_plateau_demo",
            "name": "Plateau Demo",
            "entrypoint": "app.py",
            "requirements": "Implement greet().",
            "tests": {"tests/test_app.py": "def test_feature(): assert True\n"},
        },
    )

    # Auto-continue enabled, yet plateau must STILL pause and ask the user!
    start_resp = client.post(
        "/api/runs",
        json={
            "task_id": "task_plateau_demo",
            "condition": "structured_report",
            "budget": 5,
            "seed": 42,
            "pause_between_iterations": False,
            "push_to_github": False,
        },
    )
    assert start_resp.status_code == 201
    run_id = start_resp.get_json()["run"]["run_id"]

    deadline = time.time() + 10.0
    run_state = None
    while time.time() < deadline:
        run_state = client.get(f"/api/runs/{run_id}").get_json()["run"]
        if run_state["status"] == "waiting_for_user":
            break
        time.sleep(0.05)

    assert run_state is not None
    assert run_state["status"] == "waiting_for_user"
    assert run_state["pause_reason"] == "progress_plateau"
    assert len(run_state["iterations"]) == 3
    assert calls["code"] == 3

    # User chooses to continue past the plateau -> Iteration 4 runs and passes!
    cont = client.post(
        f"/api/runs/{run_id}/continue",
        json={"auto_continue": True, "ignore_plateau": True},
    )
    assert cont.status_code == 200
    cont_run = cont.get_json()["run"]
    assert cont_run["status"] == "running"
    assert cont_run["pause_reason"] == ""
    assert cont_run["ignore_plateau"] is True

    deadline = time.time() + 10.0
    while time.time() < deadline:
        run_state = client.get(f"/api/runs/{run_id}").get_json()["run"]
        if run_state["status"] == "completed":
            break
        time.sleep(0.05)

    assert run_state["status"] == "completed"
    assert len(run_state["iterations"]) == 4
    assert run_state["summary"]["succeeded"] is True
    assert calls["code"] == 4


def test_gui_stop_run_aborts_active_generation_immediately(tmp_path: Path):
    import threading

    cfg = HarnessConfig()
    cfg.project_root = tmp_path
    cfg.paths.tasks_dir = str(tmp_path / "tasks")
    cfg.paths.prompts_dir = str(PROJECT_ROOT / "harness" / "prompts")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.workspaces_dir = str(tmp_path / "results" / "workspaces")
    cfg.llm.code_agent = ModelConfig(provider="mock", model="mock-coder")
    cfg.llm.refinement_agent = ModelConfig(provider="mock", model="mock-refiner")
    cfg.git.enabled = True
    cfg.git.push_to_remote = False

    started_llm = threading.Event()
    unblock_llm = threading.Event()

    def slow_code_mock(messages: list[LLMMessage], meta: dict) -> str:
        started_llm.set()
        # Simulate a slow LLM call that only finishes when cancel fires (or timeout)
        unblock_llm.wait(timeout=5.0)
        return "<<<FILE: app.py>>>\ndef greet():\n    return 'never_written'\n<<<END_FILE>>>\n"

    app = create_app(
        config_override=cfg,
        sandbox_factory=lambda c: GuiFakeSandbox(c.sandbox),
        code_mock_handler=slow_code_mock,
    )
    app.config.update(TESTING=True)
    client = app.test_client()

    client.post(
        "/api/tasks",
        json={
            "task_id": "task_stop_demo",
            "name": "Stop Demo",
            "entrypoint": "app.py",
            "requirements": "Implement greet().",
            "tests": {"tests/test_app.py": "def test_feature(): assert True\n"},
        },
    )

    start_resp = client.post(
        "/api/runs",
        json={
            "task_id": "task_stop_demo",
            "condition": "structured_report",
            "budget": 5,
            "seed": 42,
            "pause_between_iterations": False,
            "push_to_github": False,
        },
    )
    assert start_resp.status_code == 201
    run_id = start_resp.get_json()["run"]["run_id"]

    # Register a cancel hook on the active run's IterationControl just like httpx.Client.close does
    assert started_llm.wait(timeout=5.0)
    active = app.extensions["run_manager"].get_active(run_id)
    assert active is not None
    active.control.register_cancel_hook(unblock_llm.set)

    # Clicking Stop mid-generation immediately flips status to "stopping" and invokes cancel hooks
    t0 = time.monotonic()
    stop_resp = client.post(f"/api/runs/{run_id}/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.get_json()["run"]["status"] in ("stopping", "stopped")

    deadline = time.time() + 5.0
    run_state = None
    while time.time() < deadline:
        run_state = client.get(f"/api/runs/{run_id}").get_json()["run"]
        if run_state["status"] == "stopped":
            break
        time.sleep(0.05)

    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"Stop Run took too long ({elapsed:.2f}s)"
    assert run_state is not None
    assert run_state["status"] == "stopped"
    assert run_state["error"] is None
    assert run_state["summary"]["stop_reason"] == "stopped_by_user"
    assert len(run_state["iterations"]) == 0  # Aborted before writing/verifying/committing!
