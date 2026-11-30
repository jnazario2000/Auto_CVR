"""Docker sandbox integration tests (run when Docker daemon + sandbox image are ready)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import load_config
from harness.graph.builder import build_knowledge_graph
from harness.graph.localizer import localize_faults
from harness.sandbox import DockerSandbox
from harness.task_loader import load_task
from harness.verifier.pipeline import VerificationPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _require_docker_sandbox():
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    sandbox = DockerSandbox(cfg.sandbox)
    ok, msg = sandbox.check_available()
    if not ok:
        pytest.skip(f"Docker sandbox unavailable: {msg}")
    return cfg, sandbox


def test_docker_sandbox_detects_syntax_static_security_and_test_failures(tmp_path: Path):
    cfg, sandbox = _require_docker_sandbox()

    # Build a small Flask project with an intentional Ruff warning, Bandit B105/B608, and failing test
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "app.py").write_text(
        "import os\n"
        "import subprocess\n"
        "\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        "\n"
        "def dangerous(cmd: str):\n"
        "    return subprocess.Popen(cmd, shell=True)\n",
        encoding="utf-8",
    )

    task_dir = tmp_path / "mini_task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "test_add.py").write_text(
        "from app import add\n"
        "def test_add_numbers():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    from harness.task_loader import TaskSpec

    task = TaskSpec(
        task_id="mini_task",
        name="Mini Docker Test",
        entrypoint="app.py",
        task_dir=task_dir,
        tests_root=task_dir / "tests",
        functional_test_relpath="tests",
    )

    pipeline = VerificationPipeline(cfg, sandbox)
    result = pipeline.run(proj, task)

    assert result.stage_by_name("syntax").passed is True
    assert result.stage_by_name("tests").passed is False
    assert result.tests_failed == 1
    assert any(f.tool == "ruff" for f in result.findings)
    assert any(f.tool == "bandit" for f in result.findings)
    assert result.test_line_coverage, "Per-test line coverage map should be populated from sandbox"

    kg = build_knowledge_graph(proj, result.test_line_coverage)
    suspects = localize_faults(kg, result, cfg.graph)
    assert suspects, "Fault localizer should identify suspect functions"
    assert suspects[0].file == "app.py"


def test_docker_sandbox_educollab_task_01_loads_and_runs_against_missing_code(tmp_path: Path):
    cfg, sandbox = _require_docker_sandbox()
    task = load_task(cfg.resolve_path(cfg.paths.tasks_dir), "task_01")

    empty_proj = tmp_path / "empty_educollab"
    empty_proj.mkdir()
    pipeline = VerificationPipeline(cfg, sandbox)
    result = pipeline.run(empty_proj, task)

    assert result.all_passed is False
    assert result.stage_by_name("syntax").passed is False
    assert result.stage_by_name("tests").skipped is True
