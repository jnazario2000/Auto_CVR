"""Tests for config.yaml loading and EduCollab task_01 packaging."""

from __future__ import annotations

from pathlib import Path

from harness.config import load_config
from harness.task_loader import load_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_config_defaults():
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    valid_providers = {"ollama", "openai_compatible", "openai", "anthropic", "google"}
    assert cfg.llm.code_agent.provider in valid_providers
    assert cfg.llm.refinement_agent.provider in valid_providers
    assert cfg.llm.spec_enhancer.provider in valid_providers
    assert cfg.git.remote_url == "https://github.com/jnazario2000/ai_capstone_tests.git"
    assert cfg.git.include_reports_in_repo is True
    assert cfg.sandbox.network_disabled is True
    assert cfg.graph.hop_depth >= 1
    assert cfg.experiment.iteration_budget >= 1


def test_load_educollab_task_01():
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    task = load_task(cfg.resolve_path(cfg.paths.tasks_dir), "task_01")

    assert task.task_id == "task_01"
    assert "EduCollab" in task.name
    assert task.entrypoint == "app.py"
    assert "FR-A1" in task.requirements
    assert "DB_PATH" in task.interface_contract
    assert "admin123" in task.interface_contract

    test_files = task.collect_test_files()
    assert "tests/functional_tests/conftest.py" in test_files
    assert "tests/functional_tests/helpers.py" in test_files
    for idx in range(1, 6):
        matches = [k for k in test_files if f"test_requirement_0{idx}_" in k]
        assert len(matches) == 1, f"Missing requirement 0{idx} functional test"

    req_block = task.build_requirements_block()
    assert "## Interface Contract" in req_block
    assert "## Requirements" in req_block


def test_load_pacman_task_02():
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    task = load_task(cfg.resolve_path(cfg.paths.tasks_dir), "task_02")

    assert task.task_id == "task_02"
    assert "Pac-Man" in task.name
    assert task.entrypoint == "game.py"
    test_files = task.collect_test_files()
    assert len(test_files) == 5
    for idx in range(1, 6):
        assert any(f"test_0{idx}_" in k for k in test_files)
