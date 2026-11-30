"""Typed configuration loader for config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ExperimentConfig(BaseModel):
    name: str = "educollab_harness"
    condition: Literal["baseline_raw", "structured_report", "structured_no_graph"] = (
        "structured_report"
    )
    seeds: list[int] = Field(default_factory=lambda: [42])
    iteration_budget: int = Field(default=5, ge=1)
    plateau_patience: int = Field(default=2, ge=1)
    plateau_min_delta: float = Field(default=0.001, ge=0.0)


class ModelConfig(BaseModel):
    provider: Literal[
        "ollama",
        "openai_compatible",
        "openai",
        "anthropic",
        "google",
        "mock",
    ] = "ollama"
    model: str = "qwen2.5-coder:3b"
    base_url: str | None = "http://ollama:11434"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, ge=64)
    timeout_sec: int = Field(default=300, ge=5)
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_sec: float = Field(default=2.0, ge=0.1)
    # Soft character budget for repair-iteration prompts (iter > 1) so multi-file
    # projects stay cleanly under provider per-request token limits (e.g. Groq 8K TPM).
    repair_prompt_max_chars: int = Field(default=21000, ge=4000)
    extra_params: dict[str, Any] = Field(default_factory=dict)


class LLMConfig(BaseModel):
    code_agent: ModelConfig = Field(default_factory=ModelConfig)
    refinement_agent: ModelConfig = Field(
        default_factory=lambda: ModelConfig(temperature=0.1, max_tokens=1536, timeout_sec=120)
    )
    spec_enhancer: ModelConfig = Field(
        default_factory=lambda: ModelConfig(temperature=0.3, max_tokens=4096, timeout_sec=180)
    )


class GuiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    default_pause_between_iterations: bool = True


class SandboxConfig(BaseModel):
    image: str = "ai-project-sandbox:latest"
    timeout_sec: int = Field(default=180, ge=5)
    per_test_timeout_sec: int = Field(default=30, ge=1)
    memory_limit: str = "1g"
    cpu_limit: str = "2.0"
    pids_limit: int = Field(default=256, ge=16)
    network_disabled: bool = True
    tmpfs_size: str = "128m"
    workdir: str = "/app"


class VerifierConfig(BaseModel):
    stop_on_syntax_failure: bool = True
    coverage_target: float = Field(default=0.70, ge=0.0, le=1.0)
    require_coverage_gate: bool = False
    fail_on_static_severity: Literal["error", "warning", "never"] = "error"
    ignore_static_warnings: bool = True
    fail_on_security_severity: Literal["high", "medium", "low", "never"] = "high"
    run_ruff: bool = True
    run_mypy: bool = True
    run_bandit: bool = True
    run_exploit_tests: bool = False
    ruff_args: list[str] = Field(
        default_factory=lambda: ["check", "--output-format", "json"]
    )
    mypy_args: list[str] = Field(
        default_factory=lambda: [
            "--ignore-missing-imports",
            "--no-error-summary",
            "--show-column-numbers",
            "--no-color-output",
        ]
    )
    bandit_args: list[str] = Field(
        default_factory=lambda: ["-r", "-f", "json", "-q"]
    )


class GraphConfig(BaseModel):
    hop_depth: int = Field(default=2, ge=0, le=6)
    top_k_suspects: int = Field(default=10, ge=1)
    max_context_neighbors: int = Field(default=15, ge=1)
    include_test_coverage_edges: bool = True


class ReportConfig(BaseModel):
    max_findings_in_prompt: int = Field(default=30, ge=1)
    max_traceback_chars: int = Field(default=2500, ge=200)
    include_diff: bool = True


class GitConfig(BaseModel):
    enabled: bool = True
    remote_url: str = "https://github.com/jnazario2000/ai_capstone_tests.git"
    push_to_remote: bool = True
    require_push: bool = False
    branch_prefix: str = "run"
    author_name: str = "AI Harness Bot"
    author_email: str = "harness@local.invalid"
    include_reports_in_repo: bool = True


class PathsConfig(BaseModel):
    tasks_dir: str = "tasks"
    results_dir: str = "results"
    workspaces_dir: str = "results/workspaces"
    prompts_dir: str = "harness/prompts"


class HarnessConfig(BaseModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    gui: GuiConfig = Field(default_factory=GuiConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    git: GitConfig = Field(default_factory=GitConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    project_root: Path = Field(default_factory=lambda: Path.cwd())

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()


def load_config(config_path: str | Path = "config.yaml") -> HarnessConfig:
    """Load config.yaml and apply safe environment variable overrides."""
    path = Path(config_path).resolve()
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw = loaded

    cfg = HarnessConfig.model_validate(raw)
    cfg.project_root = path.parent

    # Environment overrides for containerized deployment
    ollama_url = os.environ.get("OLLAMA_BASE_URL")
    if ollama_url:
        if cfg.llm.code_agent.provider == "ollama":
            cfg.llm.code_agent.base_url = ollama_url
        if cfg.llm.refinement_agent.provider == "ollama":
            cfg.llm.refinement_agent.base_url = ollama_url
        if cfg.llm.spec_enhancer.provider == "ollama":
            cfg.llm.spec_enhancer.base_url = ollama_url

    compat_url = os.environ.get("OPENAI_COMPATIBLE_BASE_URL")
    if compat_url:
        if cfg.llm.code_agent.provider == "openai_compatible" and not cfg.llm.code_agent.base_url:
            cfg.llm.code_agent.base_url = compat_url
        if cfg.llm.refinement_agent.provider == "openai_compatible" and not cfg.llm.refinement_agent.base_url:
            cfg.llm.refinement_agent.base_url = compat_url
        if cfg.llm.spec_enhancer.provider == "openai_compatible" and not cfg.llm.spec_enhancer.base_url:
            cfg.llm.spec_enhancer.base_url = compat_url

    sandbox_image = os.environ.get("SANDBOX_IMAGE")
    if sandbox_image:
        cfg.sandbox.image = sandbox_image

    git_remote = os.environ.get("GITHUB_REMOTE_URL")
    if git_remote:
        cfg.git.remote_url = git_remote
    git_author_name = os.environ.get("GIT_AUTHOR_NAME")
    if git_author_name:
        cfg.git.author_name = git_author_name
    git_author_email = os.environ.get("GIT_AUTHOR_EMAIL")
    if git_author_email:
        cfg.git.author_email = git_author_email

    return cfg
