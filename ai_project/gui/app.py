"""Flask Web GUI backend for the Automatic Code Generation & Verification Harness.

Provides:
- Guided task builder writing structured `tasks/<task_id>/<task_id>.txt` files
- Software-type presets for inexperienced programmers
- In-browser pytest test editor + drag-and-drop file uploads
- Optional 3rd unrelated LLM (`SpecEnhancerAgent`) to flesh out sparse requirements & tests
- Live run launcher with real-time Server-Sent Events (SSE), clickable GitHub links on
  every iteration, and step-by-step Pause vs. Auto-Continue control.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import httpx
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from gui.run_manager import RunManager
from harness.config import HarnessConfig, ModelConfig, load_config
from harness.llm_client import LLMClient, LLMMessage
from harness.sandbox import DockerSandbox
from harness.spec_enhancer_agent import SpecEnhancementRequest, SpecEnhancerAgent
from harness.task_loader import load_task

TASK_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")

# Beginner-friendly software templates that pre-fill sensible environment & test defaults
SOFTWARE_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "web_app_flask",
        "title": "Web Application (Flask + SQLite)",
        "tagline": "Interactive website with HTML pages, JSON API, and local database.",
        "language": "python",
        "framework": "flask",
        "entrypoint": "app.py",
        "dependencies": "Flask==3.0.3, Werkzeug>=3.0.0",
        "satisfaction_criteria": "All functional pytest suites pass with zero syntax, static, or high-severity security issues.",
        "harness_instructions": (
            "1. Generate a clean, runnable multi-file Python 3.11+ Flask application (app.py, db.py, templates/, etc.).\n"
            "2. Do NOT generate files inside tests/ — the verification harness injects user tests in Docker.\n"
            "3. Keep code lint-clean (Ruff + mypy) and secure (parameterized SQL, safe uploads, no debug=True)."
        ),
        "starter_requirements": (
            "Describe what users should be able to do in your web app:\n"
            "- Pages / screens needed (e.g., home page, login, dashboard)\n"
            "- Data you want saved in SQLite (e.g., users, items, notes)\n"
            "- API endpoints under /api/... and expected behaviors"
        ),
        "starter_test_name": "tests/test_app.py",
        "starter_test_code": (
            "import app as app_module\n\n\n"
            "def test_home_page_loads():\n"
            "    app_module.app.config.update(TESTING=True)\n"
            "    with app_module.app.test_client() as client:\n"
            "        resp = client.get('/')\n"
            "        assert resp.status_code in (200, 302)\n"
        ),
    },
    {
        "id": "rest_api_flask",
        "title": "REST API / Backend Service",
        "tagline": "JSON endpoints with validation, persistence, and status codes.",
        "language": "python",
        "framework": "flask",
        "entrypoint": "app.py",
        "dependencies": "Flask==3.0.3",
        "satisfaction_criteria": "All REST API contract tests pass with proper HTTP status codes and zero critical findings.",
        "harness_instructions": (
            "1. Expose Flask application instance `app` in app.py with JSON endpoints.\n"
            "2. Validate request payloads cleanly and return JSON errors (400/404) instead of unhandled 500s.\n"
            "3. Do NOT modify or emit files inside tests/."
        ),
        "starter_requirements": (
            "Describe your API resources and endpoints:\n"
            "- Endpoints (GET / POST / PUT / DELETE) and JSON fields\n"
            "- Validation rules and error cases"
        ),
        "starter_test_name": "tests/test_api.py",
        "starter_test_code": (
            "import app as app_module\n\n\n"
            "def test_health_endpoint():\n"
            "    app_module.app.config.update(TESTING=True)\n"
            "    with app_module.app.test_client() as client:\n"
            "        resp = client.get('/api/health')\n"
            "        assert resp.status_code == 200\n"
        ),
    },
    {
        "id": "cli_tool",
        "title": "CLI Tool / Automation Script",
        "tagline": "Command-line utility using Python standard library (argparse).",
        "language": "python",
        "framework": "argparse",
        "entrypoint": "main.py",
        "dependencies": "",
        "satisfaction_criteria": "All CLI subcommand and edge-case tests pass with clean exit codes and zero lint/security errors.",
        "harness_instructions": (
            "1. Provide `main.py` with a callable `main(argv: list[str] | None = None) -> int` function.\n"
            "2. Use Python 3.11+ standard library only unless dependencies are listed.\n"
            "3. Return exit code 0 on success and non-zero on invalid arguments or errors."
        ),
        "starter_requirements": (
            "Describe your command-line tool:\n"
            "- Subcommands and flags (e.g. `add`, `list`, `done`)\n"
            "- Input/output format (stdout text, JSON, or file path)\n"
            "- Error handling for missing files or invalid flags"
        ),
        "starter_test_name": "tests/test_cli.py",
        "starter_test_code": (
            "import main\n\n\n"
            "def test_cli_help_or_basic_run(capsys):\n"
            "    exit_code = main.main([])\n"
            "    assert isinstance(exit_code, int)\n"
        ),
    },
    {
        "id": "python_library",
        "title": "Python Library / Module",
        "tagline": "Reusable classes, algorithms, or helper functions with clean APIs.",
        "language": "python",
        "framework": "stdlib",
        "entrypoint": "lib.py",
        "dependencies": "",
        "satisfaction_criteria": "All unit and edge-case tests pass with full type hints and zero static/security errors.",
        "harness_instructions": (
            "1. Implement well-typed functions/classes in `lib.py` (or a clean package).\n"
            "2. Include clear docstrings, input validation, and deterministic behavior.\n"
            "3. Do NOT emit files inside tests/."
        ),
        "starter_requirements": (
            "Describe the functions or classes you need:\n"
            "- Public function/class names and inputs/outputs\n"
            "- Edge cases (empty input, invalid types, boundary values)"
        ),
        "starter_test_name": "tests/test_lib.py",
        "starter_test_code": (
            "import lib\n\n\n"
            "def test_library_imports():\n"
            "    assert lib is not None\n"
        ),
    },
    {
        "id": "data_pipeline",
        "title": "Data Processing / CSV-JSON Pipeline",
        "tagline": "Parse, transform, validate, and summarize structured data files.",
        "language": "python",
        "framework": "stdlib",
        "entrypoint": "pipeline.py",
        "dependencies": "",
        "satisfaction_criteria": "All data transformation, malformed-row, and summary output tests pass cleanly.",
        "harness_instructions": (
            "1. Implement core processing functions in `pipeline.py`.\n"
            "2. Handle missing values, malformed rows, and empty input files gracefully.\n"
            "3. Keep dependencies minimal (Python csv/json/pathlib standard library)."
        ),
        "starter_requirements": (
            "Describe your input data and expected output:\n"
            "- Input format (CSV / JSON / JSONL) and columns/keys\n"
            "- Filtering, aggregation, or cleaning rules\n"
            "- Output file or return structure"
        ),
        "starter_test_name": "tests/test_pipeline.py",
        "starter_test_code": (
            "import pipeline\n\n\n"
            "def test_pipeline_imports():\n"
            "    assert pipeline is not None\n"
        ),
    },
    {
        "id": "custom",
        "title": "Custom Software",
        "tagline": "Define your own architecture, libraries, entrypoint, and tests.",
        "language": "python",
        "framework": "",
        "entrypoint": "app.py",
        "dependencies": "",
        "satisfaction_criteria": "All provided pytest tests pass with zero syntax, static, or critical security findings.",
        "harness_instructions": (
            "1. Build a complete, runnable Python 3.11+ project matching the requirements and interface contract.\n"
            "2. Do NOT generate files inside tests/."
        ),
        "starter_requirements": "",
        "starter_test_name": "tests/test_main.py",
        "starter_test_code": "def test_placeholder():\n    assert True\n",
    },
]


def render_task_txt(
    *,
    task_id: str,
    name: str,
    software_type: str,
    language: str,
    framework: str,
    entrypoint: str,
    dependencies: str,
    satisfaction_criteria: str,
    harness_instructions: str,
    requirements: str,
    interface_contract: str,
    test_dir: str,
    security_test_dir: str | None,
    test_files: list[str],
) -> str:
    """Serialize structured GUI inputs into the canonical `task.txt` format."""
    meta_lines = [
        f"task_id: {task_id}",
        f"name: {name}",
        f"software_type: {software_type}",
        f"language: {language or 'python'}",
        f"framework: {framework}",
        f"test_dir: {test_dir or 'tests'}",
    ]
    if security_test_dir:
        meta_lines.append(f"security_test_dir: {security_test_dir}")
    meta_lines.extend(
        [
            f"entrypoint: {entrypoint or 'app.py'}",
            f"dependencies: {dependencies}",
            f"satisfaction_criteria: {satisfaction_criteria}",
        ]
    )

    manifest_lines = ["functional_tests:"]
    for tf in sorted(test_files):
        manifest_lines.append(f"  - {tf}")

    sections = [
        "=== TASK_METADATA ===\n" + "\n".join(meta_lines),
        "=== HARNESS_INSTRUCTIONS ===\n" + (harness_instructions.strip() or "Generate clean, runnable Python code."),
        "=== REQUIREMENTS ===\n" + requirements.strip(),
        "=== INTERFACE_CONTRACT ===\n" + (interface_contract.strip() or "(Follow standard entrypoint and test imports.)"),
        "=== TEST_MANIFEST ===\n" + "\n".join(manifest_lines),
    ]
    return "\n\n".join(sections) + "\n"


def _sanitize_test_relpath(raw_path: str) -> str:
    clean = raw_path.strip().replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise ValueError(f"Unsafe test path: {raw_path}")
    if not clean.startswith("tests/"):
        clean = f"tests/{clean}"
    if not clean.endswith(".py"):
        clean = f"{clean}.py"
    return clean


def _detect_test_dir(test_paths: list[str], default_dir: str = "tests") -> str:
    if any(p.startswith("tests/functional_tests/") for p in test_paths):
        return "tests/functional_tests"
    return default_dir or "tests"


def create_app(
    config_path: str | Path = "config.yaml",
    *,
    config_override: HarnessConfig | None = None,
    sandbox_factory: Callable[[HarnessConfig], DockerSandbox] | None = None,
    code_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
    refinement_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
    enhancer_mock_handler: Callable[[list[LLMMessage], dict], str] | None = None,
) -> Flask:
    """Create and configure the Flask GUI application."""
    cfg = config_override or load_config(config_path)
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB upload limit

    run_manager = RunManager(
        cfg,
        sandbox_factory=sandbox_factory,
        code_mock_handler=code_mock_handler,
        refinement_mock_handler=refinement_mock_handler,
    )
    app.extensions["harness_config"] = cfg
    app.extensions["run_manager"] = run_manager

    # ------------------------------------------------------------------
    # Pages & Static Templates
    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template("index.html")

    # ------------------------------------------------------------------
    # System Health & Presets
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def api_health():
        sandbox = (
            sandbox_factory(cfg) if sandbox_factory else DockerSandbox(cfg.sandbox)
        )
        docker_ok, docker_msg = sandbox.check_available()

        ollama_models: list[str] = []
        ollama_ok = False
        ollama_url = (
            cfg.llm.code_agent.base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://ollama:11434"
        ).rstrip("/")
        if cfg.llm.code_agent.provider == "ollama" or cfg.llm.spec_enhancer.provider == "ollama":
            try:
                r = httpx.get(f"{ollama_url}/api/tags", timeout=3.0)
                if r.status_code == 200:
                    ollama_ok = True
                    ollama_models = [
                        str(m.get("name", ""))
                        for m in r.json().get("models", [])
                        if m.get("name")
                    ]
            except Exception:  # noqa: BLE001
                ollama_ok = False

        has_gh_token = bool(os.environ.get("GITHUB_TOKEN", "").strip())
        has_gemini_key = bool(
            (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        )
        return jsonify(
            {
                "docker_sandbox_ok": docker_ok,
                "docker_sandbox_message": docker_msg,
                "ollama_ok": ollama_ok,
                "ollama_url": ollama_url,
                "ollama_models": ollama_models,
                "gemini_key_set": has_gemini_key,
                "github_remote_url": cfg.git.remote_url,
                "github_token_set": has_gh_token,
                "defaults": {
                    "code_agent": {
                        "provider": cfg.llm.code_agent.provider,
                        "model": cfg.llm.code_agent.model,
                        "base_url": cfg.llm.code_agent.base_url,
                    },
                    "refinement_agent": {
                        "provider": cfg.llm.refinement_agent.provider,
                        "model": cfg.llm.refinement_agent.model,
                        "base_url": cfg.llm.refinement_agent.base_url,
                    },
                    "spec_enhancer": {
                        "provider": cfg.llm.spec_enhancer.provider,
                        "model": cfg.llm.spec_enhancer.model,
                        "base_url": cfg.llm.spec_enhancer.base_url,
                    },
                    "iteration_budget": cfg.experiment.iteration_budget,
                    "seed": cfg.experiment.seeds[0] if cfg.experiment.seeds else 42,
                    "pause_between_iterations": cfg.gui.default_pause_between_iterations,
                    "push_to_github": cfg.git.push_to_remote,
                    "ignore_static_warnings": cfg.verifier.ignore_static_warnings,
                },
            }
        )

    @app.get("/api/software-templates")
    def api_software_templates():
        return jsonify({"templates": SOFTWARE_TEMPLATES})

    # ------------------------------------------------------------------
    # Tasks & Tests Management (`tasks/<task_id>/`)
    # ------------------------------------------------------------------
    @app.get("/api/tasks")
    def api_list_tasks():
        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        tasks_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for entry in sorted(tasks_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            try:
                spec = load_task(tasks_dir, entry.name)
                tfiles = spec.collect_test_files()
                items.append(
                    {
                        "task_id": spec.task_id,
                        "name": spec.name,
                        "language": spec.language,
                        "framework": spec.framework,
                        "entrypoint": spec.entrypoint,
                        "test_count": len(tfiles),
                        "functional_test_relpath": spec.functional_test_relpath,
                    }
                )
            except Exception:  # noqa: BLE001
                continue
        return jsonify({"tasks": items})

    @app.get("/api/tasks/<task_id>")
    def api_get_task(task_id: str):
        if not TASK_ID_RE.match(task_id):
            return jsonify({"error": "Invalid task_id"}), 400
        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        try:
            spec = load_task(tasks_dir, task_id)
        except FileNotFoundError:
            return jsonify({"error": f"Task '{task_id}' not found"}), 404

        tests_dict: dict[str, str] = {}
        for rel, blob in spec.collect_test_files().items():
            tests_dict[rel] = blob.decode("utf-8", errors="replace")

        return jsonify(
            {
                "task_id": spec.task_id,
                "name": spec.name,
                "language": spec.language,
                "framework": spec.framework,
                "entrypoint": spec.entrypoint,
                "dependencies": ", ".join(spec.dependencies),
                "satisfaction_criteria": spec.satisfaction_criteria,
                "harness_instructions": spec.harness_instructions,
                "requirements": spec.requirements,
                "interface_contract": spec.interface_contract,
                "functional_test_relpath": spec.functional_test_relpath,
                "security_test_relpath": spec.security_test_relpath,
                "raw_text": spec.raw_text,
                "tests": tests_dict,
            }
        )

    @app.post("/api/tasks")
    def api_save_task():
        data = request.get_json(force=True, silent=True) or {}
        task_id = str(data.get("task_id", "")).strip()
        if not TASK_ID_RE.match(task_id):
            return jsonify(
                {
                    "error": "Task ID must be 1-64 characters using letters, numbers, '-' or '_' (e.g. task_02)."
                }
            ), 400

        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        task_dir = (tasks_dir / task_id).resolve()
        if not str(task_dir).startswith(str(tasks_dir.resolve())):
            return jsonify({"error": "Unsafe task path"}), 400
        task_dir.mkdir(parents=True, exist_ok=True)

        # Write provided test files cleanly into tasks/<task_id>/tests/...
        incoming_tests = data.get("tests")
        written_tests: list[str] = []
        if isinstance(incoming_tests, dict):
            for raw_rel, content in incoming_tests.items():
                try:
                    rel = _sanitize_test_relpath(str(raw_rel))
                except ValueError as exc:
                    return jsonify({"error": str(exc)}), 400
                dest = (task_dir / rel).resolve()
                if not str(dest).startswith(str(task_dir)):
                    return jsonify({"error": "Unsafe test file destination"}), 400
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(str(content), encoding="utf-8")
                written_tests.append(rel)

        # Discover all existing tests on disk so the manifest stays accurate
        all_tests: list[str] = []
        tests_root = task_dir / "tests"
        if tests_root.exists():
            for p in sorted(tests_root.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                all_tests.append(p.relative_to(task_dir).as_posix())

        test_dir = str(data.get("functional_test_relpath") or "").strip()
        if not test_dir:
            test_dir = _detect_test_dir(all_tests, default_dir="tests")
        sec_dir = str(data.get("security_test_relpath") or "").strip() or None
        if not sec_dir and (task_dir / "tests" / "security_tests").exists():
            sec_dir = "tests/security_tests"

        raw_override = str(data.get("raw_text_override") or "").strip()
        if raw_override:
            task_txt_content = raw_override + "\n"
        else:
            task_txt_content = render_task_txt(
                task_id=task_id,
                name=str(data.get("name") or task_id).strip(),
                software_type=str(data.get("software_type") or "custom").strip(),
                language=str(data.get("language") or "python").strip(),
                framework=str(data.get("framework") or "").strip(),
                entrypoint=str(data.get("entrypoint") or "app.py").strip(),
                dependencies=str(data.get("dependencies") or "").strip(),
                satisfaction_criteria=str(data.get("satisfaction_criteria") or "").strip(),
                harness_instructions=str(data.get("harness_instructions") or "").strip(),
                requirements=str(data.get("requirements") or "").strip(),
                interface_contract=str(data.get("interface_contract") or "").strip(),
                test_dir=test_dir,
                security_test_dir=sec_dir,
                test_files=all_tests,
            )

        txt_path = task_dir / f"{task_id}.txt"
        txt_path.write_text(task_txt_content, encoding="utf-8")
        return jsonify(
            {
                "ok": True,
                "task_id": task_id,
                "task_txt_path": str(txt_path),
                "written_tests": written_tests,
                "all_tests": all_tests,
                "task_txt": task_txt_content,
            }
        )

    @app.post("/api/tasks/<task_id>/tests/upload")
    def api_upload_test_files(task_id: str):
        if not TASK_ID_RE.match(task_id):
            return jsonify({"error": "Invalid task_id"}), 400
        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        task_dir = (tasks_dir / task_id).resolve()
        task_dir.mkdir(parents=True, exist_ok=True)

        uploaded = request.files.getlist("files")
        if not uploaded:
            return jsonify({"error": "No test files provided in 'files' field."}), 400

        saved: dict[str, str] = {}
        for fobj in uploaded:
            fname = Path(fobj.filename or "test_uploaded.py").name
            rel = _sanitize_test_relpath(fname)
            content = fobj.read().decode("utf-8", errors="replace")
            dest = (task_dir / rel).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            saved[rel] = content

        return jsonify({"ok": True, "uploaded": saved})

    @app.delete("/api/tasks/<task_id>/tests/<path:rel_path>")
    def api_delete_test_file(task_id: str, rel_path: str):
        if not TASK_ID_RE.match(task_id):
            return jsonify({"error": "Invalid task_id"}), 400
        tasks_dir = cfg.resolve_path(cfg.paths.tasks_dir)
        task_dir = (tasks_dir / task_id).resolve()
        try:
            clean = _sanitize_test_relpath(rel_path)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        target = (task_dir / clean).resolve()
        if not str(target).startswith(str(task_dir)):
            return jsonify({"error": "Unsafe path"}), 400
        if target.exists():
            target.unlink()
        return jsonify({"ok": True, "deleted": clean})

    # ------------------------------------------------------------------
    # 3rd Unrelated LLM: Spec & Test Enhancer
    # ------------------------------------------------------------------
    @app.post("/api/enhance-spec")
    def api_enhance_spec():
        data = request.get_json(force=True, silent=True) or {}
        enhancer_cfg: ModelConfig = cfg.llm.spec_enhancer.model_copy(deep=True)

        # Allow the user to pick any independent 3rd LLM right in the GUI
        if data.get("provider"):
            enhancer_cfg.provider = data["provider"]
        if data.get("model"):
            enhancer_cfg.model = str(data["model"]).strip()
        if data.get("base_url"):
            enhancer_cfg.base_url = str(data["base_url"]).strip()
        if data.get("temperature") is not None:
            enhancer_cfg.temperature = float(data["temperature"])

        log_path = (
            cfg.resolve_path(cfg.paths.results_dir) / "spec_enhancer_calls.jsonl"
        )
        llm = LLMClient(
            enhancer_cfg,
            log_path=log_path,
            mock_handler=enhancer_mock_handler,
        )
        prompts_dir = cfg.resolve_path(cfg.paths.prompts_dir)
        agent = SpecEnhancerAgent(llm, prompts_dir / "spec_enhancer.txt")

        req_obj = SpecEnhancementRequest(
            software_type=str(data.get("software_type") or "Python Application"),
            project_name=str(data.get("name") or data.get("task_id") or "Untitled Project"),
            language=str(data.get("language") or "python"),
            framework=str(data.get("framework") or ""),
            entrypoint=str(data.get("entrypoint") or "app.py"),
            dependencies=str(data.get("dependencies") or ""),
            satisfaction_criteria=str(data.get("satisfaction_criteria") or ""),
            raw_requirements=str(data.get("requirements") or ""),
            raw_interface_contract=str(data.get("interface_contract") or ""),
            existing_tests=data.get("tests") if isinstance(data.get("tests"), dict) else {},
            enhance_requirements=bool(data.get("enhance_requirements", True)),
            enhance_tests=bool(data.get("enhance_tests", True)),
        )

        try:
            result = agent.enhance(req_obj)
        except Exception as exc:  # noqa: BLE001
            return jsonify(
                {"error": f"3rd LLM enhancement failed ({type(exc).__name__}): {exc}"}
            ), 500

        return jsonify(
            {
                "ok": True,
                "provider": result.llm_response.provider,
                "model": result.llm_response.model,
                "tokens_used": result.llm_response.total_tokens,
                "latency_sec": result.llm_response.latency_sec,
                "improvement_notes": result.improvement_notes,
                "enhanced_requirements": result.enhanced_requirements,
                "enhanced_interface_contract": result.enhanced_interface_contract,
                "suggested_dependencies": result.suggested_dependencies,
                "suggested_satisfaction_criteria": result.suggested_satisfaction_criteria,
                "generated_tests": result.generated_tests,
            }
        )

    # ------------------------------------------------------------------
    # Live Runs: Start, Stream, Pause/Continue/Stop, Inspect Reports & Files
    # ------------------------------------------------------------------
    @app.post("/api/runs")
    def api_start_run():
        data = request.get_json(force=True, silent=True) or {}
        task_id = str(data.get("task_id") or "").strip()
        if not task_id:
            return jsonify({"error": "task_id is required"}), 400
        try:
            active = run_manager.start_run(
                task_id=task_id,
                condition=str(data.get("condition") or "structured_report"),
                budget=data.get("budget"),
                seed=data.get("seed"),
                pause_between_iterations=bool(
                    data.get(
                        "pause_between_iterations",
                        cfg.gui.default_pause_between_iterations,
                    )
                ),
                push_to_github=data.get("push_to_github"),
                ignore_static_warnings=data.get("ignore_static_warnings"),
                code_model_override=data.get("code_model_override"),
                refinement_model_override=data.get("refinement_model_override"),
            )
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "run": active.to_dict()}), 201

    @app.get("/api/runs")
    def api_list_runs():
        return jsonify({"runs": run_manager.list_runs()})

    @app.get("/api/runs/compare")
    def api_compare_runs():
        run_a = str(request.args.get("run_a") or "").strip()
        run_b = str(request.args.get("run_b") or "").strip()
        if not run_a or not run_b:
            return jsonify({"error": "Query parameters 'run_a' and 'run_b' are required."}), 400
        try:
            comparison = run_manager.compare_runs(run_a, run_b)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, **comparison})

    @app.get("/api/runs/<run_id>")
    def api_get_run(run_id: str):
        data = run_manager.get_run(run_id)
        if data is None:
            return jsonify({"error": f"Run '{run_id}' not found"}), 404
        return jsonify({"run": data})

    @app.get("/api/runs/<run_id>/stream")
    def api_stream_run(run_id: str):
        """Server-Sent Events stream pushing live iteration & pause updates to the browser."""
        active = run_manager.get_active(run_id)
        if active is None:
            hist = run_manager.get_run(run_id)
            if hist is None:
                return jsonify({"error": "Run not found"}), 404

            def _hist_stream():
                yield f"data: {json.dumps({'type': 'snapshot', 'run': hist})}\n\n"

            return Response(stream_with_context(_hist_stream()), mimetype="text/event-stream")

        def _live_stream():
            cursor = 0
            # Send full snapshot immediately so UI catches up cleanly
            yield f"data: {json.dumps({'type': 'snapshot', 'run': active.to_dict()})}\n\n"
            while True:
                with active._event_cv:
                    if cursor >= len(active.events):
                        if active.status in ("completed", "stopped", "failed"):
                            break
                        active._event_cv.wait(timeout=5.0)
                    pending = active.events[cursor:]
                    cursor = len(active.events)
                    done = active.status in ("completed", "stopped", "failed")
                    state_copy = active.to_dict()

                if pending:
                    for evt in pending:
                        yield f"data: {json.dumps({'type': 'event', 'event': evt, 'run': state_copy})}\n\n"
                else:
                    yield ": keepalive\n\n"
                if done:
                    break

        return Response(
            stream_with_context(_live_stream()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/<run_id>/continue")
    def api_continue_run(run_id: str):
        data = request.get_json(force=True, silent=True) or {}
        auto_cont = bool(data.get("auto_continue", False))
        ignore_plateau = bool(data.get("ignore_plateau", False))
        try:
            updated = run_manager.continue_run(
                run_id,
                auto_continue=auto_cont,
                ignore_plateau=ignore_plateau,
            )
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify({"ok": True, "run": updated})

    @app.post("/api/runs/<run_id>/stop")
    def api_stop_run(run_id: str):
        try:
            updated = run_manager.stop_run(run_id)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify({"ok": True, "run": updated})

    @app.post("/api/runs/<run_id>/settings")
    def api_update_run_settings(run_id: str):
        data = request.get_json(force=True, silent=True) or {}
        has_pause = "pause_between_iterations" in data
        has_push = "push_to_github" in data
        if not has_pause and not has_push:
            return (
                jsonify(
                    {
                        "error": "At least one of pause_between_iterations or push_to_github is required"
                    }
                ),
                400,
            )
        try:
            updated = run_manager.update_settings(
                run_id,
                pause=bool(data["pause_between_iterations"]) if has_pause else None,
                push_to_github=bool(data["push_to_github"]) if has_push else None,
            )
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify({"ok": True, "run": updated})

    @app.get("/api/runs/<run_id>/iterations/<int:iteration>/report")
    def api_get_iteration_report(run_id: str, iteration: int):
        rep = run_manager.get_iteration_report(run_id, iteration)
        if rep is None:
            return jsonify({"error": "Iteration report not found"}), 404
        return jsonify(rep)

    @app.get("/api/runs/<run_id>/files")
    def api_get_run_files(run_id: str):
        return jsonify({"files": run_manager.list_workspace_files(run_id)})

    return app


def main() -> None:
    cfg_path = os.environ.get("HARNESS_CONFIG", "config.yaml")
    cfg = load_config(cfg_path)
    app = create_app(cfg_path, config_override=cfg)
    from waitress import serve

    print(
        f"Starting AI Code Generation & Verification GUI at http://{cfg.gui.host}:{cfg.gui.port}",
        flush=True,
    )
    serve(app, host=cfg.gui.host, port=cfg.gui.port, threads=8)


if __name__ == "__main__":
    main()
