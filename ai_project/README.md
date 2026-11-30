# Automatic Code Generation & Deterministic Verification Harness

A containerized two-agent code generation and refinement harness featuring a deterministic verification pipeline, AST + per-test coverage knowledge graph, multi-hop fault localization, structured iteration reports, and Git/GitHub version tracking.

Everything runs strictly inside Docker containers — **no local Python/tool installations required**.

## Architecture

- **`config.yaml`**: Single source of truth for models, providers, temperatures, token limits, iteration budget, plateau patience, timeouts, coverage targets, graph hop depth, seeds, sandbox resource limits, and Git/GitHub settings.
- **`tasks/task_01/`**: EduCollab Flask MVC v0 benchmark (`task_01.txt` with verbatim requirements + interface contract, `tests/functional_tests/`, and optional `tests/security_tests/`).
- **`harness/`**:
  - `llm_client.py`: Unified client for local (`ollama`, `openai_compatible`) and cloud (`openai`, `anthropic`, `google`) LLMs with retries, token accounting, and JSONL prompt/response logging.
  - `code_agent.py`: Builds initial/refinement prompts and extracts multi-file software from responses.
  - `refinement_agent.py`: **Pure refinement LLM** — consumes only the structured verification report and `prompts/repair_template.txt` (never sees raw source code unprompted).
  - `sandbox.py`: Executes untrusted code and verification tools in ephemeral, network-disabled, memory/CPU/PID-limited Docker containers (`ai-project-sandbox:latest`).
  - `workspace.py`: Writes generated code and iteration reports (`reports/iteration_XX_report.{json,md}`, `iteration_XX_graph.json`) to Git, commits/tags every iteration, and pushes to `https://github.com/jnazario2000/ai_capstone_tests.git`.
  - `verifier/`: Deterministic 4-stage pipeline (`stage_syntax.py`, `stage_static.py` [Ruff + mypy], `stage_tests.py` [pytest + per-test coverage], `stage_security.py` [Bandit + optional exploit tests]).
  - `graph/`: NetworkX code & coverage graph (`builder.py`) and multi-hop fault localizer (`localizer.py`).
  - `report/`: Pydantic v2 schema (`schema.py`), ranked JSON/Markdown generator (`generator.py`), and regression/fix diff engine (`diff.py`).
  - `loop_controller.py`: Shared generate-verify-localize-report-commit-refine loop with stopping criteria (`all_passed`, `budget_exhausted`, `progress_plateau`).
- **`experiments/`**: Shared condition interface (`conditions.py`: `baseline_raw`, `structured_report`, `structured_no_graph`), batch runner (`run_experiment.py`), metrics (`metrics.py`), and analysis/plotting (`analyze.py`).

## Quick Start (100% Docker)

1. **Copy environment template** (optional — add `GITHUB_TOKEN` to enable automatic pushes to GitHub):
   ```powershell
   cp .env.example .env
   ```

2. **Build both Docker images (harness + isolated sandbox)**:
   ```powershell
   docker compose --profile build-only build
   docker compose build
   ```

3. **Start the containerized local LLM (Ollama)**:
   ```powershell
   # CPU (default):
   docker compose up -d ollama
   # Or with NVIDIA GPU passthrough:
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
   ```

4. **Pull the default local coding model inside the Ollama container**:
   ```powershell
   docker compose exec ollama ollama pull qwen2.5-coder:3b
   ```

5. **Run environment health check (`doctor`)**:
   ```powershell
   docker compose run --rm --no-deps harness doctor
   ```

6. **Run the harness unit & Docker integration test suite inside the harness container**:
   ```powershell
   docker compose run --rm --no-deps --entrypoint pytest harness -vv tests/
   ```

7. **Test the harness on `task_01` (EduCollab)**:
   ```powershell
   # Run full verification-guided loop (commits & pushes to GitHub when GITHUB_TOKEN is set):
   docker compose run --rm --no-deps harness run --task task_01 --condition structured_report

   # Verify an existing project folder directly against EduCollab functional tests:
   docker compose run --rm --no-deps harness verify --task task_01 --project-dir /benchmark/1_Case_Study_EduCollab_benchmark/1_project_level_generated_artifacts/educollab_python_flask
   ```

8. **Run the Paired EduCollab Experiment (`with_verification` -> `without_verification`)**:
   ```powershell
   docker compose run --rm --no-deps harness experiment --tasks task_01 --seeds 42 123 --budget 5
   ```
   See `experiments/README.md` for full details on the organized results directory (`tables/`, `plots/`, `EXPERIMENT_REPORT.md`, and per-iteration audit logs).

9. **Launch the Interactive Web GUI (100% Inside Docker)**:
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d gui
   # Then open http://localhost:8000 in your browser
   ```
   The GUI guides beginners through describing software & building `task.txt`, uploading/editing pytest tests, optionally invoking a **3rd unrelated LLM** (`llm.spec_enhancer`) to flesh out requirements and tests, and monitoring every iteration with clickable GitHub links and step-by-step Pause vs. Auto-Continue control.
   *(Use `--no-deps` or include `-f docker-compose.gpu.yml` once `ollama` is running so Compose doesn't recreate `ollama` without GPU passthrough.)*
