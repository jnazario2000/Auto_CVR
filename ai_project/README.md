# Automatic Code-Verify-Refine: Code Generation With Deterministic Verification Harness

A Docker-containerized two-agent code generation, deterministic verification, and iterative refinement harness with an interactive Web GUI, AST + per-test coverage knowledge graph, multi-hop fault localization, structured iteration reports, side-by-side baseline comparison, and automatic Git/GitHub snapshotting.

Everything executes inside Docker containers — **no local Python or verification tool installations are required**.

---

## Architecture Overview

- **[`config.yaml`](config.yaml)**: Single source of truth for LLM providers, models, temperatures, token limits, iteration budget (`iteration_budget: 7`), plateau patience, timeouts, coverage targets, graph hop depth, seeds, Docker sandbox limits, and Git/GitHub settings.
- **[`tasks/`](tasks/)**: Built-in benchmarks and custom tasks saved via the GUI:
  - `tasks/task_01/` — **EduCollab Flask MVC v0** benchmark (`task_01.txt` + `tests/functional_tests/`).
  - `tasks/task_02/` — **Lightweight Pac-Man CLI** benchmark (`task_02.txt` + 5 pytest suites covering movement, pellets, ghost collisions, power pellets/AI, and playable CLI/Windows `.bat` launcher).
- **[`harness/`](harness/)**:
  - `llm_client.py`: Unified streaming/retry client for Google Gemini (`google`), local Ollama (`ollama`), OpenAI (`openai`), Anthropic (`anthropic`), and OpenAI-compatible endpoints (`openai_compatible`), with per-call token accounting, JSONL audit logs (`llm_calls.jsonl`), instant mid-stream cancellation, and automatic detection of output truncation, context-window overflow, and API quota exhaustion (`TokenLimitError`).
  - `code_agent.py`: Builds initial and repair prompts, extracts multi-file projects (`<<<FILE: path>>> ... <<<END_FILE>>>`), guards against no-op or placeholder-stubbed overwrites, and flags truncated responses when output tokens run out.
  - `refinement_agent.py`: **Pure Refinement Agent** — consumes only the structured verification report and `prompts/repair_template.txt` (never raw source code), appends verbatim failing-test & finding evidence, and synthesizes prioritized repair prompts for the Code Generation Agent.
  - `spec_enhancer_agent.py`: Optional **3rd unrelated LLM** in the GUI to flesh out user requirements, interface contracts, and pytest suites before running the loop.
  - `sandbox.py`: Runs untrusted generated code and all verification tools inside ephemeral, network-disabled, memory/CPU/PID-limited Docker containers (`ai-project-sandbox:latest`).
  - `verifier/`: 4-stage deterministic pipeline:
    1. `stage_syntax.py` (`py_compile` + entrypoint import check)
    2. `stage_static.py` (`ruff` + `mypy`)
    3. `stage_tests.py` (`pytest` + per-test `coverage.py` line mapping + failing test context excerpts)
    4. `stage_security.py` (`bandit` + optional security exploit tests)
  - `graph/`: NetworkX AST + per-test coverage knowledge graph (`builder.py`) and multi-hop fault localizer (`localizer.py`).
  - `report/`: Pydantic v2 schema (`schema.py`), ranked JSON/Markdown report generator (`generator.py`), and iteration regression/fix diff engine (`diff.py`).
  - `workspace.py`: Commits generated code + reports to isolated per-run Git branches and optionally pushes every iteration to GitHub.
  - `loop_controller.py`: Shared outer loop supporting live SSE streaming, step-by-step review pauses, **plateau override** (continue anyway if progress stalls), immediate **Stop Run** cancellation, and token-limit alerts.
- **[`gui/`](gui/)**: Flask + Waitress web studio (`http://localhost:8000`) for building tasks, editing/uploading tests, launching runs **With** or **Without** the verification pipeline, inspecting exact agent feedback per iteration, and comparing any two runs side by side.
- **[`experiments/`](experiments/)**: Controlled comparison framework (`conditions.py`: `structured_report`, `baseline_raw`, `structured_no_graph`), batch runner (`run_experiment.py`), standardized metrics (`metrics.py`), and tables/charts generator (`analyze.py`).

---

## Quick Start (100% Docker)

Run all commands from inside `Auto_CVR/ai_project`:

1. **Create `.env` from the template** and add your LLM API key (e.g. `GEMINI_API_KEY` for the default Google Gemini config) and optional `GITHUB_TOKEN`:
   ```powershell
   cp .env.example .env
   ```
   Edit `.env` and fill in `GEMINI_API_KEY=...` (and `GITHUB_TOKEN=...` if you want automatic GitHub branch pushes).

2. **Build both Docker images (isolated sandbox + harness/GUI)**:
   ```powershell
   docker compose --profile build-only build
   docker compose build
   ```

3. **Start the Web GUI**:
   ```powershell
   docker compose up -d gui
   ```
   Open **http://localhost:8000** in your browser. The top-right status pills confirm Docker Sandbox readiness, your active LLM provider/model, and GitHub push readiness.

4. **Verify your setup (`doctor` & test suite)**:
   ```powershell
   # Environment & config check
   docker compose run --rm harness doctor

   # Run full unit + Docker sandbox integration test suite
   docker compose run --rm --entrypoint pytest harness -vv tests/
   ```

---

## How to Change the LLMs (`code_agent`, `refinement_agent`, `spec_enhancer`)

All LLMs are configured independently in **[`config.yaml`](config.yaml)** under the `llm:` section:

- **`llm.code_agent`** — Generates initial software (Iteration 1) and applies code fixes on subsequent iterations.
- **`llm.refinement_agent`** — Reads the deterministic verification report and synthesizes the repair prompt for `code_agent` (used in `structured_report` and `structured_no_graph` modes; skipped in `baseline_raw`).
- **`llm.spec_enhancer`** — Optional 3rd LLM used in GUI Step 2 to expand requirements and draft pytest tests (can also be overridden directly in the GUI dropdown).

You can use the **same model** for both coding and refinement, or **mix and match** different providers/models (for example, a stronger model for `code_agent` and a faster/cheaper model for `refinement_agent`).

### Applying Changes After Editing `config.yaml` or `.env`

- **If you only edited `config.yaml`**: restart the GUI container so it reloads the config:
  ```powershell
  docker compose restart gui
  ```
- **If you edited `.env`** (added or changed an API key or `GITHUB_TOKEN`): **force-recreate** the GUI container so Docker Compose injects the updated `.env` values:
  ```powershell
  docker compose up -d --force-recreate gui
  ```
- After restarting, refresh **http://localhost:8000** (`Ctrl+F5`) and confirm the top-right status pill displays your new provider and model.

### Provider Configuration Recipes

Copy any block below into `llm.code_agent`, `llm.refinement_agent`, and/or `llm.spec_enhancer` in `config.yaml`:

#### 1. Google Gemini API (AI Studio — Default)
Set `GEMINI_API_KEY=...` in `.env`, then configure in `config.yaml`:
```yaml
  code_agent:
    provider: "google"
    model: "gemini-3.5-flash-lite"   # Other options on AI Studio: gemini-3.5-flash, gemini-3.8-flash
    base_url: null
    temperature: 0.4
    max_tokens: 32768
    timeout_sec: 300
    max_retries: 5
    retry_backoff_sec: 4.0
    repair_prompt_max_chars: 120000
    extra_params:
      vertexai: false                # Keep false for Google AI Studio keys (even AQ.-prefixed keys)

  refinement_agent:
    provider: "google"
    model: "gemini-3.5-flash-lite"
    base_url: null
    temperature: 0.2
    max_tokens: 16384
    timeout_sec: 180
    max_retries: 5
    retry_backoff_sec: 4.0
    repair_prompt_max_chars: 120000
    extra_params:
      vertexai: false
```

#### 2. Local Ollama (Running on Host Machine — Recommended for Local Models)
1. Install Ollama on Windows/macOS/Linux and pull your desired model(s), e.g.:
   ```powershell
   ollama pull qwen2.5-coder:14b
   # Or larger coding models if your RAM/VRAM allows:
   ollama pull qwen3-coder:30b
   ```
2. Configure `config.yaml` to reach host Ollama via `host.docker.internal:11434`:
   ```yaml
  code_agent:
    provider: "ollama"
    model: "qwen2.5-coder:14b"
    base_url: "http://host.docker.internal:11434"
    temperature: 0.4
    max_tokens: 16384
    timeout_sec: 600
    max_retries: 3
    retry_backoff_sec: 3.0
    repair_prompt_max_chars: 60000
    extra_params:
      num_ctx: 32768                 # Raise context window so multi-file repair prompts don't truncate

  refinement_agent:
    provider: "ollama"
    model: "qwen2.5-coder:14b"
    base_url: "http://host.docker.internal:11434"
    temperature: 0.2
    max_tokens: 8192
    timeout_sec: 300
    max_retries: 3
    retry_backoff_sec: 3.0
    repair_prompt_max_chars: 60000
    extra_params:
      num_ctx: 32768
   ```
   - **Windows HDD tip**: If large Ollama models (>20 GB) are stored on a spinning HDD and time out during loading, set User environment variables `OLLAMA_LOAD_TIMEOUT=15m` and `OLLAMA_KEEP_ALIVE=30m` and restart the Ollama app.
   - **Optional bundled Docker Ollama**: If you prefer running Ollama inside Docker instead of on the host, start it with the opt-in profile and set `base_url: "http://ollama:11434"`:
     ```powershell
     docker compose --profile bundled-ollama up -d ollama
     # Or with NVIDIA GPU passthrough:
     docker compose --profile bundled-ollama -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
     docker compose exec ollama ollama pull qwen2.5-coder:7b
     ```

#### 3. OpenAI API
Set `OPENAI_API_KEY=...` in `.env`, then configure in `config.yaml`:
```yaml
  code_agent:
    provider: "openai"
    model: "gpt-4o"                  # Or gpt-4.1, gpt-4o-mini, etc.
    base_url: null
    temperature: 0.3
    max_tokens: 16384
    timeout_sec: 240
    max_retries: 4
    retry_backoff_sec: 3.0
    repair_prompt_max_chars: 120000
    extra_params: {}
```

#### 4. Anthropic Claude API
Set `ANTHROPIC_API_KEY=...` in `.env`, then configure in `config.yaml`:
```yaml
  code_agent:
    provider: "anthropic"
    model: "claude-sonnet-4-20250514"
    base_url: null
    temperature: 0.3
    max_tokens: 16384
    timeout_sec: 240
    max_retries: 4
    retry_backoff_sec: 3.0
    repair_prompt_max_chars: 120000
    extra_params: {}
```

#### 5. OpenAI-Compatible APIs (Groq, OpenRouter, LM Studio, vLLM)
Set `OPENAI_COMPATIBLE_API_KEY=...` in `.env` (or `"local"` for local servers), then configure in `config.yaml`:
```yaml
  code_agent:
    provider: "openai_compatible"
    model: "llama-3.3-70b-versatile"
    base_url: "https://api.groq.com/openai/v1"
    temperature: 0.3
    max_tokens: 8192
    timeout_sec: 180
    max_retries: 4
    retry_backoff_sec: 4.0
    repair_prompt_max_chars: 18000   # Keep lower for strict TPM caps (e.g. Groq free tier)
    extra_params: {}
```

---

## Using the Web GUI & Comparing With vs. Without the Pipeline

Open **http://localhost:8000**:

1. **Step 1 — Describe Software**: Load an existing benchmark (`task_01` EduCollab or `task_02` Lightweight Pac-Man) or create a new project from a preset.
2. **Step 2 — Tests & 3rd LLM Enhancer**: Inspect, edit, or upload pytest files, or run the optional 3rd LLM (`llm.spec_enhancer`) to strengthen requirements and tests.
3. **Step 3 — Run & Live GitHub Progress**:
   - **Verification Mode**:
     - **`With Verification Pipeline (Full Proposed System)`** (`structured_report`): Runs syntax, Ruff/mypy, pytest+coverage, and Bandit + AST/coverage Knowledge Graph + iteration diff -> Refinement Agent LLM. Stops when all 4 stages pass.
     - **`Without Verification Pipeline (Raw Tests Only — No Report / No Refinement)`** (`baseline_raw`): Control baseline. Sends **ONLY raw syntax/pytest stdout+stderr** back to the coding agent (no structured report, no knowledge graph, no Ruff/mypy/Bandit hints, no Refinement Agent). Post-hoc static/security checks still run silently for apples-to-apples quality measurement.
     - **`With Verification Pipeline (No Graph Ablation)`** (`structured_no_graph`): Runs the verification pipeline and Refinement Agent with Knowledge Graph localization disabled.
   - **Interactive Controls**:
     - Toggle **Pause after each iteration for review** live (before or during a run).
     - When progress plateaus, choose **Continue Anyway**, **Continue Automatically (Ignore Plateau)**, or **Stop Here**.
     - Click **Stop Run** at any point to abort an active LLM stream or Docker check immediately.
   - **Per-Iteration Auditability**:
     - Expand **`View Exact Feedback Sent to Code Agent`** on any iteration card to verify exactly what the coding agent received (Refinement Agent prompt vs. raw pytest output only).
     - Expand **`View Full Verification Report`** (or **`View Post-Hoc Evaluation Report`** in baseline mode) and click GitHub tree/commit/report links directly.
   - **Side-by-Side Comparison**:
     - Click **`Compare Two Runs (With vs. Without Pipeline)`** at the top of Step 3 to compare any two completed runs on test pass rate, full 4-stage pass/fail, remaining static/security findings, line coverage, regressions, iterations, token usage, and duration.

---

## CLI Usage & Batch Experiments

You can also run single tasks, standalone verifications, or multi-seed paired experiments from the command line:

```powershell
# Run a single task WITH the verification pipeline
docker compose run --rm harness run --task task_02 --condition structured_report --seed 42

# Run the same task WITHOUT the verification pipeline (raw baseline)
docker compose run --rm harness run --task task_02 --condition baseline_raw --seed 42

# Run a paired multi-seed experiment (auto-generates CSV/Markdown tables, 4 PNG charts, and EXPERIMENT_REPORT.md)
docker compose run --rm harness experiment --tasks task_02 --conditions with_verification without_verification --seeds 42 43 --budget 7

# Verify an existing project directory directly against a task's test suite
docker compose run --rm harness verify --task task_01 --project-dir /benchmark/1_Case_Study_EduCollab_benchmark/1_project_level_generated_artifacts/educollab_python_flask
```

See [`experiments/README.md`](experiments/README.md) for the complete experiment output directory layout (`tables/`, `plots/`, `EXPERIMENT_REPORT.md`).

---

## Troubleshooting Token Limits & Quotas

The harness and Web GUI automatically detect and surface three distinct token-limit failures:

| GUI Alert / Badge | What Happened | How to Fix |
|---|---|---|
| **`TOKEN LIMIT HIT`** (warning badge on an iteration card) | The model hit `max_tokens` (e.g. `finish_reason=MAX_TOKENS` / `length`) or cut off mid-file before closing `<<<END_FILE>>>`. | Increase `max_tokens` under `llm.code_agent` (or `llm.refinement_agent`) in `config.yaml`, or switch to a model with a higher output token limit, then run `docker compose restart gui`. |
| **`Prompt Exceeded Model Context Token Limit`** (red banner) | The prompt (spec + project files + feedback) exceeded the model's input context window or per-request TPM cap (`HTTP 400/413`). | Lower `repair_prompt_max_chars` in `config.yaml`, raise `extra_params.num_ctx` (for Ollama), or switch to a larger-context model. |
| **`Model Ran Out of API Tokens / Quota Exhausted`** (red banner) | The cloud provider returned `HTTP 429` / `RESOURCE_EXHAUSTED` / insufficient quota/credits. | Wait for your provider's rate/daily quota window to reset, switch `model:` in `config.yaml` (or switch to local Ollama), or put a different API key in `.env` and run `docker compose up -d --force-recreate gui`. |
