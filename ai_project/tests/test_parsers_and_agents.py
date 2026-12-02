"""Tests for file extraction, verifier output parsers, LLM logging, and pure RefinementAgent."""

from __future__ import annotations

import json
from pathlib import Path

from harness.code_agent import extract_files_from_response
from harness.config import ModelConfig
from harness.llm_client import LLMClient, LLMMessage
from harness.refinement_agent import RefinementAgent
from harness.report.schema import (
    Finding,
    GraphSummary,
    IterationReport,
    StageResult,
    SuspectRegion,
    TestCaseResult,
)
from harness.task_loader import TaskSpec
from harness.verifier.stage_security import parse_bandit_json
from harness.verifier.stage_static import parse_mypy_output, parse_ruff_json
from harness.verifier.stage_tests import parse_coverage_json, parse_pytest_json_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_extract_files_primary_and_security_filters():
    text = """
Here is the app:
<<<FILE: app.py>>>
from flask import Flask
app = Flask(__name__)
<<<END_FILE>>>

<<<FILE: repos/users_repo.py>>>
class UsersRepo:
    pass
<<<END_FILE>>>

<<<FILE: ../evil.py>>>
print("escape")
<<<END_FILE>>>

<<<FILE: tests/functional_tests/test_hack.py>>>
assert True
<<<END_FILE>>>

<<<FILE: reports/fake.md>>>
nope
<<<END_FILE>>>
"""
    files = extract_files_from_response(text)
    assert set(files.keys()) == {"app.py", "repos/users_repo.py"}
    assert "Flask" in files["app.py"]


def test_extract_files_strips_accidental_markdown_fences_inside_delimiters():
    text = (
        "<<<FILE: app.py>>>\n"
        "```python\n"
        "from flask import Flask\n"
        "app = Flask(__name__)\n"
        "```\n"
        "<<<END_FILE>>>\n"
    )
    files = extract_files_from_response(text)
    assert files == {"app.py": "from flask import Flask\napp = Flask(__name__)"}


def test_code_agent_repair_prompt_respects_budget_and_prioritizes_suspects(tmp_path: Path):
    from harness.code_agent import CodeAgent

    captured: list[str] = []

    def mock_code(messages: list[LLMMessage], meta: dict) -> str:
        captured.append(messages[-1].content)
        return "<<<FILE: db.py>>>\nDB_PATH = 'data/app.db'\n<<<END_FILE>>>\n"

    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder", repair_prompt_max_chars=5000),
        mock_handler=mock_code,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(
        task_id="task_01",
        name="EduCollab",
        entrypoint="app.py",
        requirements="X" * 10000,
        interface_contract="db.py exports DB_PATH.",
        task_dir=tmp_path,
    )
    big_files = {
        "db.py": "from typing import Connection\nDB_PATH = 'data/app.db'\n",
        "app.py": "# large file\n" + ("def f(): pass\n" * 400),
        "repos/a.py": "A = 1\n" * 200,
        "repos/b.py": "B = 2\n" * 200,
    }
    res = agent.generate(
        task,
        iteration=2,
        current_files=big_files,
        feedback="Fix ImportError in db.py line 1",
        priority_files=["db.py"],
    )
    assert len(captured) == 1
    assert len(captured[0]) < 6500  # Strictly bounded well below Groq 8K TPM
    assert "from typing import Connection" in captured[0]  # Priority suspect included verbatim
    assert "Existing Workspace File Manifest" in captured[0]
    assert set(res.files.keys()) == set(big_files.keys())  # Unchanged files preserved!


def test_code_agent_strict_budget_when_top_suspect_is_oversized_and_preserves_feedback(tmp_path: Path):
    from harness.code_agent import CodeAgent

    captured_totals: list[int] = []
    captured_users: list[str] = []

    def mock_code(messages: list[LLMMessage], meta: dict) -> str:
        captured_totals.append(sum(len(m.content) for m in messages))
        captured_users.append(messages[-1].content)
        return "<<<FILE: game.py>>>\n# ok\n<<<END_FILE>>>\n"

    # Case 1: Top suspect alone exceeds files_budget -> must NOT overflow with trailing files
    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder", repair_prompt_max_chars=7000),
        mock_handler=mock_code,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(
        task_id="task_02",
        name="PacMan",
        entrypoint="game.py",
        interface_contract="PacManGame(level_map)",
        task_dir=tmp_path,
    )
    files = {
        "game.py": "def step():\n    x = 1\n" * 600,  # ~12,600 chars > files_budget
        "board.py": "BOARD = 1\n" * 400,  # ~4,000 chars
        "ai.py": "AI = 1\n" * 300,  # ~2,100 chars
    }
    agent.generate(
        task,
        iteration=2,
        current_files=files,
        feedback="Fix bug in game.py",
        priority_files=["game.py"],
    )
    assert captured_totals[-1] <= 7400  # Strictly bounded; never balloons past budget!
    assert "BOARD = 1" not in captured_users[-1]  # Lower-priority files omitted cleanly

    # Case 2: Standard 21,000 budget keeps 12k game.py AND 4,200-char feedback completely untruncated
    client2 = LLMClient(
        ModelConfig(provider="mock", model="mock-coder", repair_prompt_max_chars=21000),
        mock_handler=mock_code,
    )
    agent2 = CodeAgent(client2, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    long_feedback = "Section 1: fix step\n" + ("- detail line\n" * 280) + "FINAL_SECTION_MARKER"
    assert 3800 < len(long_feedback) < 5000
    normal_files = {
        "game.py": ("x = 1\n" * 1800) + "def run_cli():\n    return 'FINAL_SCORE'\n",
        "board.py": "BOARD = 1\n" * 400,
    }
    agent2.generate(
        task,
        iteration=2,
        current_files=normal_files,
        feedback=long_feedback,
        priority_files=["game.py"],
    )
    assert captured_totals[-1] <= 21400
    assert "FINAL_SCORE" in captured_users[-1]  # Bottom of game.py (run_cli) NOT truncated!
    assert "FINAL_SECTION_MARKER" in captured_users[-1]  # End of feedback NOT sliced off!
    assert "BOARD = 1" not in captured_users[-1]  # Untouched board.py is NOT padded into prompt!


def test_code_agent_sanitizes_nbsp_and_recovers_from_corrupted_placeholder_overwrite(tmp_path: Path):
    from harness.code_agent import CodeAgent

    # 1. Verify U+00A0 non-breaking spaces in .py files are normalized to ASCII spaces
    nbsp_resp = "<<<FILE: game.py>>>\ndef\u00a0foo():\n    return\u00a042\n<<<END_FILE>>>\n"
    extracted = extract_files_from_response(nbsp_resp)
    assert "\u00a0" not in extracted["game.py"]
    assert extracted["game.py"] == "def foo():\n    return 42"

    # 2. Verify corrupted/placeholder stub triggers 1 retry while keeping valid edits to other files
    calls = 0

    def mock_degenerating_then_fixed(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return (
                "<<<FILE: entities.py>>>\n"
                "class Ghost:\n"
                "    def __hash__(self):\n"
                "        return id(self)\n"
                "<<<END_FILE>>>\n"
                "<<<FILE: game.py>>>\n"
                "def step():\n"
                "    if pending &&? # placeholder\n"
                "        pass\n"
                "# (The rest of the file remains unchanged)\n"
                "<<<END_FILE>>>\n"
            )
        assert meta.get("corruption_retry") is True
        assert "game.py" in messages[-1].content
        return (
            "<<<FILE: game.py>>>\n"
            + ("def helper():\n    return 1\n" * 20)
            + "def step():\n    return 'FIXED'\n"
            + "<<<END_FILE>>>\n"
        )

    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder"),
        mock_handler=mock_degenerating_then_fixed,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(task_id="task_02", name="PacMan", entrypoint="game.py", task_dir=tmp_path)
    prev_files = {
        "entities.py": "class Ghost:\n    pass\n",
        "game.py": ("def helper():\n    return 1\n" * 20) + "def step():\n    return 'OLD'\n",
    }
    res = agent.generate(
        task,
        iteration=2,
        current_files=prev_files,
        feedback="Fix Ghost.__hash__ in entities.py and step() in game.py",
        priority_files=["game.py", "entities.py"],
    )
    assert calls == 2  # Automatic single corruption recovery retry ran
    assert "__hash__" in res.files["entities.py"]  # Valid edit from pass 1 preserved!
    assert "return 'FIXED'" in res.files["game.py"]  # Repaired game.py saved!


def test_llm_client_formats_http_error_body():
    import httpx
    from harness.llm_client import _format_llm_exception

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(
        413,
        request=req,
        text='{"error":{"message":"Request too large for model: Limit 8000, Requested 8412"}}',
    )
    exc = httpx.HTTPStatusError("413 Payload Too Large", request=req, response=resp)
    formatted = _format_llm_exception(exc)
    assert "413" in formatted
    assert "Limit 8000, Requested 8412" in formatted


def test_extract_mentioned_files_matches_module_prefixes_and_iter1_entrypoint_continuation(tmp_path: Path):
    from harness.code_agent import CodeAgent, _extract_mentioned_files

    files = {"ai.py": "", "board.py": "", "entities.py": "", "game.py": ""}
    fb = (
        "1. Fix `game.PacManGame.step` collision.\n"
        "2. Fix `board.Board.__init__` parsing.\n"
        "3. Remove unused import in `entities.py`.\n"
    )
    assert _extract_mentioned_files(fb, files) == ["game.py", "board.py", "entities.py"]

    calls = 0

    def mock_partial_then_entrypoint(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return "<<<FILE: board.py>>>\nclass Board: pass\n<<<END_FILE>>>\n"
        assert meta.get("missing_entrypoint_continuation") is True
        assert "game.py" in messages[-1].content
        return "<<<FILE: game.py>>>\nfrom board import Board\n<<<END_FILE>>>\n"

    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder"),
        mock_handler=mock_partial_then_entrypoint,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(task_id="task_02", name="PacMan", entrypoint="game.py", task_dir=tmp_path)
    res = agent.generate(task, iteration=1)
    assert calls == 2
    assert set(res.files.keys()) == {"board.py", "game.py"}


def test_pytest_parser_attaches_test_context_for_failed_assertions():
    test_src = (
        "def test_other():\n"
        "    assert True\n"
        "\n"
        "def test_two_collisions():\n"
        "    g = setup()\n"
        "    g.step('RIGHT')\n"
        "    assert g.lives == 1\n"
        "    g.step('RIGHT')\n"
        "    assert g.lives == 0\n"
    ).encode("utf-8")
    pytest_raw = json.dumps(
        {
            "tests": [
                {
                    "nodeid": "tests/test_collisions.py::test_two_collisions",
                    "outcome": "failed",
                    "call": {
                        "duration": 0.01,
                        "longrepr": "tests/test_collisions.py:9: AssertionError: assert 1 == 0",
                        "crash": {
                            "path": "/app/tests/test_collisions.py",
                            "lineno": 9,
                            "message": "AssertionError: assert 1 == 0",
                        },
                    },
                }
            ]
        }
    ).encode("utf-8")
    tcs, _ = parse_pytest_json_report(
        pytest_raw,
        test_files={"tests/test_collisions.py": test_src},
    )
    assert len(tcs) == 1
    assert "Test context (tests/test_collisions.py:4-9):" in tcs[0].traceback
    assert "assert g.lives == 1" in tcs[0].traceback
    assert ">>>  9:     assert g.lives == 0" in tcs[0].traceback
    assert "test_other" not in tcs[0].traceback  # Stops at enclosing def header


def test_extract_files_markdown_heading_fallback():
    text = """
### File: db.py
```python
DB_PATH = "data/app.db"
```

**util.py**
```python
def now_iso():
    return "2026-01-01T00:00:00Z"
```
"""
    files = extract_files_from_response(text)
    assert set(files.keys()) == {"db.py", "util.py"}
    assert "DB_PATH" in files["db.py"]


def test_verifier_parsers():
    ruff_raw = json.dumps(
        [
            {
                "code": "F401",
                "message": "`os` imported but unused",
                "filename": "/app/app.py",
                "location": {"row": 2, "column": 8},
            },
            {
                "code": "E501",
                "message": "Line too long",
                "filename": "/app/util.py",
                "location": {"row": 10, "column": 89},
            },
        ]
    )
    ruff_findings = parse_ruff_json(ruff_raw)
    assert len(ruff_findings) == 2
    assert ruff_findings[0].file == "app.py"
    assert ruff_findings[0].severity == "error"
    assert ruff_findings[1].severity == "warning"

    mypy_raw = (
        "app.py:42:12: error: Argument 1 has incompatible type \"str\"; expected \"int\"  [arg-type]\n"
        "repos/users_repo.py:5:1: note: See docs\n"
    )
    mypy_findings = parse_mypy_output(mypy_raw)
    assert len(mypy_findings) == 1
    assert mypy_findings[0].rule == "arg-type"
    assert mypy_findings[0].line == 42

    bandit_raw = json.dumps(
        {
            "results": [
                {
                    "filename": "./app.py",
                    "line_number": 99,
                    "test_id": "B608",
                    "test_name": "hardcoded_sql_expressions",
                    "issue_severity": "HIGH",
                    "issue_confidence": "MEDIUM",
                    "issue_text": "Possible SQL injection vector.",
                }
            ]
        }
    )
    bandit_findings = parse_bandit_json(bandit_raw)
    assert len(bandit_findings) == 1
    assert bandit_findings[0].file == "app.py"
    assert bandit_findings[0].severity == "high"
    assert bandit_findings[0].rule == "B608"

    pytest_raw = json.dumps(
        {
            "tests": [
                {
                    "nodeid": "tests/functional_tests/test_r1.py::test_auth",
                    "outcome": "failed",
                    "call": {
                        "duration": 0.12,
                        "longrepr": "AssertionError: assert 401 == 200",
                        "crash": {
                            "path": "/app/tests/functional_tests/test_r1.py",
                            "lineno": 25,
                            "message": "AssertionError: assert 401 == 200",
                        },
                    },
                }
            ]
        }
    ).encode("utf-8")
    tcs, t_findings = parse_pytest_json_report(pytest_raw)
    assert len(tcs) == 1
    assert tcs[0].outcome == "failed"
    assert len(t_findings) == 1

    cov_pct = parse_coverage_json(json.dumps({"totals": {"percent_covered": 83.456}}).encode())
    assert cov_pct == 83.46


def test_stage_static_ignores_warnings_when_configured(tmp_path: Path):
    from harness.config import SandboxConfig, VerifierConfig
    from harness.sandbox import DockerSandbox, SandboxResult
    from harness.verifier.stage_static import run_static_stage

    class _StubSandbox(DockerSandbox):
        def run(self, workspace_dir, command, **kwargs):
            if command[0] == "ruff":
                out = json.dumps(
                    [
                        {"code": "F821", "message": "undefined name", "filename": "/app/a.py", "location": {"row": 1, "column": 1}},
                        {"code": "UP006", "message": "use list", "filename": "/app/a.py", "location": {"row": 2, "column": 1}},
                        {"code": "I001", "message": "unsorted imports", "filename": "/app/a.py", "location": {"row": 3, "column": 1}},
                    ]
                )
                return SandboxResult(command=command, exit_code=1, stdout=out, stderr="", timed_out=False, duration_sec=0.01)
            return SandboxResult(command=command, exit_code=0, stdout="a.py:4:1: warning: mild note [warn]\n", stderr="", timed_out=False, duration_sec=0.01)

    sb = _StubSandbox(SandboxConfig())

    res_ignored = run_static_stage(tmp_path, VerifierConfig(ignore_static_warnings=True), sb)
    assert len(res_ignored.findings) == 1
    assert res_ignored.findings[0].rule == "F821"
    assert res_ignored.metadata["warnings_ignored"] == 3
    assert "3 warning(s) ignored" in res_ignored.summary

    res_kept = run_static_stage(tmp_path, VerifierConfig(ignore_static_warnings=False), sb)
    assert len(res_kept.findings) == 4
    assert res_kept.metadata["warnings_ignored"] == 0


def test_pure_llm_refinement_agent_receives_only_structured_report(tmp_path: Path):
    captured_messages: list[list[LLMMessage]] = []

    def mock_refine(messages: list[LLMMessage], meta: dict) -> str:
        captured_messages.append(messages)
        return "Priority 1: Fix login response payload in app.py:api_login."

    log_path = tmp_path / "calls.jsonl"
    client = LLMClient(
        ModelConfig(provider="mock", model="mock-refiner"),
        log_path=log_path,
        mock_handler=mock_refine,
    )
    agent = RefinementAgent(
        client, PROJECT_ROOT / "harness" / "prompts" / "repair_template.txt"
    )
    task = TaskSpec(
        task_id="task_01",
        name="EduCollab",
        task_dir=tmp_path,
        satisfaction_criteria="Pass all 5 functional tests",
    )
    report = IterationReport(
        task_id="task_01",
        run_id="r1",
        condition="structured_report",
        seed=42,
        iteration=1,
        overall_passed=False,
        progress_score=0.35,
        stages=[StageResult(name="tests", passed=False, summary="1/2 failed")],
        tests_total=2,
        tests_passed=1,
        tests_failed=1,
        failing_tests=[
            TestCaseResult(
                nodeid="tests/test_r1.py::test_login",
                name="test_login",
                outcome="failed",
                message="KeyError: 'user'",
            )
        ],
        ranked_findings=[
            Finding(
                tool="ruff",
                category="static",
                file="app.py",
                line=15,
                rule="F821",
                severity="error",
                message="Undefined name `jsonify`",
            )
        ],
        graph_summary=GraphSummary(node_count=10, edge_count=12),
        suspect_regions=[
            SuspectRegion(
                rank=1,
                node_id="func:app.py:api_login",
                node_type="function",
                file="app.py",
                symbol="api_login",
                start_line=10,
                end_line=25,
                score=9.5,
                reasons=["Covered by failing test tests/test_r1.py::test_login"],
            )
        ],
    )

    res = agent.create_repair_prompt(task, report, seed=42)
    assert "api_login" in res.repair_prompt
    assert len(captured_messages) == 1
    user_msg = captured_messages[0][1].content
    assert "Suspect #1" in user_msg
    assert "KeyError: 'user'" in user_msg
    assert "<<<FILE:" not in user_msg  # Never fed raw source files unprompted

    # Verify JSONL call log was recorded with token counts
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["agent_role"] == "refinement_agent"
    assert rec["total_tokens"] > 0

    # Verify report places Failing Tests ahead of Knowledge Graph and Static Findings,
    # and RefinementAgent appends verbatim failing-test & static evidence losslessly.
    assert user_msg.index("## 3. Failing Tests & Tracebacks") < user_msg.index(
        "## 4. Knowledge Graph & Localized Fault Regions"
    )
    assert "## Verbatim Verification Evidence (Authoritative)" in res.repair_prompt
    assert "tests/test_r1.py::test_login" in res.repair_prompt
    assert "app.py:15" in res.repair_prompt


def test_code_agent_avoids_delimiter_collision_and_retries_noop_overwrite(tmp_path: Path):
    from harness.code_agent import CodeAgent

    seen_prompts: list[str] = []
    calls = 0

    def mock_noop_then_plan_and_fix(messages: list[LLMMessage], meta: dict) -> str:
        nonlocal calls
        calls += 1
        seen_prompts.append(messages[-1].content)
        if calls == 1:
            # Byte-for-byte verbatim copy of existing code (no-op)
            return "<<<FILE: game.py>>>\nx = 1\n<<<END_FILE>>>\n"
        assert meta.get("noop_overwrite_retry") is True
        return (
            "<<<PLAN>>>\n"
            "- Fix x in game.py from 1 to 2.\n"
            "<<<END_PLAN>>>\n"
            "<<<FILE: game.py>>>\nx = 2\n<<<END_FILE>>>\n"
        )

    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder"),
        mock_handler=mock_noop_then_plan_and_fix,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(task_id="task_02", name="PacMan", entrypoint="game.py", task_dir=tmp_path)
    res = agent.generate(
        task,
        iteration=2,
        current_files={"game.py": "x = 1"},
        feedback="Fix x in game.py to equal 2.",
        priority_files=["game.py"],
    )
    assert calls == 2
    assert "--- EXISTING FILE (READ-ONLY): game.py ---" in seen_prompts[0]
    assert "<<<FILE: game.py>>>" not in seen_prompts[0]
    assert res.files["game.py"] == "x = 2"


def test_extract_mentioned_files_avoids_test_filename_substring_and_baseline_includes_all_files():
    from harness.code_agent import _extract_mentioned_files, _format_current_files

    files = {
        "ai.py": "def choose_dir():\n    return 'UP'\n",
        "board.py": "class Board:\n    pass\n",
        "entities.py": "class Ghost:\n    pass\n",
        "game.py": "class PacManGame:\n    pass\n",
    }
    raw_pytest = (
        "FAILED tests/test_04_power_pellets_and_frightened_ai.py::test_power\n"
        "E   where 4 = <game.PacManGame object at 0x1234>.frightened_timer\n"
    )
    # Must match game.py (via game.PacManGame), NOT ai.py (substring of test_04_..._ai.py)
    assert _extract_mentioned_files(raw_pytest, files) == ["game.py"]

    # In baseline mode (priority_files=None), all remaining files are still included within budget
    rendered = _format_current_files(
        files,
        priority_files=None,
        feedback_text=raw_pytest,
        max_total_chars=20000,
    )
    assert "### Current Project File Contents:" in rendered
    for rel in files:
        assert f"--- EXISTING FILE (READ-ONLY): {rel} ---" in rendered


def test_extract_files_tolerates_bracket_typos_and_detects_token_truncation(tmp_path: Path):
    from harness.code_agent import CodeAgent
    from harness.llm_client import TokenLimitError, classify_token_error

    # 1. Tolerates single closing '>' (`<<<END_FILE>`) and extra '<' (`<<<<<<<END_FILE>>>`)
    #    without leaving stray '<<<<' inside extracted Python source
    messy = (
        "<<<FILE: board.py>>>\n"
        "def ok():\n"
        "    return 1\n"
        "<<<END_FILE>\n"
        "<<<FILE: game.py>>>\n"
        "def run():\n"
        "    return 2\n"
        "<<<<<<<END_FILE>>>\n"
    )
    extracted = extract_files_from_response(messy)
    assert extracted["board.py"] == "def ok():\n    return 1"
    assert extracted["game.py"] == "def run():\n    return 2"
    assert "<<<<" not in extracted["game.py"]

    # 2. classify_token_error distinguishes quota_exhausted vs context_length_exceeded
    q = classify_token_error(None, "429 RESOURCE_EXHAUSTED: You exceeded your current quota")
    assert q is not None and q[0] == "quota_exhausted"
    ctx = classify_token_error(None, "413 Payload Too Large: Request too large for model")
    assert ctx is not None and ctx[0] == "context_length_exceeded"

    # 3. CodeAgent surfaces clear token warning when output cuts off mid-file (unclosed <<<FILE:)
    def mock_truncated(messages: list[LLMMessage], meta: dict) -> str:
        return (
            "<<<FILE: board.py>>>\n"
            "x = 1\n"
            "<<<END_FILE>>>\n"
            "<<<FILE: game.py>>>\n"
            "def half_written():\n"
            "    return 1"
        )

    client = LLMClient(
        ModelConfig(provider="mock", model="mock-coder", max_tokens=2048),
        mock_handler=mock_truncated,
    )
    agent = CodeAgent(client, PROJECT_ROOT / "harness" / "prompts" / "code_agent.txt")
    task = TaskSpec(task_id="task_02", name="PacMan", entrypoint="game.py", task_dir=tmp_path)
    res = agent.generate(task, iteration=2, current_files={"board.py": "x = 0"}, feedback="fix")
    assert res.truncated_by_tokens is True
    assert any("unclosed file block" in w.lower() or "output tokens" in w.lower() for w in res.token_warnings)

    # 4. LLMClient raises TokenLimitError when provider returns 429 quota exhaustion
    import httpx

    def mock_429(messages: list[LLMMessage], meta: dict) -> str:
        req = httpx.Request("POST", "https://example.invalid/v1/chat")
        resp = httpx.Response(429, request=req, text='{"error":"RESOURCE_EXHAUSTED quota exceeded"}')
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp)

    client_429 = LLMClient(
        ModelConfig(provider="mock", model="mock-coder", max_retries=0),
        mock_handler=mock_429,
    )
    try:
        client_429.chat([LLMMessage(role="user", content="hi")], agent_role="code_agent", iteration=2)
        raise AssertionError("Expected TokenLimitError")
    except TokenLimitError as exc:
        assert exc.kind == "quota_exhausted"
        assert exc.iteration == 2
        assert "Quota Exhausted" in exc.user_title
