"""Tests for AST + coverage knowledge graph, multi-hop fault localizer, and report diffs."""

from __future__ import annotations

from pathlib import Path

from harness.config import GraphConfig
from harness.graph.builder import build_knowledge_graph
from harness.graph.localizer import localize_faults
from harness.report.generator import generate_report, render_report_markdown
from harness.report.schema import Finding, StageResult, TestCaseResult, VerificationResult


def _create_mini_project(root: Path) -> None:
    (root / "repos").mkdir(parents=True, exist_ok=True)
    (root / "repos" / "users_repo.py").write_text(
        "class UsersRepo:\n"
        "    def verify_login(self, username, password):\n"
        "        return None\n"
        "\n"
        "    def list_users(self):\n"
        "        return []\n",
        encoding="utf-8",
    )
    (root / "app.py").write_text(
        "from repos.users_repo import UsersRepo\n"
        "\n"
        "def api_login(u, p):\n"
        "    repo = UsersRepo()\n"
        "    return repo.verify_login(u, p)\n"
        "\n"
        "def health():\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )


def test_knowledge_graph_and_multihop_localizer(tmp_path: Path):
    _create_mini_project(tmp_path)

    test_cov = {
        "tests/test_auth.py::test_login": {
            "app.py": [3, 4, 5],
            "repos/users_repo.py": [2, 3],
        },
        "tests/test_health.py::test_health": {
            "app.py": [7, 8],
        },
    }

    kg = build_knowledge_graph(tmp_path, test_cov, include_coverage_edges=True)
    assert kg.summary.files_indexed == 2
    assert kg.summary.classes_indexed == 1
    assert kg.summary.functions_indexed == 4
    assert kg.summary.import_edges >= 1
    assert kg.summary.call_edges >= 1
    assert kg.summary.coverage_edges >= 2

    verification = VerificationResult(
        stages=[
            StageResult(name="syntax", passed=True),
            StageResult(name="static", passed=True),
            StageResult(
                name="tests",
                passed=False,
                test_results=[
                    TestCaseResult(
                        nodeid="tests/test_auth.py::test_login",
                        name="test_login",
                        file="tests/test_auth.py",
                        outcome="failed",
                        message="AssertionError",
                        traceback='File "/app/repos/users_repo.py", line 3, in verify_login\nAssertionError',
                    ),
                    TestCaseResult(
                        nodeid="tests/test_health.py::test_health",
                        name="test_health",
                        file="tests/test_health.py",
                        outcome="passed",
                    ),
                ],
            ),
            StageResult(name="security", passed=True),
        ],
        all_passed=False,
        tests_total=2,
        tests_passed=1,
        tests_failed=1,
        coverage_percent=75.0,
        test_results=[
            TestCaseResult(
                nodeid="tests/test_auth.py::test_login",
                name="test_login",
                file="tests/test_auth.py",
                outcome="failed",
                message="AssertionError",
                traceback='File "/app/repos/users_repo.py", line 3, in verify_login\nAssertionError',
            ),
            TestCaseResult(
                nodeid="tests/test_health.py::test_health",
                name="test_health",
                file="tests/test_health.py",
                outcome="passed",
            ),
        ],
        test_line_coverage=test_cov,
    )

    suspects = localize_faults(kg, verification, GraphConfig(hop_depth=2, top_k_suspects=5))
    assert len(suspects) >= 2
    assert suspects[0].file == "repos/users_repo.py"
    assert "verify_login" in suspects[0].symbol
    # Caller api_login in app.py should also appear near the top
    suspect_symbols = [s.symbol for s in suspects]
    assert "api_login" in suspect_symbols


def test_report_diff_detects_regressions_and_fixes():
    v1 = VerificationResult(
        stages=[
            StageResult(name="syntax", passed=True),
            StageResult(name="static", passed=False),
            StageResult(
                name="tests",
                passed=False,
                test_results=[
                    TestCaseResult(nodeid="t::a", name="a", outcome="passed"),
                    TestCaseResult(nodeid="t::b", name="b", outcome="failed", message="bad b"),
                ],
            ),
            StageResult(name="security", passed=True),
        ],
        all_passed=False,
        tests_total=2,
        tests_passed=1,
        tests_failed=1,
        coverage_percent=60.0,
        findings=[
            Finding(tool="ruff", category="static", file="app.py", line=1, rule="F401", severity="error", message="unused"),
        ],
        test_results=[
            TestCaseResult(nodeid="t::a", name="a", outcome="passed"),
            TestCaseResult(nodeid="t::b", name="b", outcome="failed", message="bad b"),
        ],
    )
    r1 = generate_report(
        task_id="task_01",
        run_id="run1",
        condition="structured_report",
        seed=42,
        iteration=1,
        verification=v1,
        graph_summary=build_knowledge_graph(Path("/nonexistent")).summary,
        suspect_regions=[],
    )

    # Iter 2 fixes t::b and F401, but regresses t::a!
    v2 = VerificationResult(
        stages=[
            StageResult(name="syntax", passed=True),
            StageResult(name="static", passed=True),
            StageResult(
                name="tests",
                passed=False,
                test_results=[
                    TestCaseResult(nodeid="t::a", name="a", outcome="failed", message="regressed"),
                    TestCaseResult(nodeid="t::b", name="b", outcome="passed"),
                ],
            ),
            StageResult(name="security", passed=True),
        ],
        all_passed=False,
        tests_total=2,
        tests_passed=1,
        tests_failed=1,
        coverage_percent=68.5,
        findings=[],
        test_results=[
            TestCaseResult(nodeid="t::a", name="a", outcome="failed", message="regressed"),
            TestCaseResult(nodeid="t::b", name="b", outcome="passed"),
        ],
    )
    r2 = generate_report(
        task_id="task_01",
        run_id="run1",
        condition="structured_report",
        seed=42,
        iteration=2,
        verification=v2,
        graph_summary=r1.graph_summary,
        suspect_regions=[],
        previous_report=r1,
    )

    assert r2.diff is not None
    assert r2.diff.has_regressions is True
    assert r2.diff.newly_failing_tests == ["t::a"]
    assert r2.diff.newly_passing_tests == ["t::b"]
    assert len(r2.diff.resolved_findings) == 1
    assert r2.diff.coverage_delta == 8.5

    md = render_report_markdown(r2)
    assert "REGRESSIONS" in md
    assert "`t::a`" in md


def test_render_report_markdown_deduplicates_coverage_evidence():
    from harness.report.schema import GraphSummary, IterationReport, SuspectRegion

    report = IterationReport(
        task_id="task_02",
        run_id="r1",
        condition="structured_report",
        seed=42,
        iteration=3,
        overall_passed=False,
        progress_score=0.68,
        graph_summary=GraphSummary(files_indexed=4, functions_indexed=10, tests_indexed=13),
        suspect_regions=[
            SuspectRegion(
                rank=1,
                node_id="func:game.py:PacManGame.step",
                node_type="function",
                file="game.py",
                symbol="PacManGame.step",
                start_line=73,
                end_line=270,
                score=22.5,
                hop_distance=0,
                reasons=[
                    "Direct traceback frame in game.py:160",
                    "Covered by failing test tests/test_03.py::test_a (ochiai=0.67)",
                    "Covered by failing test tests/test_03.py::test_b (ochiai=0.67)",
                    "Covered by failing test tests/test_04.py::test_c (ochiai=0.67)",
                ],
                related_tests=[
                    "tests/test_03.py::test_a",
                    "tests/test_03.py::test_b",
                    "tests/test_04.py::test_c",
                ],
                neighbors=["--calls--> board.py:Board.apply_move"],
            )
        ],
    )
    md = render_report_markdown(report)
    assert "Direct traceback frame in game.py:160" in md
    assert "Covered by failing test" not in md  # Collapsed into Related failing tests line
    assert "Related failing tests (3, ochiai=0.67): `test_a`, `test_b`, `test_c`" in md
