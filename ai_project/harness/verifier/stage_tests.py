"""Stage 3: Dynamic test execution with pytest + per-test line coverage in Docker sandbox."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harness.config import VerifierConfig
from harness.report.schema import Finding, StageResult, TestCaseResult
from harness.sandbox import DockerSandbox
from harness.task_loader import TaskSpec

# Inline Python helper executed inside the sandbox right after pytest completes
# to extract per-test line coverage from `.coverage` into `/artifacts/test_coverage_map.json`.
_EXTRACT_COV_SCRIPT = r"""
import json
from pathlib import Path
from coverage import CoverageData

cov_file = Path("/app/.coverage")
out_file = Path("/artifacts/test_coverage_map.json")
mapping = {}
if cov_file.exists():
    data = CoverageData(basename=str(cov_file))
    data.read()
    root = Path("/app").resolve()
    for fname in data.measured_files():
        p = Path(fname).resolve()
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        if rel.startswith("tests/") or rel.startswith("security_tests/"):
            continue
        ctx_by_line = data.contexts_by_lineno(fname)
        for lineno, contexts in ctx_by_line.items():
            for ctx in contexts:
                if not ctx:
                    continue
                # pytest-cov context format: "tests/.../test_foo.py::test_bar|run"
                test_id = ctx.split("|", 1)[0]
                if not test_id:
                    continue
                mapping.setdefault(test_id, {}).setdefault(rel, []).append(int(lineno))
    for test_id in mapping:
        for rel in mapping[test_id]:
            mapping[test_id][rel] = sorted(set(mapping[test_id][rel]))
out_file.write_text(json.dumps(mapping), encoding="utf-8")
"""


def _normalize_test_relpath(raw_path: str) -> str:
    cleaned = raw_path.replace("\\", "/")
    if cleaned.startswith("/app/"):
        cleaned = cleaned[len("/app/") :]
    return cleaned.lstrip("./")


def _lookup_test_file(
    test_files: dict[str, bytes] | None,
    candidate_path: str,
) -> tuple[str, bytes] | None:
    """Resolve a sandbox test path strictly against the injected test_files dict."""
    if not test_files or not candidate_path:
        return None
    norm = _normalize_test_relpath(candidate_path)
    if norm in test_files:
        return norm, test_files[norm]
    suffix = "/" + norm
    matches = [(k, v) for k, v in test_files.items() if k.replace("\\", "/").endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    return None


def _extract_test_context(
    test_files: dict[str, bytes] | None,
    test_path: str,
    lineno: int | None,
    *,
    lines_before: int = 10,
) -> str:
    """Extract a compact window of the failing test's own lines leading up to the assertion.

    Strictly reads only from ``test_files`` (never generated repository source code),
    so the pure refinement agent sees which step in a multi-assertion test failed
    without ever viewing source code.
    """
    if not test_files or not test_path or not lineno or lineno < 1:
        return ""
    found = _lookup_test_file(test_files, test_path)
    if found is None:
        return ""
    rel_path, raw_bytes = found
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    if lineno > len(lines):
        return ""

    start = max(1, lineno - lines_before)
    # Stop walking upward once we reach the enclosing `def test_...` header
    for idx in range(lineno - 1, start - 1, -1):
        stripped = lines[idx - 1].lstrip()
        if stripped.startswith(("def ", "async def ", "class ")):
            start = idx
            break
    # Trim leading blank lines in the excerpt
    while start < lineno and not lines[start - 1].strip():
        start += 1

    out = [f"Test context ({rel_path}:{start}-{lineno}):"]
    for cur in range(start, lineno + 1):
        prefix = ">>>" if cur == lineno else "   "
        out.append(f"{prefix}{cur:3d}: {lines[cur - 1]}")
    return "\n".join(out)


def _find_test_failure_location(
    call_info: dict[str, Any],
    file_part: str,
    crash_path: str,
    crash_lineno: int | None,
    longrepr: str,
    test_files: dict[str, bytes] | None,
) -> tuple[str, int | None]:
    """Find the failing line inside the injected pytest file for context extraction."""
    if not test_files:
        return "", None
    if crash_lineno and _lookup_test_file(test_files, crash_path):
        return crash_path, crash_lineno

    # If the exception occurred inside application code, locate the innermost test frame
    tb_entries = call_info.get("traceback")
    if isinstance(tb_entries, list):
        for frame in reversed(tb_entries):
            if not isinstance(frame, dict):
                continue
            fpath = str(frame.get("path") or "")
            flino = frame.get("lineno")
            if isinstance(flino, int) and _lookup_test_file(test_files, fpath):
                return fpath, flino

    if file_part and _lookup_test_file(test_files, file_part):
        m = re.search(rf"{re.escape(file_part)}:(\d+):", longrepr)
        if m:
            return file_part, int(m.group(1))
    return "", None


def parse_pytest_json_report(
    report_bytes: bytes | None,
    *,
    max_traceback_chars: int = 2500,
    test_files: dict[str, bytes] | None = None,
) -> tuple[list[TestCaseResult], list[Finding]]:
    """Parse pytest-json-report output into normalized TestCaseResults and Findings."""
    test_results: list[TestCaseResult] = []
    findings: list[Finding] = []
    if not report_bytes:
        return test_results, findings

    try:
        data: dict[str, Any] = json.loads(report_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return test_results, findings

    # Handle collection errors (e.g., ImportError when loading app or db during test collection)
    for collector in data.get("collectors", []):
        if collector.get("outcome") == "failed":
            longrepr = str(collector.get("longrepr") or "Test collection failed")
            nodeid = str(collector.get("nodeid") or "collection")
            test_results.append(
                TestCaseResult(
                    nodeid=nodeid,
                    name=nodeid,
                    file=nodeid.split("::")[0],
                    outcome="error",
                    message=longrepr.splitlines()[-1] if longrepr else "Collection error",
                    traceback=longrepr[-max_traceback_chars:],
                )
            )
            findings.append(
                Finding(
                    tool="pytest",
                    category="test",
                    file=nodeid.split("::")[0] or "tests",
                    rule="COLLECTION_ERROR",
                    severity="critical",
                    message=longrepr[-max_traceback_chars:],
                )
            )

    for item in data.get("tests", []):
        nodeid = str(item.get("nodeid", ""))
        outcome_raw = str(item.get("outcome", "failed"))
        call_info = item.get("call") or item.get("setup") or item.get("teardown") or {}
        longrepr = str(call_info.get("longrepr") or "")
        crash = call_info.get("crash") or {}
        crash_msg = str(crash.get("message") or "")
        duration = float(call_info.get("duration") or 0.0)

        if "Timeout" in longrepr or "Failed: Timeout" in crash_msg:
            outcome = "timeout"
        elif outcome_raw in ("passed", "failed", "error", "skipped"):
            outcome = outcome_raw  # type: ignore[assignment]
        else:
            outcome = "failed"

        short_msg = crash_msg or (longrepr.splitlines()[-1] if longrepr else "")
        file_part = nodeid.split("::")[0] if "::" in nodeid else nodeid
        name_part = nodeid.split("::")[-1] if "::" in nodeid else nodeid

        crash_path = str(crash.get("path") or file_part).replace("\\", "/")
        if crash_path.startswith("/app/"):
            crash_path = crash_path[len("/app/") :]
        crash_lineno = crash.get("lineno") if isinstance(crash.get("lineno"), int) else None

        traceback_text = ""
        if outcome != "passed":
            ctx_path, ctx_lineno = _find_test_failure_location(
                call_info,
                file_part,
                crash_path,
                crash_lineno,
                longrepr,
                test_files,
            )
            test_ctx = _extract_test_context(test_files, ctx_path, ctx_lineno)
            if test_ctx:
                rem = max(400, max_traceback_chars - len(test_ctx) - 2)
                tb_tail = longrepr[-rem:] if longrepr else ""
                traceback_text = f"{test_ctx}\n\n{tb_tail}".strip()
            else:
                traceback_text = longrepr[-max_traceback_chars:]

        test_results.append(
            TestCaseResult(
                nodeid=nodeid,
                name=name_part,
                file=file_part,
                outcome=outcome,  # type: ignore[arg-type]
                duration_sec=round(duration, 4),
                message=short_msg[:500],
                traceback=traceback_text,
            )
        )

        if outcome not in ("passed", "skipped"):
            findings.append(
                Finding(
                    tool="pytest",
                    category="test",
                    file=crash_path,
                    line=crash_lineno,
                    rule=f"TEST_{outcome.upper()}",
                    severity="high",
                    symbol=name_part,
                    message=f"{nodeid}: {short_msg[:400]}",
                )
            )

    return test_results, findings


def parse_coverage_json(cov_bytes: bytes | None) -> float | None:
    """Return total line coverage percentage in [0.0, 100.0] from coverage.json."""
    if not cov_bytes:
        return None
    try:
        data = json.loads(cov_bytes.decode("utf-8", errors="replace"))
        totals = data.get("totals") or {}
        if "percent_covered" in totals:
            return round(float(totals["percent_covered"]), 2)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return None


def parse_test_coverage_map(map_bytes: bytes | None) -> dict[str, dict[str, list[int]]]:
    """Parse per-test line coverage mapping generated in the sandbox."""
    if not map_bytes:
        return {}
    try:
        raw = json.loads(map_bytes.decode("utf-8", errors="replace"))
        if isinstance(raw, dict):
            return raw
    except json.JSONDecodeError:
        pass
    return {}


def run_tests_stage(
    workspace_dir: Path,
    task: TaskSpec,
    verifier_config: VerifierConfig,
    sandbox: DockerSandbox,
    *,
    max_traceback_chars: int = 2500,
) -> tuple[StageResult, dict[str, dict[str, list[int]]]]:
    """Run user/benchmark pytest suite with per-test coverage inside Docker sandbox."""
    test_files = task.collect_test_files()
    if not test_files:
        return (
            StageResult(
                name="tests",
                passed=True,
                skipped=True,
                summary="No test files configured for task.",
            ),
            {},
        )

    test_target = task.functional_test_relpath
    per_test_timeout = sandbox.config.per_test_timeout_sec

    shell_cmd = (
        f"printf '[run]\\nomit =\\n    tests/*\\n    security_tests/*\\n' > /tmp/.coveragerc && "
        f"python -m pytest {test_target} "
        f"-v --tb=short --continue-on-collection-errors "
        f"--timeout={per_test_timeout} "
        f"--json-report --json-report-file=/artifacts/pytest_report.json "
        f"--cov=. --cov-config=/tmp/.coveragerc --cov-context=test "
        f"--cov-report=json:/artifacts/coverage.json; "
        f"EC=$?; "
        f"python -c {_shell_quote(_EXTRACT_COV_SCRIPT)} || true; "
        f"exit $EC"
    )

    res = sandbox.run(
        workspace_dir,
        ["sh", "-c", shell_cmd],
        extra_files=test_files,
        collect_artifacts=[
            "/artifacts/pytest_report.json",
            "/artifacts/coverage.json",
            "/artifacts/test_coverage_map.json",
        ],
        env={"PYTHONPATH": f"/app:/app/{test_target}"},
    )

    test_results, findings = parse_pytest_json_report(
        res.artifacts.get("/artifacts/pytest_report.json"),
        max_traceback_chars=max_traceback_chars,
        test_files=test_files,
    )
    coverage_pct = parse_coverage_json(res.artifacts.get("/artifacts/coverage.json"))
    test_cov_map = parse_test_coverage_map(
        res.artifacts.get("/artifacts/test_coverage_map.json")
    )

    # If pytest crashed before writing a JSON report, surface stdout/stderr cleanly
    if not test_results and res.exit_code != 0:
        err_msg = (res.stderr or res.stdout or "pytest execution failed").strip()
        outcome = "timeout" if res.timed_out else "error"
        test_results.append(
            TestCaseResult(
                nodeid=test_target,
                name="pytest_runner",
                file=test_target,
                outcome=outcome,  # type: ignore[arg-type]
                duration_sec=res.duration_sec,
                message=err_msg[:400],
                traceback=err_msg[-max_traceback_chars:],
            )
        )
        findings.append(
            Finding(
                tool="pytest",
                category="test",
                file=test_target,
                rule="PYTEST_EXECUTION_ERROR",
                severity="critical",
                message=err_msg[-max_traceback_chars:],
            )
        )

    total = len(test_results)
    passed_count = sum(1 for t in test_results if t.outcome == "passed")
    failed_count = sum(1 for t in test_results if t.outcome not in ("passed", "skipped"))

    cov_gate_ok = True
    if verifier_config.require_coverage_gate and verifier_config.coverage_target > 0:
        target_pct = verifier_config.coverage_target * 100.0
        if coverage_pct is None or coverage_pct < target_pct:
            cov_gate_ok = False
            findings.append(
                Finding(
                    tool="coverage",
                    category="test",
                    file=".",
                    rule="COVERAGE_BELOW_TARGET",
                    severity="warning",
                    message=(
                        f"Line coverage {coverage_pct or 0.0:.1f}% is below "
                        f"target {target_pct:.1f}%."
                    ),
                )
            )

    passed = (
        res.exit_code == 0
        and not res.timed_out
        and total > 0
        and failed_count == 0
        and cov_gate_ok
    )
    cov_str = f", coverage={coverage_pct:.1f}%" if coverage_pct is not None else ""
    summary = (
        f"Tests {'passed' if passed else 'failed'}: "
        f"{passed_count}/{total} passed, {failed_count} failed{cov_str}."
    )
    return (
        StageResult(
            name="tests",
            passed=passed,
            duration_sec=res.duration_sec,
            exit_code=res.exit_code,
            summary=summary,
            findings=findings,
            test_results=test_results,
            coverage_percent=coverage_pct,
            stdout=res.stdout,
            stderr=res.stderr,
            metadata={
                "tests_total": total,
                "tests_passed": passed_count,
                "tests_failed": failed_count,
                "timed_out": res.timed_out,
            },
        ),
        test_cov_map,
    )


def _shell_quote(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"
