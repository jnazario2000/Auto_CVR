"""Stage 2: Static analysis using Ruff and mypy inside Docker sandbox."""

from __future__ import annotations

import json
import re
from pathlib import Path

from harness.config import VerifierConfig
from harness.report.schema import Finding, StageResult
from harness.sandbox import DockerSandbox

# Matches: path/to/file.py:12:5: error: Some message  [attr-defined]
MYPY_LINE_RE = re.compile(
    r"^(?P<file>[^:]+):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<sev>error|warning|note):\s*(?P<msg>.+?)(?:\s+\[(?P<rule>[^\]]+)\])?$"
)

# Ruff prefixes treated as hard errors (syntax/undefined/logic bugs) vs style warnings
RUFF_ERROR_PREFIXES = ("F", "E9")


def _normalize_rel_path(path_str: str) -> str:
    clean = path_str.replace("\\", "/")
    if clean.startswith("/app/"):
        clean = clean[len("/app/"):]
    return clean.lstrip("./")


def parse_ruff_json(raw_stdout: str) -> list[Finding]:
    """Parse `ruff check --output-format json` into normalized Findings."""
    findings: list[Finding] = []
    text = raw_stdout.strip()
    if not text:
        return findings
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        return findings
    if not isinstance(items, list):
        return findings

    for item in items:
        code = str(item.get("code") or "RUFF")
        sev = "error" if code.startswith(RUFF_ERROR_PREFIXES) else "warning"
        loc = item.get("location") or {}
        findings.append(
            Finding(
                tool="ruff",
                category="static",
                file=_normalize_rel_path(str(item.get("filename", ""))),
                line=loc.get("row"),
                col=loc.get("column"),
                rule=code,
                severity=sev,
                message=str(item.get("message", "")),
            )
        )
    return findings


def parse_mypy_output(raw_stdout: str) -> list[Finding]:
    """Parse mypy stdout lines into normalized Findings."""
    findings: list[Finding] = []
    for raw_line in raw_stdout.splitlines():
        line = raw_line.strip()
        match = MYPY_LINE_RE.match(line)
        if not match:
            continue
        raw_sev = match.group("sev")
        if raw_sev == "note":
            continue
        sev = "error" if raw_sev == "error" else "warning"
        findings.append(
            Finding(
                tool="mypy",
                category="static",
                file=_normalize_rel_path(match.group("file")),
                line=int(match.group("line")),
                col=int(match.group("col")) if match.group("col") else None,
                rule=match.group("rule") or "mypy",
                severity=sev,
                message=match.group("msg").strip(),
            )
        )
    return findings


def run_static_stage(
    workspace_dir: Path,
    verifier_config: VerifierConfig,
    sandbox: DockerSandbox,
) -> StageResult:
    """Run Ruff and mypy inside the Docker sandbox and normalize all findings."""
    findings: list[Finding] = []
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    total_duration = 0.0
    max_exit = 0

    if verifier_config.run_ruff:
        ruff_cmd = [
            "ruff",
            *verifier_config.ruff_args,
            "--extend-exclude",
            "tests,security_tests,reports,data",
            ".",
        ]
        r_res = sandbox.run(workspace_dir, ruff_cmd, timeout_sec=60)
        total_duration += r_res.duration_sec
        stdout_parts.append(f"=== RUFF ===\n{r_res.stdout}")
        if r_res.stderr:
            stderr_parts.append(f"=== RUFF STDERR ===\n{r_res.stderr}")
        if r_res.exit_code not in (0, 1):
            max_exit = max(max_exit, r_res.exit_code)
        findings.extend(parse_ruff_json(r_res.stdout))

    if verifier_config.run_mypy:
        mypy_cmd = [
            "mypy",
            *verifier_config.mypy_args,
            "--exclude",
            "(^|/)(tests|security_tests|reports|data)/",
            ".",
        ]
        m_res = sandbox.run(workspace_dir, mypy_cmd, timeout_sec=90)
        total_duration += m_res.duration_sec
        stdout_parts.append(f"=== MYPY ===\n{m_res.stdout}")
        if m_res.stderr:
            stderr_parts.append(f"=== MYPY STDERR ===\n{m_res.stderr}")
        if m_res.exit_code not in (0, 1):
            max_exit = max(max_exit, m_res.exit_code)
        findings.extend(parse_mypy_output(m_res.stdout))

    error_count = sum(1 for f in findings if f.severity in ("error", "high", "critical"))
    warn_count = sum(1 for f in findings if f.severity in ("warning", "medium", "low", "info"))
    warnings_ignored = 0

    if verifier_config.ignore_static_warnings:
        warnings_ignored = warn_count
        findings = [f for f in findings if f.severity in ("error", "high", "critical")]
        warn_count = 0

    gate = verifier_config.fail_on_static_severity
    if gate == "never":
        passed = True
    elif gate == "warning":
        passed = (error_count + warn_count) == 0
    else:  # "error"
        passed = error_count == 0

    ignored_note = f" ({warnings_ignored} warning(s) ignored)" if warnings_ignored else ""
    summary = (
        f"Static analysis {'passed' if passed else 'failed'}: "
        f"{error_count} error(s), {warn_count} warning(s) across Ruff & mypy{ignored_note}."
    )
    return StageResult(
        name="static",
        passed=passed,
        duration_sec=round(total_duration, 4),
        exit_code=0 if passed else (max_exit or 1),
        summary=summary,
        findings=findings,
        stdout="\n".join(stdout_parts),
        stderr="\n".join(stderr_parts),
        metadata={
            "errors": error_count,
            "warnings": warn_count,
            "warnings_ignored": warnings_ignored,
        },
    )
