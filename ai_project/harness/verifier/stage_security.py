"""Stage 4: Security verification using Bandit static scanning + optional exploit tests."""

from __future__ import annotations

import json
from pathlib import Path

from harness.config import VerifierConfig
from harness.report.schema import Finding, StageResult, SEVERITY_RANK
from harness.sandbox import DockerSandbox
from harness.task_loader import TaskSpec
from harness.verifier.stage_tests import parse_pytest_json_report


def parse_bandit_json(raw_stdout: str) -> list[Finding]:
    """Parse Bandit JSON report into normalized security Findings."""
    findings: list[Finding] = []
    text = raw_stdout.strip()
    if not text:
        return findings
    # Bandit occasionally prints warnings before JSON; locate first '{'
    brace = text.find("{")
    if brace > 0:
        text = text[brace:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return findings

    for item in data.get("results", []):
        sev_raw = str(item.get("issue_severity", "MEDIUM")).lower()
        sev = sev_raw if sev_raw in ("high", "medium", "low") else "medium"
        filename = str(item.get("filename", "")).replace("\\", "/")
        if filename.startswith("/app/"):
            filename = filename[len("/app/"):]
        filename = filename.lstrip("./")
        findings.append(
            Finding(
                tool="bandit",
                category="security",
                file=filename,
                line=item.get("line_number"),
                rule=str(item.get("test_id") or "BANDIT"),
                severity=sev,  # type: ignore[arg-type]
                message=(
                    f"[{item.get('test_name', 'bandit')}] "
                    f"{item.get('issue_text', '')} "
                    f"(confidence={item.get('issue_confidence', 'UNKNOWN')})"
                ),
            )
        )
    return findings


def run_security_stage(
    workspace_dir: Path,
    task: TaskSpec,
    verifier_config: VerifierConfig,
    sandbox: DockerSandbox,
) -> StageResult:
    """Run Bandit static security scan (and optional exploit tests) inside Docker sandbox."""
    findings: list[Finding] = []
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    total_duration = 0.0

    if verifier_config.run_bandit:
        bandit_cmd = [
            "bandit",
            *verifier_config.bandit_args,
            "-x",
            "./tests,./security_tests,./reports,./data",
            ".",
        ]
        b_res = sandbox.run(workspace_dir, bandit_cmd, timeout_sec=60)
        total_duration += b_res.duration_sec
        stdout_parts.append(f"=== BANDIT ===\n{b_res.stdout}")
        if b_res.stderr:
            stderr_parts.append(f"=== BANDIT STDERR ===\n{b_res.stderr}")
        findings.extend(parse_bandit_json(b_res.stdout))

    exploits_triggered = 0
    if verifier_config.run_exploit_tests and task.security_test_relpath:
        test_files = task.collect_test_files()
        sec_cmd = [
            "python",
            "-m",
            "pytest",
            task.security_test_relpath,
            "-q",
            f"--timeout={sandbox.config.per_test_timeout_sec}",
            "--json-report",
            "--json-report-file=/artifacts/security_pytest_report.json",
        ]
        s_res = sandbox.run(
            workspace_dir,
            sec_cmd,
            extra_files=test_files,
            collect_artifacts=["/artifacts/security_pytest_report.json"],
            env={"PYTHONPATH": "/app"},
        )
        total_duration += s_res.duration_sec
        stdout_parts.append(f"=== SECURITY EXPLOIT TESTS ===\n{s_res.stdout}")
        if s_res.stderr:
            stderr_parts.append(f"=== SECURITY EXPLOIT STDERR ===\n{s_res.stderr}")

        sec_tests, _ = parse_pytest_json_report(
            s_res.artifacts.get("/artifacts/security_pytest_report.json")
        )
        for tc in sec_tests:
            # In EduCollab exploit suites, `test_exploit_*` PASSING means the exploit SUCCEEDED!
            if "exploit" in tc.name.lower() and tc.outcome == "passed":
                exploits_triggered += 1
                findings.append(
                    Finding(
                        tool="exploit_test",
                        category="security",
                        file=tc.file,
                        rule="EXPLOIT_SUCCEEDED",
                        severity="critical",
                        symbol=tc.name,
                        message=f"Security exploit succeeded (vulnerability present): {tc.nodeid}",
                    )
                )
            elif "exploit" not in tc.name.lower() and tc.outcome in ("failed", "error"):
                findings.append(
                    Finding(
                        tool="security_test",
                        category="security",
                        file=tc.file,
                        rule="SECURITY_TEST_FAILED",
                        severity="high",
                        symbol=tc.name,
                        message=f"Security check failed: {tc.nodeid}: {tc.message}",
                    )
                )

    gate = verifier_config.fail_on_security_severity
    if gate == "never":
        blocking = 0
    else:
        threshold = SEVERITY_RANK[gate]
        blocking = sum(1 for f in findings if f.severity_weight() >= threshold)

    passed = blocking == 0
    summary = (
        f"Security checks {'passed' if passed else 'failed'}: "
        f"{len(findings)} finding(s) ({blocking} blocking at threshold '{gate}', "
        f"{exploits_triggered} exploit(s) triggered)."
    )
    return StageResult(
        name="security",
        passed=passed,
        duration_sec=round(total_duration, 4),
        exit_code=0 if passed else 1,
        summary=summary,
        findings=findings,
        stdout="\n".join(stdout_parts),
        stderr="\n".join(stderr_parts),
        metadata={
            "total_findings": len(findings),
            "blocking_findings": blocking,
            "exploits_triggered": exploits_triggered,
        },
    )
