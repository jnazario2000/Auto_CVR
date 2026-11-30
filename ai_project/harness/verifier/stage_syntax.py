"""Stage 1: Syntax parsing, bytecode compilation, and entrypoint import verification."""

from __future__ import annotations

import json
from pathlib import Path

from harness.report.schema import Finding, StageResult
from harness.sandbox import DockerSandbox
from harness.task_loader import TaskSpec

_SYNTAX_CHECK_SCRIPT = r"""
import ast
import importlib.util
import json
import os
import py_compile
import sys
import traceback
from pathlib import Path

entrypoint = sys.argv[1] if len(sys.argv) > 1 else "app.py"
root = Path(".").resolve()
sys.path.insert(0, str(root))

findings = []
py_files = []
skip_dirs = {"tests", "security_tests", "__pycache__", ".git", ".pytest_cache", "reports", "data"}

for p in sorted(root.rglob("*.py")):
    rel_parts = p.relative_to(root).parts
    if any(part in skip_dirs for part in rel_parts):
        continue
    rel = p.relative_to(root).as_posix()
    py_files.append(rel)
    try:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=rel)
        py_compile.compile(str(p), doraise=True)
    except SyntaxError as exc:
        findings.append({
            "file": rel,
            "line": exc.lineno,
            "col": exc.offset,
            "rule": "SYNTAX_ERROR",
            "message": f"{exc.msg}: {(exc.text or '').strip()}",
        })
    except Exception as exc:
        findings.append({
            "file": rel,
            "line": None,
            "col": None,
            "rule": "COMPILE_ERROR",
            "message": f"{type(exc).__name__}: {exc}",
        })

if not py_files:
    findings.append({
        "file": entrypoint,
        "line": None,
        "col": None,
        "rule": "NO_PYTHON_FILES",
        "message": "No Python source files were generated in the workspace.",
    })
elif not findings and entrypoint:
    ep_path = root / entrypoint
    if not ep_path.exists():
        findings.append({
            "file": entrypoint,
            "line": None,
            "col": None,
            "rule": "MISSING_ENTRYPOINT",
            "message": f"Required entrypoint '{entrypoint}' does not exist.",
        })
    else:
        try:
            spec = importlib.util.spec_from_file_location("_verify_entry", str(ep_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {entrypoint}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as exc:
            tb = traceback.format_exc()
            # Try to extract line number in workspace from traceback
            lineno = None
            err_file = entrypoint
            for frame in reversed(traceback.extract_tb(exc.__traceback__)):
                try:
                    rel_f = Path(frame.filename).resolve().relative_to(root).as_posix()
                    err_file = rel_f
                    lineno = frame.lineno
                    break
                except Exception:
                    continue
            findings.append({
                "file": err_file,
                "line": lineno,
                "col": None,
                "rule": "IMPORT_ERROR",
                "message": f"{type(exc).__name__}: {exc}\n{tb[-1200:]}",
            })

print(json.dumps({"files_checked": len(py_files), "findings": findings}))
sys.exit(0 if not findings else 1)
"""


def run_syntax_stage(
    workspace_dir: Path,
    task: TaskSpec,
    sandbox: DockerSandbox,
) -> StageResult:
    """Parse, py_compile, and import-check generated Python files inside the Docker sandbox."""
    res = sandbox.run(
        workspace_dir,
        ["python", "-c", _SYNTAX_CHECK_SCRIPT, task.entrypoint or "app.py"],
        timeout_sec=min(60, sandbox.config.timeout_sec),
    )

    findings: list[Finding] = []
    files_checked = 0
    parsed = None
    if res.stdout.strip():
        # Take the last JSON line in case entrypoint printed during import
        for line in reversed(res.stdout.strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue

    if isinstance(parsed, dict):
        files_checked = int(parsed.get("files_checked", 0))
        for item in parsed.get("findings", []):
            findings.append(
                Finding(
                    tool="py_compile",
                    category="syntax",
                    file=str(item.get("file", task.entrypoint)),
                    line=item.get("line"),
                    col=item.get("col"),
                    rule=str(item.get("rule", "SYNTAX_ERROR")),
                    severity="error",
                    message=str(item.get("message", "Syntax/build error")),
                )
            )
    elif res.exit_code != 0:
        findings.append(
            Finding(
                tool="py_compile",
                category="syntax",
                file=task.entrypoint,
                rule="SANDBOX_SYNTAX_ERROR",
                severity="error",
                message=(res.stderr or res.stdout or "Syntax stage failed").strip()[:1500],
            )
        )

    passed = res.exit_code == 0 and not findings and not res.timed_out
    summary = (
        f"Syntax & import check passed ({files_checked} files checked)."
        if passed
        else f"Syntax & import check failed with {len(findings)} error(s)."
    )
    return StageResult(
        name="syntax",
        passed=passed,
        duration_sec=res.duration_sec,
        exit_code=res.exit_code,
        summary=summary,
        findings=findings,
        stdout=res.stdout,
        stderr=res.stderr,
        metadata={"files_checked": files_checked},
    )
