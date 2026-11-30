"""Loads task definitions, requirements, interface contracts, and test suites from tasks/."""

from __future__ import annotations

import re
from pathlib import Path
from pydantic import BaseModel, Field

SECTION_RE = re.compile(r"^===\s*([A-Z0-9_]+)\s*===\s*$", re.MULTILINE)


class TaskSpec(BaseModel):
    task_id: str
    name: str
    language: str = "python"
    framework: str = ""
    entrypoint: str = "app.py"
    dependencies: list[str] = Field(default_factory=list)
    satisfaction_criteria: str = ""
    harness_instructions: str = ""
    requirements: str = ""
    interface_contract: str = ""
    test_manifest: str = ""
    raw_text: str = ""
    task_dir: Path
    tests_root: Path | None = None
    functional_test_relpath: str = "tests"
    security_test_relpath: str | None = None

    def build_requirements_block(self) -> str:
        """Assemble the complete task specification given to the code generation agent."""
        parts: list[str] = [f"# Task: {self.name} ({self.task_id})"]
        if self.dependencies:
            parts.append(f"Dependencies: {', '.join(self.dependencies)}")
        if self.entrypoint:
            parts.append(f"Entrypoint: {self.entrypoint}")
        if self.satisfaction_criteria:
            parts.append(f"Satisfaction Criteria: {self.satisfaction_criteria}")
        if self.harness_instructions:
            parts.append("## Harness Instructions\n" + self.harness_instructions.strip())
        if self.requirements:
            parts.append("## Requirements\n" + self.requirements.strip())
        if self.interface_contract:
            parts.append("## Interface Contract\n" + self.interface_contract.strip())
        if not self.requirements and self.raw_text:
            parts.append(self.raw_text.strip())
        return "\n\n".join(parts)

    def collect_test_files(self) -> dict[str, bytes]:
        """Return mapping of relative sandbox path -> file bytes for all task tests."""
        if not self.tests_root or not self.tests_root.exists():
            return {}
        collected: dict[str, bytes] = {}
        for file_path in sorted(self.tests_root.rglob("*")):
            if not file_path.is_file():
                continue
            if "__pycache__" in file_path.parts or file_path.suffix == ".pyc":
                continue
            rel = file_path.relative_to(self.task_dir).as_posix()
            collected[rel] = file_path.read_bytes()
        return collected


def _parse_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return {}
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        key = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[key] = text[start:end].strip()
    return sections


def _parse_metadata(meta_text: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in meta_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        data[k.strip().lower()] = v.strip()
    return data


def load_task(tasks_dir: Path, task_id_or_path: str | Path) -> TaskSpec:
    """Load a task from tasks/<task_id>/ or a direct path to a task folder/file."""
    candidate = Path(task_id_or_path)
    if not candidate.exists():
        candidate = tasks_dir / str(task_id_or_path)

    if candidate.is_dir():
        task_dir = candidate.resolve()
        # Look for <folder_name>.txt first, then task.txt, then any single .txt
        possible_files = [
            task_dir / f"{task_dir.name}.txt",
            task_dir / "task.txt",
        ]
        txt_file = next((p for p in possible_files if p.exists()), None)
        if txt_file is None:
            txts = sorted(task_dir.glob("*.txt"))
            if not txts:
                raise FileNotFoundError(f"No task .txt file found inside {task_dir}")
            txt_file = txts[0]
    elif candidate.is_file():
        txt_file = candidate.resolve()
        task_dir = txt_file.parent
    else:
        # Also allow tasks/<task_id>.txt directly
        alt = tasks_dir / f"{task_id_or_path}.txt"
        if alt.exists():
            txt_file = alt.resolve()
            task_dir = txt_file.parent
        else:
            raise FileNotFoundError(
                f"Task '{task_id_or_path}' not found in {tasks_dir}"
            )

    raw_text = txt_file.read_text(encoding="utf-8")
    sections = _parse_sections(raw_text)
    meta = _parse_metadata(sections.get("TASK_METADATA", ""))

    task_id = meta.get("task_id", task_dir.name if candidate.is_dir() else txt_file.stem)
    name = meta.get("name", task_id)
    deps_raw = meta.get("dependencies", "")
    dependencies = [d.strip() for d in deps_raw.split(",") if d.strip()]

    func_rel = meta.get("test_dir", "tests").strip().strip("/")
    sec_rel = meta.get("security_test_dir", "").strip().strip("/") or None

    tests_root = task_dir / "tests"
    if not tests_root.exists():
        # Check if func_rel itself exists directly under task_dir
        alt_tests = task_dir / func_rel
        tests_root = alt_tests if alt_tests.exists() else None

    if sec_rel and not (task_dir / sec_rel).exists():
        sec_rel = None

    return TaskSpec(
        task_id=task_id,
        name=name,
        language=meta.get("language", "python"),
        framework=meta.get("framework", ""),
        entrypoint=meta.get("entrypoint", "app.py"),
        dependencies=dependencies,
        satisfaction_criteria=meta.get("satisfaction_criteria", ""),
        harness_instructions=sections.get("HARNESS_INSTRUCTIONS", ""),
        requirements=sections.get("REQUIREMENTS", raw_text if not sections else ""),
        interface_contract=sections.get("INTERFACE_CONTRACT", ""),
        test_manifest=sections.get("TEST_MANIFEST", ""),
        raw_text=raw_text,
        task_dir=task_dir,
        tests_root=tests_root,
        functional_test_relpath=func_rel,
        security_test_relpath=sec_rel,
    )
