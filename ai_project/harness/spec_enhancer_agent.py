"""Third, unrelated LLM agent for fleshing out sparse user requirements and tests.

WHY A 3RD UNRELATED LLM?
------------------------
Inexperienced programmers often write short, underspecified software ideas or minimal
tests (e.g., "build a task tracker CLI with JSON storage"). Because this Spec Enhancer
uses its own independent `llm.spec_enhancer` configuration in `config.yaml` (and can be
pointed at a completely different provider/model in the GUI), it expands requirements,
formalizes a concrete interface contract, and writes thorough edge-case pytest suites
BEFORE the Code Generation Agent and Refinement Agent ever run.

The GUI always displays the 3rd LLM's proposed additions for user review/editing before
saving to `tasks/<task_id>/`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from harness.code_agent import _strip_outer_markdown_fence
from harness.llm_client import LLMClient, LLMMessage, LLMResponse

SECTION_RE = re.compile(r"^===\s*([A-Z0-9_]+)\s*===\s*$", re.MULTILINE)
BLOCK_TEMPLATE = r"<<<{tag}>>>\s*\r?\n?(?P<body.*?)\r?\n?<<<END_{tag}>>>"
TEST_FILE_RE = re.compile(
    r"<<<TEST_FILE:\s*(?P<path>[^>\r\n]+?)>>>\s*\r?\n(?P<content>.*?)\r?\n?<<<END_TEST_FILE>>>",
    re.DOTALL,
)


@dataclass
class SpecEnhancementRequest:
    software_type: str
    project_name: str
    language: str = "python"
    framework: str = ""
    entrypoint: str = "app.py"
    dependencies: str = ""
    satisfaction_criteria: str = ""
    raw_requirements: str = ""
    raw_interface_contract: str = ""
    existing_tests: dict[str, str] = field(default_factory=dict)
    enhance_requirements: bool = True
    enhance_tests: bool = True


@dataclass
class SpecEnhancementResult:
    improvement_notes: list[str]
    enhanced_requirements: str
    enhanced_interface_contract: str
    suggested_dependencies: str
    suggested_satisfaction_criteria: str
    generated_tests: dict[str, str]
    raw_response: str
    llm_response: LLMResponse


def _load_prompt_sections(template_path: Path) -> dict[str, str]:
    text = template_path.read_text(encoding="utf-8")
    matches = list(SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[m.group(1).strip()] = text[start:end].strip()
    return sections


def _extract_block(text: str, tag: str) -> str:
    pattern = re.compile(
        rf"<<<{tag}>>>\s*\r?\n?(?P<body>.*?)\r?\n?<<<END_{tag}>>>",
        re.DOTALL,
    )
    match = pattern.search(text)
    return match.group("body").strip() if match else ""


def _sanitize_test_path(raw_path: str) -> str | None:
    """Ensure generated test paths stay safely inside `tests/`."""
    clean = raw_path.strip().strip("`\"'").replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return None
    if not clean.startswith("tests/"):
        clean = f"tests/{clean}"
    if not clean.endswith(".py"):
        clean = f"{clean}.py"
    return clean


def parse_enhancer_response(
    response_text: str,
    fallback_req: SpecEnhancementRequest,
) -> tuple[list[str], str, str, str, str, dict[str, str]]:
    """Parse structured blocks emitted by the 3rd LLM with safe fallbacks."""
    summary_raw = _extract_block(response_text, "SUMMARY")
    notes = [
        line.lstrip("-*• ").strip()
        for line in summary_raw.splitlines()
        if line.strip()
    ]

    enhanced_req = _extract_block(response_text, "REQUIREMENTS") or fallback_req.raw_requirements
    enhanced_contract = (
        _extract_block(response_text, "INTERFACE_CONTRACT")
        or fallback_req.raw_interface_contract
    )
    deps = _extract_block(response_text, "DEPENDENCIES") or fallback_req.dependencies
    criteria = (
        _extract_block(response_text, "SATISFACTION_CRITERIA")
        or fallback_req.satisfaction_criteria
    )

    generated_tests: dict[str, str] = {}
    for match in TEST_FILE_RE.finditer(response_text):
        rel = _sanitize_test_path(match.group("path"))
        if rel:
            generated_tests[rel] = _strip_outer_markdown_fence(match.group("content"))

    # If the model ignored delimiters and returned plain prose, don't lose its output
    if not notes and not _extract_block(response_text, "REQUIREMENTS") and not generated_tests:
        notes = ["3rd LLM returned unstructured guidance; appended to requirements for review."]
        enhanced_req = (
            f"{fallback_req.raw_requirements.strip()}\n\n"
            f"--- 3rd LLM Additions ---\n{response_text.strip()}"
        ).strip()

    return notes, enhanced_req, enhanced_contract, deps, criteria, generated_tests


class SpecEnhancerAgent:
    """Independent 3rd LLM agent that fleshes out user requirements and pytest suites."""

    def __init__(self, llm_client: LLMClient, prompt_template_path: Path) -> None:
        self.llm = llm_client
        self.sections = _load_prompt_sections(prompt_template_path)

    def enhance(self, req: SpecEnhancementRequest, *, seed: int | None = None) -> SpecEnhancementResult:
        system_prompt = self.sections.get("SYSTEM", "")
        user_template = self.sections.get("USER", "{raw_requirements}")

        if req.existing_tests:
            existing_tests_block = "\n\n".join(
                f"<<<TEST_FILE: {rel}>>>\n{content}\n<<<END_TEST_FILE>>>"
                for rel, content in sorted(req.existing_tests.items())
            )
        else:
            existing_tests_block = "(none provided yet)"

        user_prompt = user_template.format(
            software_type=req.software_type or "Python Application",
            project_name=req.project_name or "Untitled Project",
            language=req.language or "python",
            framework=req.framework or "(none / standard library)",
            entrypoint=req.entrypoint or "app.py",
            dependencies=req.dependencies or "(standard library only)",
            satisfaction_criteria=req.satisfaction_criteria
            or "All functional tests pass with zero syntax, static, or critical security findings.",
            enhance_requirements="YES" if req.enhance_requirements else "NO (keep user requirements mostly intact)",
            enhance_tests="YES" if req.enhance_tests else "NO (do not generate new test files)",
            raw_requirements=req.raw_requirements.strip() or "(empty — please draft from project name & software type)",
            raw_interface_contract=req.raw_interface_contract.strip() or "(none specified)",
            existing_tests=existing_tests_block,
        )

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        llm_resp = self.llm.chat(
            messages,
            agent_role="spec_enhancer_agent",
            iteration=0,
            seed=seed,
            metadata={
                "software_type": req.software_type,
                "project_name": req.project_name,
                "enhance_requirements": req.enhance_requirements,
                "enhance_tests": req.enhance_tests,
            },
        )

        notes, enh_req, enh_contract, deps, criteria, gen_tests = parse_enhancer_response(
            llm_resp.content, req
        )

        # Respect scope toggles cleanly even if the LLM emitted extra sections
        if not req.enhance_requirements:
            enh_req = req.raw_requirements
            enh_contract = req.raw_interface_contract
        if not req.enhance_tests:
            gen_tests = {}

        return SpecEnhancementResult(
            improvement_notes=notes,
            enhanced_requirements=enh_req,
            enhanced_interface_contract=enh_contract,
            suggested_dependencies=deps,
            suggested_satisfaction_criteria=criteria,
            generated_tests=gen_tests,
            raw_response=llm_resp.content,
            llm_response=llm_resp,
        )
