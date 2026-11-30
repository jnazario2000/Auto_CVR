"""Pure LLM Refinement Agent.

Takes ONLY the structured deterministic verification report and `repair_template.txt`,
and calls the refinement LLM to synthesize the next repair prompt for `code_agent.py`.
By architectural contract, it NEVER inspects raw source code unprompted or judges code on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from harness.llm_client import LLMClient, LLMMessage, LLMResponse
from harness.report.generator import render_report_markdown
from harness.report.schema import IterationReport
from harness.task_loader import TaskSpec

SECTION_RE = re.compile(r"^===\s*([A-Z0-9_]+)\s*===\s*$", re.MULTILINE)


@dataclass
class RefinementResult:
    repair_prompt: str
    report_markdown: str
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


class RefinementAgent:
    """Pure refinement LLM translating structured verification reports into repair prompts."""

    def __init__(self, llm_client: LLMClient, repair_template_path: Path) -> None:
        self.llm = llm_client
        self.sections = _load_prompt_sections(repair_template_path)

    def create_repair_prompt(
        self,
        task: TaskSpec,
        report: IterationReport,
        *,
        seed: int | None = None,
        max_findings: int = 30,
        include_graph: bool = True,
    ) -> RefinementResult:
        """Call the refinement LLM strictly on the structured report to produce the next prompt."""
        report_md = render_report_markdown(
            report,
            max_findings=max_findings,
            include_graph=include_graph,
        )
        # Keep report safely within provider per-request token limits (e.g. Groq 8K TPM)
        max_chars = getattr(self.llm.config, "repair_prompt_max_chars", 16000)
        if len(report_md) > max_chars:
            report_md = (
                report_md[: max_chars - 120]
                + "\n\n... [report truncated to fit LLM request token budget]\n"
            )
        system_prompt = self.sections.get("SYSTEM", "")
        user_template = self.sections.get("USER", "{structured_report}")
        user_prompt = user_template.format(
            iteration=report.iteration,
            next_iteration=report.iteration + 1,
            task_id=task.task_id,
            task_name=task.name,
            satisfaction_criteria=task.satisfaction_criteria or "Pass all tests and verification stages.",
            structured_report=report_md,
        )

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        llm_resp = self.llm.chat(
            messages,
            agent_role="refinement_agent",
            iteration=report.iteration,
            seed=seed,
            metadata={
                "task_id": task.task_id,
                "include_graph": include_graph,
                "tests_failed": report.tests_failed,
                "findings_count": len(report.ranked_findings),
            },
        )
        repair_text = llm_resp.content.strip()
        # Guard against reasoning models exhausting max_tokens on thinking and returning empty text
        if not repair_text:
            retry_messages = [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(
                    role="user",
                    content=(
                        user_prompt
                        + "\n\nIMPORTANT: Output the concise repair prompt directly (do not leave the final answer empty)."
                    ),
                ),
            ]
            retry_resp = self.llm.chat(
                retry_messages,
                agent_role="refinement_agent",
                iteration=report.iteration,
                seed=seed,
                metadata={
                    "task_id": task.task_id,
                    "include_graph": include_graph,
                    "empty_refinement_retry": True,
                },
            )
            if retry_resp.content.strip():
                llm_resp = retry_resp
                repair_text = retry_resp.content.strip()
            else:
                # Never return an empty string to code_agent on iter > 1
                repair_text = report_md[:4000].strip()

        return RefinementResult(
            repair_prompt=repair_text,
            report_markdown=report_md,
            llm_response=llm_resp,
        )
