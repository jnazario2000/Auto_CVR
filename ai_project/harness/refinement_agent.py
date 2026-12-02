"""Pure LLM Refinement Agent.

Takes ONLY the structured deterministic verification report and `repair_template.txt`,
and calls the refinement LLM to synthesize the next repair prompt for `code_agent.py`.
By architectural contract, it NEVER inspects raw source code unprompted or judges code on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
    truncated_by_tokens: bool = False
    token_warnings: list[str] = field(default_factory=list)


def _load_prompt_sections(template_path: Path) -> dict[str, str]:
    text = template_path.read_text(encoding="utf-8")
    matches = list(SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[m.group(1).strip()] = text[start:end].strip()
    return sections


def _build_verbatim_evidence_appendix(
    report: IterationReport,
    *,
    max_tests: int = 10,
    max_findings: int = 30,
    max_tb_chars: int = 900,
) -> str:
    """Build a lossless deterministic appendix of exact syntax errors, failing test contexts,
    and file:line static/security findings directly from the structured IterationReport.

    Ensures the Code Generation Agent always sees exact failing assertions, test comments,
    and line numbers even if the refinement LLM summarizes aggressively.
    """
    sections: list[str] = []

    syntax_findings = [f for f in report.ranked_findings if f.category == "syntax"]
    if syntax_findings:
        lines = ["### Exact Syntax / Import Errors (Fix First)"]
        for f in syntax_findings[:max_findings]:
            loc = f"{f.file}:{f.line}" if f.line else f.file
            lines.append(f"- `{loc}` [{f.tool} {f.rule}]: {f.message[:max_tb_chars]}")
        sections.append("\n".join(lines))

    if report.failing_tests:
        lines = [
            f"### Exact Failing Tests ({len(report.failing_tests)} failing — Fix Before Static Lint)"
        ]
        for tc in report.failing_tests[:max_tests]:
            summary = (tc.message or "").splitlines()[0].strip() if tc.message else ""
            lines.append(f"- **`{tc.nodeid}`**: {summary}")
            if tc.traceback:
                tb = tc.traceback.strip()
                if len(tb) > max_tb_chars:
                    tb = tb[: max_tb_chars - 30].rstrip() + "\n... [traceback trimmed]"
                lines.append(f"```text\n{tb}\n```")
        if len(report.failing_tests) > max_tests:
            lines.append(
                f"- ... and {len(report.failing_tests) - max_tests} additional failing test(s)."
            )
        sections.append("\n".join(lines))

    sec_and_static = [
        f for f in report.ranked_findings if f.category in ("security", "static")
    ]
    if sec_and_static:
        lines = [
            f"### Exact Security & Static Findings ({len(sec_and_static)} item(s) — Fix After Functional Tests)"
        ]
        for f in sec_and_static[:max_findings]:
            loc = f"{f.file}:{f.line}" if f.line else f.file
            first_msg = (f.message or "").splitlines()[0].strip()
            lines.append(f"- `{loc}` [{f.category} | {f.tool} {f.rule}]: {first_msg}")
        sections.append("\n".join(lines))

    if not sections:
        return ""
    return "## Verbatim Verification Evidence (Authoritative)\n\n" + "\n\n".join(sections)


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
        token_warnings: list[str] = []
        truncated_any = False

        def _record_trunc(resp: LLMResponse, label: str) -> None:
            nonlocal truncated_any
            if resp.truncated_by_tokens:
                truncated_any = True
                limit_str = (
                    f"/{resp.max_tokens_configured:,}" if resp.max_tokens_configured else ""
                )
                fr_str = f" (finish_reason={resp.finish_reason})" if resp.finish_reason else ""
                token_warnings.append(
                    f"Refinement Agent ({resp.model}) ran out of output tokens during {label}: "
                    f"used {resp.completion_tokens:,}{limit_str} tokens{fr_str}. "
                    "Increase `llm.refinement_agent.max_tokens` in `config.yaml`."
                )

        _record_trunc(llm_resp, f"Iteration {report.iteration} refinement")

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
            _record_trunc(retry_resp, f"Iteration {report.iteration} refinement retry")
            if retry_resp.content.strip():
                llm_resp = retry_resp
                repair_text = retry_resp.content.strip()
            else:
                # Never return an empty string to code_agent on iter > 1
                truncated_any = True
                token_warnings.append(
                    f"Refinement Agent ({llm_resp.model}) returned empty output twice (likely "
                    "exhausted `max_tokens` during reasoning) — fell back to raw report excerpt."
                )
                repair_text = report_md[:4000].strip()

        appendix = _build_verbatim_evidence_appendix(
            report, max_findings=max_findings
        )
        if appendix:
            repair_text = f"{repair_text}\n\n{appendix}"

        return RefinementResult(
            repair_prompt=repair_text,
            report_markdown=report_md,
            llm_response=llm_resp,
            truncated_by_tokens=truncated_any,
            token_warnings=token_warnings,
        )
