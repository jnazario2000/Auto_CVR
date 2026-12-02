"""Code Generation Agent: constructs prompts (requirements + feedback),
calls LLMClient, and extracts multi-file software artifacts from the response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from harness.llm_client import LLMClient, LLMMessage, LLMResponse
from harness.task_loader import TaskSpec

SECTION_RE = re.compile(r"^===\s*([A-Z0-9_]+)\s*===\s*$", re.MULTILINE)

# Primary format: <<<FILE: relative/path.py>>> ... <<<END_FILE>>>
# Tolerates occasional LLM bracket typos like `<<<END_FILE>` or `<<<<<<<END_FILE>>>`
# while using a negative lookbehind `(?<!<)` so extra `<` characters are never left inside code.
PRIMARY_FILE_RE = re.compile(
    r"(?<!<)<{2,}\s*FILE:\s*(?P<path>[^>\r\n]+?)\s*>{1,}\s*\r?\n"
    r"(?P<content>.*?)\r?\n?(?<!<)<{2,}\s*END_FILE\s*>{1,}",
    re.DOTALL,
)
OPEN_FILE_MARKER_RE = re.compile(r"(?<!<)<{2,}\s*FILE:\s*[^>\r\n]+?\s*>{1,}")
CLOSE_FILE_MARKER_RE = re.compile(r"(?<!<)<{2,}\s*END_FILE\s*>{1,}")

# Fallback 1: Heading or bold filename right before a fenced code block
HEADING_FENCE_RE = re.compile(
    r"(?:^|\n)(?:#{1,6}\s*(?:File:\s*)?|\*\*(?:File:\s*)?|File:\s*)`?(?P<path>[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`?\*{0,2}\s*\r?\n```[A-Za-z0-9_+-]*\s*\r?\n(?P<content>.*?)\r?\n```",
    re.DOTALL,
)

# Fallback 2: Fenced code block whose info string includes a path (```python:app.py or ```python app.py)
INFOSTRING_FENCE_RE = re.compile(
    r"```[A-Za-z0-9_+-]*[:\s]+(?P<path>[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)\s*\r?\n(?P<content>.*?)\r?\n```",
    re.DOTALL,
)

DISALLOWED_TOP_LEVEL = {".git", "reports", "tests", "security_tests"}


@dataclass
class CodeGenerationResult:
    files: dict[str, str]
    extracted_paths: list[str]
    raw_response: str
    llm_response: LLMResponse
    truncated_by_tokens: bool = False
    token_warnings: list[str] = field(default_factory=list)


def _check_output_truncation(resp: LLMResponse, *, context_label: str) -> str | None:
    """Detect when a CodeAgent response was cut short by output token limits."""
    opened = len(OPEN_FILE_MARKER_RE.findall(resp.content or ""))
    closed = len(CLOSE_FILE_MARKER_RE.findall(resp.content or ""))
    has_unclosed_file = opened > closed
    max_tok = resp.max_tokens_configured or 0
    if resp.truncated_by_tokens:
        limit_str = f"/{max_tok:,}" if max_tok else ""
        fr_str = f" (finish_reason={resp.finish_reason})" if resp.finish_reason else ""
        return (
            f"Code Agent ({resp.model}) ran out of output tokens during {context_label}: "
            f"used {resp.completion_tokens:,}{limit_str} completion tokens{fr_str}"
            + (
                f" and cut off mid-file ({opened} opened vs {closed} closed file blocks)."
                if has_unclosed_file
                else "; response was truncated before finishing."
            )
            + " Increase `llm.code_agent.max_tokens` in `config.yaml` or switch to a model with a larger output limit."
        )
    if has_unclosed_file:
        limit_str = f"/{max_tok:,}" if max_tok else ""
        return (
            f"Code Agent ({resp.model}) response ended with an unclosed file block during {context_label} "
            f"({opened} opened vs {closed} closed; {resp.completion_tokens:,}{limit_str} output tokens) — "
            "the model likely ran out of output tokens before closing `<<<END_FILE>>>`."
        )
    return None


def _load_prompt_sections(template_path: Path) -> dict[str, str]:
    text = template_path.read_text(encoding="utf-8")
    matches = list(SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[m.group(1).strip()] = text[start:end].strip()
    return sections


def sanitize_relative_path(raw_path: str) -> str | None:
    """Normalize and validate an extracted relative file path."""
    cleaned = raw_path.strip().strip("`\"'").replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        return None
    first = Path(cleaned).parts[0]
    if first in DISALLOWED_TOP_LEVEL:
        return None
    return cleaned


OUTER_FENCE_RE = re.compile(
    r"^\s*```[A-Za-z0-9_+-]*\s*\r?\n(?P<body>.*?)\r?\n```\s*$",
    re.DOTALL,
)

# Patterns indicating an LLM degenerated into lazy omission stubs instead of a complete file
PLACEHOLDER_STUB_RE = re.compile(
    r"(?:#\s*placeholder\b"
    r"|rest of the (?:original )?file (?:remains )?unchanged"
    r"|original code continues"
    r"|truncated for brevity"
    r"|\(\s*logic unchanged\s*\)"
    r"|remaining (?:methods|code|implementation) unchanged)",
    re.IGNORECASE,
)


def _strip_outer_markdown_fence(content: str) -> str:
    """Remove accidental ```lang ... ``` wrappers that LLMs sometimes place inside <<<FILE>>> blocks."""
    match = OUTER_FENCE_RE.match(content)
    return match.group("body") if match else content


def _sanitize_extracted_content(rel_path: str, content: str) -> str:
    """Normalize stray non-printable Unicode whitespace (e.g. U+00A0) in generated Python files."""
    if not rel_path.endswith(".py"):
        return content
    return (
        content.replace("\u00a0", " ")
        .replace("\u2007", " ")
        .replace("\u202f", " ")
        .replace("\u200b", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\ufeff", "")
    )


def _python_compiles(source: str, filename: str) -> SyntaxError | None:
    try:
        compile(source, filename, "exec")
        return None
    except SyntaxError as exc:
        return exc


def _detect_corrupted_python_overwrite(
    rel_path: str,
    new_content: str,
    prev_content: str | None,
) -> str | None:
    """Detect degenerated/placeholder-stubbed overwrites that would destroy a previously valid .py file."""
    if not rel_path.endswith(".py") or not prev_content:
        return None
    # Only guard overwrites of files that previously compiled cleanly
    if _python_compiles(prev_content, rel_path) is not None:
        return None

    syntax_err = _python_compiles(new_content, rel_path)
    has_placeholder = bool(PLACEHOLDER_STUB_RE.search(new_content))
    shrank_heavily = len(prev_content) >= 300 and len(new_content) < int(len(prev_content) * 0.75)

    if syntax_err is not None and (has_placeholder or shrank_heavily):
        return (
            f"syntax error ({syntax_err.msg} at line {syntax_err.lineno}) "
            f"with degeneration/truncation ({len(new_content)} vs {len(prev_content)} chars)"
        )
    if has_placeholder and shrank_heavily:
        return (
            f"lazy placeholder/omission stub truncated file from "
            f"{len(prev_content)} to {len(new_content)} chars"
        )
    return None


def extract_files_from_response(response_text: str) -> dict[str, str]:
    """Extract {relative_path: file_contents} from LLM output using strict + fallback parsers."""
    extracted: dict[str, str] = {}

    for match in PRIMARY_FILE_RE.finditer(response_text):
        rel = sanitize_relative_path(match.group("path"))
        if rel:
            body = _strip_outer_markdown_fence(match.group("content"))
            extracted[rel] = _sanitize_extracted_content(rel, body)

    if extracted:
        return extracted

    for pattern in (HEADING_FENCE_RE, INFOSTRING_FENCE_RE):
        for match in pattern.finditer(response_text):
            rel = sanitize_relative_path(match.group("path"))
            if rel and rel not in extracted:
                extracted[rel] = _sanitize_extracted_content(rel, match.group("content"))
        if extracted:
            return extracted

    return extracted


def _extract_mentioned_files(text: str, existing_files: dict[str, str]) -> list[str]:
    """Find workspace files mentioned in feedback, ordered by earliest mention (Priority 1 first).

    Matches full relative paths, basenames (e.g. ``game.py``), and dotted module prefixes
    (e.g. ``game.PacManGame`` or ``board.Board``) so feedback written in module notation
    still prioritizes the right source files.
    """
    if not text or not existing_files:
        return []
    hits: list[tuple[int, str]] = []
    for rel in sorted(existing_files.keys()):
        positions: list[int] = []
        m_rel = re.search(rf"(?<![A-Za-z0-9_/.-]){re.escape(rel)}(?![A-Za-z0-9_.-])", text)
        if m_rel:
            positions.append(m_rel.start())
        name = Path(rel).name
        m_name = re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(name)}(?![A-Za-z0-9_.-])", text)
        if m_name:
            positions.append(m_name.start())
        if rel.endswith(".py"):
            stem = Path(rel).stem
            if len(stem) >= 2 and stem != "__init__":
                m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(stem)}\.", text)
                if m:
                    positions.append(m.start())
        if positions:
            hits.append((min(positions), rel))
    hits.sort(key=lambda item: (item[0], item[1]))
    return [rel for _, rel in hits]


def _truncate_at_line_boundary(text: str, max_chars: int, notice: str) -> str:
    """Truncate text cleanly at a newline boundary without exceeding max_chars."""
    if len(text) <= max_chars:
        return text
    keep = max(200, max_chars - len(notice) - 2)
    cut = text[:keep]
    last_nl = cut.rfind("\n")
    if last_nl > keep // 2:
        cut = cut[:last_nl]
    return cut.rstrip() + "\n" + notice


def _format_current_files(
    files: dict[str, str],
    *,
    priority_files: list[str] | None = None,
    feedback_text: str = "",
    max_total_chars: int = 12000,
) -> str:
    """Render a compact project file manifest plus priority suspect/referenced file contents.

    Prioritizes complete contents of the files implicated by verification findings and
    strictly enforces ``max_total_chars`` so multi-file projects stay safely under strict
    API request-size caps (e.g. Groq's 8,000 TPM limit) without silently truncating the
    primary suspect file or overflowing the budget with lower-priority files.
    """
    if not files:
        return "(no files generated yet)"

    # 1. Always show a compact manifest of every existing file so the agent knows the tree
    manifest_lines = ["### Existing Workspace File Manifest (unchanged files are preserved automatically):"]
    for rel, content in sorted(files.items()):
        n_lines = content.count("\n") + 1
        manifest_lines.append(f"- `{rel}` ({n_lines} lines, {len(content)} chars)")
    manifest_block = "\n".join(manifest_lines)

    # 2. Select files: when priority_files or feedback explicitly implicate files,
    # include ONLY those targeted files so untouched modules do not bloat token usage.
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(rel: str) -> None:
        if rel in files and rel not in seen:
            seen.add(rel)
            ordered.append(rel)

    # Prioritize feedback appearance order first (Priority 1 regressions appear at the top),
    # followed by graph-localized priority_files.
    for rel in _extract_mentioned_files(feedback_text, files):
        _add(rel)
    for rel in priority_files or []:
        _add(rel)
    # When no verification-guided priority_files are supplied (e.g. baseline_raw mode),
    # include remaining workspace files after any mentioned files so the baseline agent
    # can inspect its full project within budget rather than being blinded to files not
    # named in a raw pytest assertion line.
    if not ordered or not priority_files:
        for common in ("game.py", "app.py", "main.py", "db.py", "repos/schema.py"):
            _add(common)
        for rel in sorted(files.keys()):
            _add(rel)

    # 3. Include complete contents of top priority files strictly within max_total_chars
    header = (
        "### Relevant File Contents (prioritized by verification findings):"
        if priority_files
        else "### Current Project File Contents:"
    )
    blocks: list[str] = [manifest_block, "", header]
    omitted_reserve = 160
    effective_budget = max(1200, max_total_chars - omitted_reserve)
    used = len(manifest_block) + len(header) + 6
    included_count = 0

    for rel in ordered:
        content = files[rel]
        entry = (
            f"--- EXISTING FILE (READ-ONLY): {rel} ---\n"
            f"{content}\n"
            f"--- END EXISTING FILE: {rel} ---"
        )
        if used + len(entry) + 2 > effective_budget:
            if included_count == 0:
                # Always include at least the top suspect file (cleanly trimmed only if gigantic)
                room = max(800, effective_budget - used - 100)
                truncated = _truncate_at_line_boundary(
                    content,
                    room,
                    "... [truncated to fit token budget]",
                )
                trunc_entry = (
                    f"--- EXISTING FILE (READ-ONLY): {rel} ---\n"
                    f"{truncated}\n"
                    f"--- END EXISTING FILE: {rel} ---"
                )
                blocks.append(trunc_entry)
                used += len(trunc_entry) + 2
                included_count += 1
            continue
        blocks.append(entry)
        used += len(entry) + 2
        included_count += 1

    omitted = len(files) - included_count
    if omitted > 0:
        blocks.append(
            f"\n({omitted} other unchanged file(s) omitted to fit token budget — they remain intact in the workspace unless you output replacements.)"
        )
    return "\n\n".join(blocks)


def _build_compact_task_spec(task: TaskSpec, max_chars: int = 3500) -> str:
    """Compact specification for repair iterations (interface contract + core summary)."""
    parts = [f"# Task: {task.name} ({task.task_id}) | Entrypoint: {task.entrypoint}"]
    if task.dependencies:
        parts.append(f"Dependencies: {', '.join(task.dependencies)}")
    if task.satisfaction_criteria:
        parts.append(f"Satisfaction Criteria: {task.satisfaction_criteria}")
    if task.interface_contract:
        parts.append("## Interface Contract\n" + task.interface_contract.strip())
    elif task.requirements:
        parts.append("## Requirements (excerpt)\n" + task.requirements.strip())
    combined = "\n\n".join(parts)
    return _truncate_at_line_boundary(
        combined,
        max_chars,
        "... [truncated for repair budget]",
    )


class CodeAgent:
    """Generates initial software and iterative repairs based strictly on requirements + feedback."""

    def __init__(self, llm_client: LLMClient, prompt_template_path: Path) -> None:
        self.llm = llm_client
        self.sections = _load_prompt_sections(prompt_template_path)

    def generate(
        self,
        task: TaskSpec,
        *,
        iteration: int,
        seed: int | None = None,
        current_files: dict[str, str] | None = None,
        feedback: str | None = None,
        priority_files: list[str] | None = None,
    ) -> CodeGenerationResult:
        system_prompt = self.sections.get("SYSTEM", "")

        if iteration <= 1 or (not feedback and not current_files):
            req_block = task.build_requirements_block()
            user_template = self.sections.get("INITIAL_USER", "{task_requirements}")
            user_prompt = user_template.format(task_requirements=req_block)
        else:
            effective_feedback = feedback or "Fix any remaining test, static, or syntax failures while preserving passing code."
            # Strictly budget the full repair prompt (system + user) so multi-file apps
            # never trigger 413 Payload Too Large while keeping the top suspect file and
            # refinement feedback intact.
            total_budget = getattr(self.llm.config, "repair_prompt_max_chars", 21000)
            user_template = self.sections.get(
                "ITERATION_USER",
                "{task_requirements}\n\n{current_files}\n\n{feedback}",
            )
            template_overhead = len(system_prompt) + len(user_template) + 64
            available = max(4500, total_budget - template_overhead)

            max_fb = 5500 if total_budget <= 25000 else min(24000, int(available * 0.35))
            feedback_budget = min(
                max_fb, int(available * (0.30 if total_budget <= 25000 else 0.35))
            )
            feedback_capped = _truncate_at_line_boundary(
                effective_feedback,
                feedback_budget,
                "... [feedback truncated to fit token budget]",
            )
            max_spec = 3500 if total_budget <= 25000 else min(10000, int(available * 0.20))
            spec_budget = min(max_spec, int(available * 0.20))
            compact_spec = _build_compact_task_spec(task, max_chars=spec_budget)
            files_budget = max(2500, available - len(compact_spec) - len(feedback_capped))

            user_prompt = user_template.format(
                task_requirements=compact_spec,
                current_files=_format_current_files(
                    current_files or {},
                    priority_files=priority_files,
                    feedback_text=feedback_capped,
                    max_total_chars=files_budget,
                ),
                feedback=feedback_capped,
            )

        token_warnings: list[str] = []
        truncated_any = False

        def _note_truncation(resp: LLMResponse, label: str) -> None:
            nonlocal truncated_any
            warn = _check_output_truncation(resp, context_label=label)
            if warn:
                truncated_any = True
                if warn not in token_warnings:
                    token_warnings.append(warn)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        llm_resp = self.llm.chat(
            messages,
            agent_role="code_agent",
            iteration=iteration,
            seed=seed,
            metadata={"task_id": task.task_id, "has_feedback": bool(feedback)},
        )
        _note_truncation(llm_resp, f"Iteration {iteration} generation")

        extracted = extract_files_from_response(llm_resp.content)

        # Guard against agentic models emitting <tool_call> or hitting max_tokens before <<<END_FILE>>>
        if not extracted:
            retry_user = (
                user_prompt
                + "\n\nCRITICAL RETRY NOTICE: Your previous response produced 0 extractable files "
                + "(do NOT emit `<tool_call>` tags and keep docstrings/comments brief so every file "
                + "closes cleanly with `<<<END_FILE>>>`). Output the complete file(s) now using the "
                + "exact `<<<FILE: path>>> ... <<<END_FILE>>>` format."
            )
            retry_resp = self.llm.chat(
                [
                    LLMMessage(role="system", content=system_prompt),
                    LLMMessage(role="user", content=retry_user),
                ],
                agent_role="code_agent",
                iteration=iteration,
                seed=seed,
                metadata={
                    "task_id": task.task_id,
                    "has_feedback": bool(feedback),
                    "empty_extraction_retry": True,
                },
            )
            _note_truncation(retry_resp, f"Iteration {iteration} empty-extraction retry")
            retry_extracted = extract_files_from_response(retry_resp.content)
            if retry_extracted:
                llm_resp = retry_resp
                extracted = retry_extracted

        # On Iteration 1, if the model wrote helper modules but stopped before the required
        # entrypoint (e.g. wrote board.py/entities.py/ai.py without game.py), do one targeted
        # continuation so Iteration 1 starts with a runnable project instead of 0/0.
        if (
            iteration <= 1
            and task.entrypoint
            and extracted
            and task.entrypoint not in extracted
        ):
            saved_list = ", ".join(sorted(extracted.keys()))
            helper_budget = max(
                4000,
                getattr(self.llm.config, "repair_prompt_max_chars", 22000) - len(user_prompt) - 1000,
            )
            saved_block = _format_current_files(
                extracted,
                priority_files=sorted(extracted.keys()),
                max_total_chars=helper_budget,
            )
            cont_user = (
                f"You already created and saved: {saved_list}.\n"
                f"However, the required entrypoint `{task.entrypoint}` is still missing.\n\n"
                f"{saved_block}\n\n"
                f"## Task Requirements\n{_build_compact_task_spec(task, max_chars=4000)}\n\n"
                f"Output ONLY the missing required file(s) (especially `{task.entrypoint}` and any "
                f"launcher/config files required by the spec) using the exact "
                f"`<<<FILE: path>>> ... <<<END_FILE>>>` format."
            )
            cont_resp = self.llm.chat(
                [
                    LLMMessage(role="system", content=system_prompt),
                    LLMMessage(role="user", content=cont_user),
                ],
                agent_role="code_agent",
                iteration=iteration,
                seed=seed,
                metadata={
                    "task_id": task.task_id,
                    "has_feedback": False,
                    "missing_entrypoint_continuation": True,
                },
            )
            _note_truncation(cont_resp, f"Iteration {iteration} entrypoint continuation")
            cont_extracted = extract_files_from_response(cont_resp.content)
            if cont_extracted:
                extracted.update(cont_extracted)
                llm_resp = cont_resp

        # Guard against no-op repair responses that copy existing files back byte-for-byte unchanged
        prev_map = current_files or {}
        if iteration > 1 and prev_map and extracted:
            has_any_change = any(
                prev_map.get(rel) != body for rel, body in extracted.items()
            )
            if not has_any_change:
                emitted_names = ", ".join(sorted(extracted.keys()))
                retry_user = (
                    user_prompt
                    + f"\n\nCRITICAL RETRY NOTICE: Your previous response copied {emitted_names} "
                    + "byte-for-byte unchanged with ZERO actual edits. "
                    + "Do NOT echo unchanged code! First write a concrete `<<<PLAN>>>` ... `<<<END_PLAN>>>` "
                    + "checklist stating the exact code changes needed to fix the reported issues, "
                    + "then output ONLY the modified file(s) with those edits applied using "
                    + "`<<<FILE: path>>> ... <<<END_FILE>>>`."
                )
                retry_resp = self.llm.chat(
                    [
                        LLMMessage(role="system", content=system_prompt),
                        LLMMessage(role="user", content=retry_user),
                    ],
                    agent_role="code_agent",
                    iteration=iteration,
                    seed=seed,
                    metadata={
                        "task_id": task.task_id,
                        "has_feedback": bool(feedback),
                        "noop_overwrite_retry": True,
                    },
                )
                _note_truncation(retry_resp, f"Iteration {iteration} no-op retry")
                retry_extracted = extract_files_from_response(retry_resp.content)
                if retry_extracted:
                    llm_resp = retry_resp
                    extracted = retry_extracted

        # Guard against degenerated/placeholder-stubbed overwrites of previously valid .py files
        if iteration > 1 and prev_map and extracted:
            corrupted = {
                rel: reason
                for rel, body in extracted.items()
                if (reason := _detect_corrupted_python_overwrite(rel, body, prev_map.get(rel)))
                is not None
            }
            if corrupted:
                # Preserve any valid, non-corrupted files already emitted in the first response
                valid_first = {rel: body for rel, body in extracted.items() if rel not in corrupted}
                bad_names = ", ".join(sorted(corrupted.keys()))
                issue_list = "; ".join(f"{r}: {msg}" for r, msg in sorted(corrupted.items()))
                retry_user = (
                    user_prompt
                    + "\n\nCRITICAL RETRY NOTICE: Your previous response corrupted "
                    + issue_list
                    + f". Your valid edits to other files have already been saved. Output ONLY "
                    + f"the 100% complete, syntactically valid Python code for: {bad_names} "
                    + "(strictly NO `# placeholder`, `...`, or `# (rest of file unchanged)` omissions)."
                )
                retry_messages = [
                    LLMMessage(role="system", content=system_prompt),
                    LLMMessage(role="user", content=retry_user),
                ]
                retry_resp = self.llm.chat(
                    retry_messages,
                    agent_role="code_agent",
                    iteration=iteration,
                    seed=seed,
                    metadata={
                        "task_id": task.task_id,
                        "has_feedback": bool(feedback),
                        "corruption_retry": True,
                        "corrupted_files": sorted(corrupted.keys()),
                    },
                )
                _note_truncation(retry_resp, f"Iteration {iteration} corruption recovery retry")
                retry_extracted = extract_files_from_response(retry_resp.content)
                llm_resp = retry_resp
                extracted = dict(valid_first)
                for rel, body in retry_extracted.items():
                    if _detect_corrupted_python_overwrite(rel, body, prev_map.get(rel)) is None:
                        extracted[rel] = body

        # Merge updates with previous iteration files so partial repair patches keep intact files
        merged: dict[str, str] = dict(prev_map)
        merged.update(extracted)

        return CodeGenerationResult(
            files=merged,
            extracted_paths=sorted(extracted.keys()),
            raw_response=llm_resp.content,
            llm_response=llm_resp,
            truncated_by_tokens=truncated_any,
            token_warnings=token_warnings,
        )
