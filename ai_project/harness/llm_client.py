"""Unified LLM client supporting local (Ollama, OpenAI-compatible) and cloud
(OpenAI, Anthropic, Google Gemini) models, with retries, token counting, and JSONL logging.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from harness.config import ModelConfig


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""
    truncated_by_tokens: bool = False
    max_tokens_configured: int = 0


def _estimate_tokens(text: str) -> int:
    """Conservative fallback token count when a backend omits usage counts."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _format_llm_exception(exc: Exception) -> str:
    """Include concise HTTP response error bodies (e.g. Groq 413/429 JSON) in logs."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            body = (exc.response.text or "").strip()
        except Exception:  # noqa: BLE001
            body = ""
        if body:
            body_one_line = " ".join(body.split())[:800]
            return f"HTTPStatusError ({status}): {body_one_line}"
        return f"HTTPStatusError ({status}): {exc}"
    return f"{type(exc).__name__}: {exc}"


def _extract_status_code(exc: Exception | None) -> int | None:
    if exc is None:
        return None
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def classify_token_error(
    exc: Exception | None,
    err_text: str = "",
) -> tuple[str, str, str] | None:
    """Classify an LLM exception as a token/quota failure when applicable.

    Returns ``(kind, user_title, user_advice)`` or ``None`` if not a token/quota error.
    """
    status = _extract_status_code(exc)
    haystack = f"{err_text} {exc or ''}".lower()

    context_markers = (
        "context_length_exceeded",
        "maximum context length",
        "context length",
        "context window",
        "prompt is too long",
        "input token",
        "token count exceeds",
        "exceeds the maximum number of tokens",
        "request too large",
        "payload too large",
        "too many tokens",
        "max_prompt_tokens",
    )
    if status == 413 or any(m in haystack for m in context_markers):
        return (
            "context_length_exceeded",
            "Prompt Exceeded Model Context Token Limit",
            "The prompt (requirements + workspace files + feedback) exceeded this model's "
            "input token limit. Lower `repair_prompt_max_chars` in `config.yaml`, increase "
            "`extra_params.num_ctx` (for Ollama), or switch to a larger-context model.",
        )

    quota_markers = (
        "resource_exhausted",
        "insufficient_quota",
        "quota exceeded",
        "exceeded your current quota",
        "rate_limit",
        "rate limit",
        "too many requests",
        "tokens per minute",
        "tokens per day",
        "token limit",
        "credit balance",
        "out of credits",
        "billing",
    )
    if status == 429 or any(m in haystack for m in quota_markers):
        return (
            "quota_exhausted",
            "Model Ran Out of API Tokens / Quota Exhausted",
            "The LLM provider rejected the request because your token quota, credits, or "
            "rate limit was exhausted. Wait for the quota window to reset, swap to another "
            "model in `config.yaml` (or local Ollama), or update your API key in `.env` "
            "and recreate the GUI container (`docker compose up -d --force-recreate gui`).",
        )
    return None


class TokenLimitError(RuntimeError):
    """Raised when an LLM call fails due to exhausted API token quota or context limits."""

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        provider: str,
        model: str,
        agent_role: str,
        iteration: int,
        user_title: str,
        user_advice: str,
        raw_error: str,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.agent_role = agent_role
        self.iteration = iteration
        self.user_title = user_title
        self.user_advice = user_advice
        self.raw_error = raw_error


class RunCancelledError(Exception):
    """Raised when an active harness run is cancelled by the user mid-call."""


class LLMClient:
    """Provider-agnostic LLM client with retries, token tracking, and audit logging."""

    def __init__(
        self,
        model_config: ModelConfig,
        log_path: Path | None = None,
        mock_handler: Callable[[list[LLMMessage], dict[str, Any]], str] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        register_cancel_hook: Callable[[Callable[[], None]], None] | None = None,
        unregister_cancel_hook: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.config = model_config
        self.log_path = log_path
        self.mock_handler = mock_handler
        self.cancel_check = cancel_check
        self.register_cancel_hook = register_cancel_hook
        self.unregister_cancel_hook = unregister_cancel_hook
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0
        self.total_latency_sec = 0.0

    def _check_cancelled(self) -> None:
        if self.cancel_check is not None and self.cancel_check():
            raise RunCancelledError("Run stopped by user.")

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while True:
            self._check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        agent_role: str = "agent",
        iteration: int = 0,
        seed: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request with exponential-backoff retries and logging."""
        last_exc: Exception | None = None
        attempts = self.config.max_retries + 1

        for attempt in range(1, attempts + 1):
            self._check_cancelled()
            t0 = time.monotonic()
            try:
                response = self._dispatch(messages, seed=seed, metadata=metadata or {})
                self._check_cancelled()
                response.latency_sec = round(time.monotonic() - t0, 4)

                self.total_calls += 1
                self.total_prompt_tokens += response.prompt_tokens
                self.total_completion_tokens += response.completion_tokens
                self.total_latency_sec += response.latency_sec

                self._log_call(
                    messages=messages,
                    response=response,
                    agent_role=agent_role,
                    iteration=iteration,
                    seed=seed,
                    attempt=attempt,
                    error=None,
                    metadata=metadata or {},
                )
                return response
            except RunCancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if self.cancel_check is not None and self.cancel_check():
                    raise RunCancelledError("Run stopped by user.") from exc
                last_exc = exc
                elapsed = round(time.monotonic() - t0, 4)
                err_detail = _format_llm_exception(exc)
                self._log_call(
                    messages=messages,
                    response=None,
                    agent_role=agent_role,
                    iteration=iteration,
                    seed=seed,
                    attempt=attempt,
                    error=err_detail,
                    latency_sec=elapsed,
                    metadata=metadata or {},
                )
                if attempt < attempts:
                    status_code: int | None = None
                    if isinstance(exc, httpx.HTTPStatusError):
                        status_code = exc.response.status_code
                    else:
                        code_attr = getattr(exc, "code", None)
                        if isinstance(code_attr, int):
                            status_code = code_attr
                    # Non-retryable client errors (e.g., 400 bad request, 401/403 auth, 404 not found, 413 payload too large)
                    if status_code in (400, 401, 403, 404, 413, 422):
                        break
                    sleep_sec = self.config.retry_backoff_sec * (2 ** (attempt - 1))
                    # Respect HTTP 429 Retry-After headers (e.g. Groq / OpenAI / Gemini rate limits)
                    if status_code == 429:
                        ra_raw = (
                            exc.response.headers.get("retry-after", "")
                            if isinstance(exc, httpx.HTTPStatusError)
                            else ""
                        )
                        try:
                            ra_val = float(ra_raw)
                            sleep_sec = max(sleep_sec, min(ra_val + 1.5, 90.0))
                        except ValueError:
                            sleep_sec = max(sleep_sec, 15.0)
                    self._sleep_interruptible(sleep_sec)

        err_detail = _format_llm_exception(last_exc) if last_exc is not None else "unknown error"
        classified = classify_token_error(last_exc, err_detail)
        if classified is not None:
            kind, title, advice = classified
            raise TokenLimitError(
                f"{title} (agent={agent_role}, iter={iteration}, "
                f"provider={self.config.provider}, model={self.config.model}): "
                f"{advice} [Raw error: {err_detail}]",
                kind=kind,
                provider=self.config.provider,
                model=self.config.model,
                agent_role=agent_role,
                iteration=iteration,
                user_title=title,
                user_advice=advice,
                raw_error=err_detail,
            ) from last_exc

        raise RuntimeError(
            f"LLM call failed after {attempts} attempts "
            f"(provider={self.config.provider}, model={self.config.model}): "
            f"{err_detail}"
        ) from last_exc

    def get_usage_summary(self) -> dict[str, Any]:
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_latency_sec": round(self.total_latency_sec, 4),
        }

    def _dispatch(
        self,
        messages: list[LLMMessage],
        *,
        seed: int | None,
        metadata: dict[str, Any],
    ) -> LLMResponse:
        provider = self.config.provider
        if provider == "ollama":
            return self._call_ollama(messages, seed=seed)
        if provider == "openai_compatible":
            return self._call_openai_compatible(messages, seed=seed)
        if provider == "openai":
            return self._call_openai(messages, seed=seed)
        if provider == "anthropic":
            return self._call_anthropic(messages)
        if provider == "google":
            return self._call_google(messages)
        if provider == "mock":
            return self._call_mock(messages, metadata)
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def _call_ollama(self, messages: list[LLMMessage], *, seed: int | None) -> LLMResponse:
        base_url = (
            self.config.base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://ollama:11434"
        ).rstrip("/")
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_predict": self.config.max_tokens,
        }
        if seed is not None:
            options["seed"] = seed
        options.update(self.config.extra_params)

        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": options,
        }
        chunks: list[str] = []
        final_chunk: dict[str, Any] = {}
        deadline = time.monotonic() + self.config.timeout_sec

        # Allow large local models enough time to load weights and evaluate long prompts before first token
        read_timeout = max(120.0, float(self.config.timeout_sec))
        timeout = httpx.Timeout(connect=15.0, read=read_timeout, write=30.0, pool=15.0)
        with httpx.Client(timeout=timeout) as client:
            if self.register_cancel_hook is not None:
                self.register_cancel_hook(client.close)
            try:
                self._check_cancelled()
                with client.stream("POST", f"{base_url}/api/chat", json=payload) as resp:
                    if resp.is_error:
                        resp.read()
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        self._check_cancelled()
                        if time.monotonic() > deadline:
                            raise TimeoutError(
                                f"Ollama generation exceeded wall-clock timeout ({self.config.timeout_sec}s)"
                            )
                        if not line:
                            continue
                        obj = json.loads(line)
                        msg = obj.get("message") or {}
                        piece = msg.get("content") or ""
                        if piece:
                            chunks.append(piece)
                        if obj.get("done"):
                            final_chunk = obj
                            break
            finally:
                if self.unregister_cancel_hook is not None:
                    self.unregister_cancel_hook(client.close)

        content = "".join(chunks)
        prompt_tokens = int(
            final_chunk.get("prompt_eval_count")
            or _estimate_tokens("\n".join(m.content for m in messages))
        )
        completion_tokens = int(
            final_chunk.get("eval_count") or _estimate_tokens(content)
        )
        done_reason = str(final_chunk.get("done_reason") or "")
        truncated = done_reason.lower() == "length" or (
            self.config.max_tokens > 0 and completion_tokens >= self.config.max_tokens
        )
        return LLMResponse(
            content=content,
            provider="ollama",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
            raw_metadata={"done_reason": done_reason},
            finish_reason=done_reason,
            truncated_by_tokens=truncated,
            max_tokens_configured=self.config.max_tokens,
        )

    def _call_openai_compatible(
        self, messages: list[LLMMessage], *, seed: int | None
    ) -> LLMResponse:
        base_url = (
            self.config.base_url
            or os.environ.get("OPENAI_COMPATIBLE_BASE_URL")
            or "http://localhost:8000/v1"
        ).rstrip("/")
        api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY", "local")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        # Strip Ollama-only options (like num_ctx) when calling OpenAI-compatible cloud APIs
        for k, v in self.config.extra_params.items():
            if k not in {"num_ctx", "num_predict"}:
                payload[k] = v

        with httpx.Client(timeout=self.config.timeout_sec) as client:
            if self.register_cancel_hook is not None:
                self.register_cancel_hook(client.close)
            try:
                self._check_cancelled()
                resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            finally:
                if self.unregister_cancel_hook is not None:
                    self.unregister_cancel_hook(client.close)

        content = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            or _estimate_tokens("\n".join(m.content for m in messages))
        )
        completion_tokens = int(usage.get("completion_tokens") or _estimate_tokens(content))
        finish_reason = str(data["choices"][0].get("finish_reason") or "")
        truncated = finish_reason.lower() in ("length", "max_tokens")
        return LLMResponse(
            content=content,
            provider="openai_compatible",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
            raw_metadata={"finish_reason": finish_reason},
            finish_reason=finish_reason,
            truncated_by_tokens=truncated,
            max_tokens_configured=self.config.max_tokens,
        )

    def _call_openai(self, messages: list[LLMMessage], *, seed: int | None) -> LLMResponse:
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is required.")
        client = OpenAI(
            api_key=api_key,
            base_url=self.config.base_url or None,
            timeout=self.config.timeout_sec,
        )
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        kwargs.update(self.config.extra_params)

        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = int(
            getattr(usage, "prompt_tokens", 0)
            or _estimate_tokens("\n".join(m.content for m in messages))
        )
        completion_tokens = int(
            getattr(usage, "completion_tokens", 0) or _estimate_tokens(content)
        )
        finish_reason = str(resp.choices[0].finish_reason or "")
        truncated = finish_reason.lower() in ("length", "max_tokens")
        return LLMResponse(
            content=content,
            provider="openai",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
            raw_metadata={"finish_reason": finish_reason},
            finish_reason=finish_reason,
            truncated_by_tokens=truncated,
            max_tokens_configured=self.config.max_tokens,
        )

    def _call_anthropic(self, messages: list[LLMMessage]) -> LLMResponse:
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable is required.")
        client = Anthropic(api_key=api_key, timeout=self.config.timeout_sec)

        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": chat_msgs,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        kwargs.update(self.config.extra_params)

        resp = client.messages.create(**kwargs)
        content = "".join(
            getattr(block, "text", "") for block in resp.content if getattr(block, "type", "") == "text"
        )
        prompt_tokens = int(getattr(resp.usage, "input_tokens", 0) or _estimate_tokens("\n".join(m.content for m in messages)))
        completion_tokens = int(getattr(resp.usage, "output_tokens", 0) or _estimate_tokens(content))
        stop_reason = str(resp.stop_reason or "")
        truncated = stop_reason.lower() == "max_tokens"
        return LLMResponse(
            content=content,
            provider="anthropic",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
            raw_metadata={"stop_reason": stop_reason},
            finish_reason=stop_reason,
            truncated_by_tokens=truncated,
            max_tokens_configured=self.config.max_tokens,
        )

    def _call_google(self, messages: list[LLMMessage]) -> LLMResponse:
        from google import genai
        from google.genai import types

        api_key = (
            os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        ).strip()
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required.")
        use_vertex = bool(self.config.extra_params.get("vertexai", False))
        http_opts = types.HttpOptions(timeout=int(self.config.timeout_sec * 1000))
        client = genai.Client(vertexai=use_vertex, api_key=api_key, http_options=http_opts)

        system_parts = [m.content for m in messages if m.role == "system"]
        user_contents = "\n\n".join(
            f"[{m.role.upper()}]\n{m.content}" for m in messages if m.role != "system"
        )
        gen_config = types.GenerateContentConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_tokens,
            system_instruction="\n\n".join(system_parts) if system_parts else None,
        )

        chunks: list[str] = []
        usage = None
        finish_reason = ""
        close_hook = getattr(client, "close", None)
        if self.register_cancel_hook is not None and callable(close_hook):
            self.register_cancel_hook(close_hook)
        try:
            self._check_cancelled()
            for chunk in client.models.generate_content_stream(
                model=self.config.model,
                contents=user_contents,
                config=gen_config,
            ):
                self._check_cancelled()
                piece = getattr(chunk, "text", None) or ""
                if piece:
                    chunks.append(piece)
                chunk_usage = getattr(chunk, "usage_metadata", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                cands = getattr(chunk, "candidates", None) or []
                if cands:
                    fr = getattr(cands[0], "finish_reason", None)
                    if fr is not None:
                        finish_reason = str(getattr(fr, "name", fr))
        finally:
            if self.unregister_cancel_hook is not None and callable(close_hook):
                self.unregister_cancel_hook(close_hook)
            if callable(close_hook):
                try:
                    close_hook()
                except Exception:  # noqa: BLE001
                    pass

        content = "".join(chunks)
        prompt_tokens = int(
            getattr(usage, "prompt_token_count", 0)
            or _estimate_tokens("\n".join(m.content for m in messages))
        )
        completion_tokens = int(
            getattr(usage, "candidates_token_count", 0) or _estimate_tokens(content)
        )
        truncated = "MAX_TOKENS" in finish_reason.upper() or (
            self.config.max_tokens > 0 and completion_tokens >= self.config.max_tokens
        )
        return LLMResponse(
            content=content,
            provider="google",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
            raw_metadata={"finish_reason": finish_reason},
            finish_reason=finish_reason,
            truncated_by_tokens=truncated,
            max_tokens_configured=self.config.max_tokens,
        )

    def _call_mock(
        self, messages: list[LLMMessage], metadata: dict[str, Any]
    ) -> LLMResponse:
        if self.mock_handler is None:
            raise RuntimeError("Mock LLM provider requires a mock_handler callable.")
        content = self.mock_handler(messages, metadata)
        prompt_tokens = _estimate_tokens("\n".join(m.content for m in messages))
        completion_tokens = _estimate_tokens(content)
        return LLMResponse(
            content=content,
            provider="mock",
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_sec=0.0,
        )

    def _log_call(
        self,
        *,
        messages: list[LLMMessage],
        response: LLMResponse | None,
        agent_role: str,
        iteration: int,
        seed: int | None,
        attempt: int,
        error: str | None,
        metadata: dict[str, Any],
        latency_sec: float | None = None,
    ) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_role": agent_role,
            "iteration": iteration,
            "seed": seed,
            "attempt": attempt,
            "provider": self.config.provider,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "response": response.content if response else None,
            "prompt_tokens": response.prompt_tokens if response else 0,
            "completion_tokens": response.completion_tokens if response else 0,
            "total_tokens": response.total_tokens if response else 0,
            "finish_reason": response.finish_reason if response else "",
            "truncated_by_tokens": response.truncated_by_tokens if response else False,
            "latency_sec": response.latency_sec if response else (latency_sec or 0.0),
            "error": error,
            "metadata": metadata,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
