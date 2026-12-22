"""Provider clients (Claude, OpenAI, Gemini) behind one `complete(params)` call, plus retry.

API keys are only ever passed to the SDK constructors; they are never logged and never put
in exception messages (error messages here use only the exception type and HTTP status).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol

import anthropic
import httpx
import openai
from google import genai
from google.genai import errors as genai_errors

RETRY_STATUS = {429, 500, 501, 502, 503, 504}
LIMIT_MSG = "Output token limit reached. Increase the limit or lower reasoning effort."


@dataclass
class Completion:
    text: str
    input_tokens: int  # all prompt tokens, including cached (and Claude cache-write) tokens
    cached_tokens: int
    output_tokens: int
    finish: str
    model_reported: str
    cache_write_tokens: int = 0


class Provider(Protocol):
    def complete(self, params: dict) -> Completion: ...


class RetryableError(Exception):
    pass


class FatalError(Exception):
    """A request that gave no usable answer. `usage` holds its tokens when the provider still bills it
    (cut, refused or empty answers); None when nothing was billed or reported."""

    def __init__(self, *args, usage: Completion | None = None):
        super().__init__(*args)
        self.usage = usage


def _status(exc: BaseException):
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None)
    return getattr(exc, "status_code", None)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, RetryableError):
        return True
    status = _status(exc)
    if status is not None:
        return status in RETRY_STATUS
    return isinstance(exc, (ConnectionError, TimeoutError, httpx.TransportError,
                            anthropic.APIConnectionError, openai.APIConnectionError))


def with_retry(fn: Callable[[], Completion], *, attempts: int = 6, base: float = 1.0, cap: float = 60.0,
               sleep=time.sleep, rand=random.uniform) -> Completion:
    """Call `fn`, retrying 429/500-504/connection errors/timeouts with full-jitter backoff.

    Before retry i (0-based) it sleeps `rand(0, min(cap, base * 2**i))`. `rand` is injectable, so a
    test can record the computed caps. Anything else (and exhausted attempts) raises FatalError.
    """
    for i in range(attempts):
        try:
            return fn()
        except FatalError:
            raise
        except Exception as exc:
            if not _is_retryable(exc):
                status = _status(exc)
                raise FatalError(f"Provider request failed ({type(exc).__name__}"
                                 f"{f', HTTP {status}' if status else ''}).") from None
            if i == attempts - 1:
                status = _status(exc)
                raise FatalError(f"Provider still failing after {attempts} attempts "
                                 f"({type(exc).__name__}{f', HTTP {status}' if status else ''}).") from None
            sleep(rand(0, min(cap, base * 2 ** i)))
    raise FatalError("No attempts made.")  # attempts < 1


def _need_text(comp: Completion) -> Completion:
    if not comp.text or not comp.text.strip():
        raise FatalError("The model returned no text. Check reasoning/output limits or provider safety blocks.",
                         usage=comp)
    return comp


# A refusal before any output is free in these categories, although `usage` still reports its tokens
# (platform.claude.com, "Refusals and fallback pricing", checked 2026-12-22). Any other refusal is billed.
CLAUDE_FREE_REFUSALS = {None, "cyber", "cryptanalysis", "general_harms"}


def _claude_refusal_billed(stop_details, output_tokens: int) -> bool:
    if output_tokens > 0 or stop_details is None:  # no details: unknown, so count it
        return True
    return getattr(stop_details, "category", None) not in CLAUDE_FREE_REFUSALS


def claude_completion(r, stop_details=None) -> Completion:
    """Text and usage of a Claude message (online or from a batch result). `stop_details` stands in for the
    message's own, which the SDK leaves empty on a streamed message."""
    u = r.usage
    cached, written = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
    total = (u.input_tokens or 0) + cached + written
    text = "\n".join(b.text for b in (r.content or []) if getattr(b, "type", None) == "text")
    comp = Completion(text, total, cached, u.output_tokens or 0, r.stop_reason or "", r.model or "", written)
    if r.stop_reason == "max_tokens":
        raise FatalError(LIMIT_MSG, usage=comp)
    if r.stop_reason == "refusal":
        raise FatalError("The model refused to answer.",
                         usage=comp if _claude_refusal_billed(getattr(r, "stop_details", None) or stop_details,
                                                              comp.output_tokens) else None)
    if r.stop_reason == "schema_enforcement_failed":  # models after 5.5: HTTP 200 with cut or missing JSON
        raise FatalError("The answer did not match the --structured schema, so it was discarded. "
                         "Run again to retry this row; if it keeps failing, check that the prompt and the "
                         "labels ask for the same keys.", usage=comp)
    return _need_text(comp)


class ClaudeProvider:
    def __init__(self, client):
        self.client = client

    def complete(self, params: dict) -> Completion:
        # Streaming avoids the SDK's non-streaming timeout limit on larger budgets.
        stop_details = None
        with self.client.messages.stream(**params) as stream:
            for event in stream:  # the SDK does not copy `stop_details` to the final message
                if event.type == "message_delta":
                    stop_details = getattr(event.delta, "stop_details", None) or stop_details
            r = stream.get_final_message()
        return claude_completion(r, stop_details)


def check_openai_finish(comp: Completion) -> Completion:
    """Accept only a complete answer with text; anything else is fatal but keeps its usage."""
    if comp.finish != "stop":
        raise FatalError(f"No complete answer (finish_reason={comp.finish}). "
                         "Check the output token limit or provider refusal.", usage=comp)
    return _need_text(comp)


class OpenAIProvider:
    def __init__(self, client):
        self.client = client

    def complete(self, params: dict) -> Completion:
        r = self.client.chat.completions.create(**params)
        choice = r.choices[0] if r.choices else None
        u = r.usage
        details = getattr(u, "prompt_tokens_details", None)
        return check_openai_finish(Completion(
            (choice.message.content or "") if choice else "", getattr(u, "prompt_tokens", 0) or 0,
            getattr(details, "cached_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
            str(choice.finish_reason) if choice else "none", r.model or "",
            getattr(details, "cache_write_tokens", 0) or 0))  # newer than the pinned SDK, which passes it through


def check_gemini_finish(comp: Completion, block_reason=None) -> Completion:
    """Accept only a finish reason ending in STOP; a blocked prompt or any other reason is fatal."""
    if block_reason:
        raise FatalError(f"The prompt was blocked (block_reason={block_reason}).", usage=comp)
    if comp.finish.endswith("MAX_TOKENS"):
        raise FatalError(LIMIT_MSG, usage=comp)
    if not comp.finish.endswith("STOP"):
        raise FatalError(f"No complete answer (finish_reason={comp.finish or 'none'}).", usage=comp)
    return _need_text(comp)


def gemini_completion(r) -> Completion:
    """Text and usage of a Gemini response (online or from an inline batch result)."""
    block = getattr(getattr(r, "prompt_feedback", None), "block_reason", None)
    finish = str(r.candidates[0].finish_reason) if r.candidates else ""
    u = r.usage_metadata  # can be missing on a blocked prompt
    out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return check_gemini_finish(Completion(
        r.text or "", getattr(u, "prompt_token_count", 0) or 0, getattr(u, "cached_content_token_count", 0) or 0,
        out, finish, getattr(r, "model_version", "") or ""), block)


class GeminiProvider:
    def __init__(self, client):
        self.client = client

    def complete(self, params: dict) -> Completion:
        return gemini_completion(self.client.models.generate_content(**params))


# One client per key, as in v1.0.1. SDK-level retries are off: with_retry owns them.
@lru_cache(maxsize=8)
def _claude_client(api_key):
    return anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=180.0)


@lru_cache(maxsize=8)
def _openai_client(api_key):
    return openai.OpenAI(api_key=api_key, max_retries=0, timeout=180.0)


@lru_cache(maxsize=8)
def _gemini_client(api_key):
    return genai.Client(api_key=api_key)


def sdk_client(provider: str, api_key: str):
    """The cached raw SDK client (anthropic.Anthropic, openai.OpenAI or genai.Client)."""
    if provider == "claude":
        return _claude_client(api_key)
    if provider == "chatgpt":
        return _openai_client(api_key)
    if provider == "gemini":
        return _gemini_client(api_key)
    raise ValueError(f"Unknown provider: {provider}")


def make_provider(provider: str, api_key: str) -> Provider:
    if provider == "claude":
        return ClaudeProvider(_claude_client(api_key))
    if provider == "chatgpt":
        return OpenAIProvider(_openai_client(api_key))
    if provider == "gemini":
        return GeminiProvider(_gemini_client(api_key))
    raise ValueError(f"Unknown provider: {provider}")
