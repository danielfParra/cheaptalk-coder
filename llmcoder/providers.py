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
    pass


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


def _need_text(text):
    if not text or not text.strip():
        raise FatalError("The model returned no text. Check reasoning/output limits or provider safety blocks.")
    return text


def claude_completion(r) -> Completion:
    """Text and usage of a Claude message (online or from a batch result)."""
    if r.stop_reason == "max_tokens":
        raise FatalError(LIMIT_MSG)
    if r.stop_reason == "refusal":
        raise FatalError("The model refused to answer.")
    if r.stop_reason == "schema_enforcement_failed":  # models after 5.5: HTTP 200 with cut or missing JSON
        raise FatalError("The answer did not match the --structured schema, so it was discarded. "
                         "Run again to retry this row; if it keeps failing, check that the prompt and the "
                         "labels ask for the same keys.")
    u = r.usage
    cached, written = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
    total = (u.input_tokens or 0) + cached + written
    text = "\n".join(b.text for b in (r.content or []) if getattr(b, "type", None) == "text")
    return Completion(_need_text(text), total, cached, u.output_tokens or 0, r.stop_reason or "", r.model or "", written)


class ClaudeProvider:
    def __init__(self, client):
        self.client = client

    def complete(self, params: dict) -> Completion:
        # Streaming avoids the SDK's non-streaming timeout limit on larger budgets.
        with self.client.messages.stream(**params) as stream:
            r = stream.get_final_message()
        return claude_completion(r)


class OpenAIProvider:
    def __init__(self, client):
        self.client = client

    def complete(self, params: dict) -> Completion:
        r = self.client.chat.completions.create(**params)
        if not r.choices or r.choices[0].finish_reason != "stop":
            reason = r.choices[0].finish_reason if r.choices else "none"
            raise FatalError(f"No complete answer (finish_reason={reason}). "
                             "Check the output token limit or provider refusal.")
        u = r.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return Completion(_need_text(r.choices[0].message.content), u.prompt_tokens or 0, cached,
                          u.completion_tokens or 0, "stop", r.model or "")


def check_gemini_finish(finish: str, block_reason=None) -> None:
    """Accept only a finish reason ending in STOP; a blocked prompt or any other reason is fatal."""
    if block_reason:
        raise FatalError(f"The prompt was blocked (block_reason={block_reason}).")
    if finish.endswith("MAX_TOKENS"):
        raise FatalError(LIMIT_MSG)
    if not finish.endswith("STOP"):
        raise FatalError(f"No complete answer (finish_reason={finish or 'none'}).")


def gemini_completion(r) -> Completion:
    """Text and usage of a Gemini response (online or from an inline batch result)."""
    block = getattr(getattr(r, "prompt_feedback", None), "block_reason", None)
    finish = str(r.candidates[0].finish_reason) if r.candidates else ""
    check_gemini_finish(finish, block)
    u = r.usage_metadata
    out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return Completion(_need_text(r.text), u.prompt_token_count or 0, u.cached_content_token_count or 0,
                      out, finish, getattr(r, "model_version", "") or "")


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
