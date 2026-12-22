"""Explicit text-model capabilities (port of tool/model_config.py v1.0.1, behavior identical)."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

APP_VERSION = "1.0.1"
CATALOG_DATE = "2026-11-26"
EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    efforts: tuple[str, ...]
    default_effort: str
    temperature: str = "never"  # never, always, or none (reasoning disabled)
    thinking_modes: tuple[str, ...] = ()
    max_tokens: int = 32768  # conservative app cap, not the provider's full limit
    default_max_tokens: int = 8192  # suggested starting value; Gemini 4 thinking counts against output
    structured_output: str = "optional"  # or "recommended": prefer it over prompt-only JSON
    status: str = "current"  # current, preview, or shutdown:YYYY-MM-DD
    context_tokens: int = 200_000  # prompt + output window; 200K is the fallback when the reference gives none


# Gemini 4: thinking cannot be turned off and counts against output, so give it room.
GEMINI4 = dict(max_tokens=65536, default_max_tokens=32768, structured_output="recommended")
GPT62 = dict(structured_output="recommended")
# Context windows from docs/specs/2026-11-26-model-api-reference.md (the table headers; notes override).
CLAUDE_CTX = dict(context_tokens=1_000_000)  # section 1 header: "1M context"
OPENAI_CTX = dict(context_tokens=1_050_000)  # section 2 header: "1.05M context"
GEMINI_CTX = dict(context_tokens=1_048_576)  # section 3 header: "1,048,576 context"

MODELS = {
    "gpt-6-luna": ModelSpec("chatgpt", ("none",) + EFFORTS, "low", "none", **OPENAI_CTX),
    "gpt-6.1-sol": ModelSpec("chatgpt", EFFORTS, "low", **OPENAI_CTX),
    "gpt-6.1-terra": ModelSpec("chatgpt", ("none",) + EFFORTS, "low", "none", **OPENAI_CTX),
    "gpt-6-astra": ModelSpec("chatgpt", EFFORTS, "low", **OPENAI_CTX),
    "gpt-5.4-mini": ModelSpec("chatgpt", ("none", "low", "medium", "high", "xhigh"), "none", "none", context_tokens=400_000),
    "gpt-5.4": ModelSpec("chatgpt", ("none", "low", "medium", "high", "xhigh"), "none", "none", **OPENAI_CTX),
    "gpt-5.2": ModelSpec("chatgpt", ("none", "low", "medium", "high", "xhigh"), "none", "none", context_tokens=200_000),  # FALLBACK: gpt-5.2 is not in the reference tables
    # No "max": OpenAI's reasoning page lists low to xhigh for this model in Chat Completions, which we use
    # (checked 2026-12-21); "max" is only sure to work in the Responses API.
    "gpt-6.3-astra": ModelSpec("chatgpt", ("low", "medium", "high", "xhigh"), "low", **GPT62, **OPENAI_CTX),
    "gpt-6.2-astra": ModelSpec("chatgpt", EFFORTS, "low", **GPT62, **OPENAI_CTX),
    "gpt-6.2-sol": ModelSpec("chatgpt", EFFORTS, "low", **GPT62, **OPENAI_CTX),
    "gpt-6-sol": ModelSpec("chatgpt", ("none",) + EFFORTS, "medium", "none", **OPENAI_CTX),
    "gpt-5.6-sol": ModelSpec("chatgpt", ("none",) + EFFORTS, "medium", "none", **OPENAI_CTX),
    "gpt-5.6-terra": ModelSpec("chatgpt", ("none",) + EFFORTS, "medium", "none", **OPENAI_CTX),
    "gpt-5.6-luna": ModelSpec("chatgpt", ("none",) + EFFORTS, "medium", "none", **OPENAI_CTX),
    "gpt-5.5": ModelSpec("chatgpt", ("none", "low", "medium", "high", "xhigh"), "medium", "none", **OPENAI_CTX),
    # Helium is a Gemini 4 model (same caching, prices page and output budget); thinking page, checked 2026-12-21
    "gemini-helium": ModelSpec("gemini", ("minimal", "low", "medium", "high", "xhigh"), "high", **GEMINI4, **GEMINI_CTX),
    "gemini-4-neon": ModelSpec("gemini", ("low", "medium", "high", "xhigh"), "high", **GEMINI4, **GEMINI_CTX),
    "gemini-4-hydrogen": ModelSpec("gemini", ("low", "medium", "high", "xhigh"), "high", **GEMINI4, **GEMINI_CTX),
    "gemini-4-carbon": ModelSpec("gemini", ("low", "medium", "high"), "medium", **GEMINI4, **GEMINI_CTX),
    "gemini-3.6-flash": ModelSpec("gemini", ("minimal", "low", "medium", "high"), "medium", **GEMINI_CTX),
    "gemini-3.1-flash-lite": ModelSpec("gemini", ("minimal", "low", "medium", "high"), "minimal",
                                       status="shutdown:2027-05-07", **GEMINI_CTX),
    "gemini-3.8-flash": ModelSpec("gemini", ("low", "medium", "high"), "medium", **GEMINI_CTX),
    # deprecated: from 2026-12-15 Google answers gemini-4-argon requests with gemini-4-carbon (pricing page,
    # checked 2026-12-14), so a run labelled argon would not be argon
    "gemini-4-argon": ModelSpec("gemini", ("low", "medium", "high"), "medium", status="shutdown:2026-12-15",
                                **GEMINI4, **GEMINI_CTX),
    "gemini-3.5-flash-lite": ModelSpec("gemini", ("minimal", "low", "medium", "high"), "minimal", **GEMINI_CTX),
    "gemini-3.1-pro-preview": ModelSpec("gemini", ("low", "medium", "high"), "high", status="preview", **GEMINI_CTX),
    "gemini-3-flash-preview": ModelSpec("gemini", ("minimal", "low", "medium", "high"), "high", status="preview", **GEMINI_CTX),
    # 5.6 (released after the reference; models overview and effort pages, checked 2026-12-21): thinking is
    # always on, so "disabled" and "between_tools" return 400.
    "claude-sonnet-5-6": ModelSpec("claude", EFFORTS, "medium", thinking_modes=("adaptive",), **CLAUDE_CTX),
    "claude-opus-5-6": ModelSpec("claude", EFFORTS, "medium", thinking_modes=("adaptive",), **CLAUDE_CTX),
    "claude-sonnet-5-5": ModelSpec("claude", EFFORTS, "high", thinking_modes=("adaptive", "between_tools"), **CLAUDE_CTX),
    "claude-haiku-5-5": ModelSpec("claude", EFFORTS, "medium", thinking_modes=("adaptive", "disabled"), **CLAUDE_CTX),
    "claude-opus-5-5": ModelSpec("claude", EFFORTS, "medium", thinking_modes=("adaptive",), **CLAUDE_CTX),
    "claude-fable-5-2": ModelSpec("claude", EFFORTS, "high", thinking_modes=("adaptive",), **CLAUDE_CTX),
    "claude-fable-5-1": ModelSpec("claude", EFFORTS, "high", thinking_modes=("adaptive",), **CLAUDE_CTX),
    "claude-sonnet-4-6": ModelSpec("claude", ("low", "medium", "high", "max"), "high", "disabled", ("adaptive", "disabled"), **CLAUDE_CTX),
    "claude-opus-4-6": ModelSpec("claude", ("low", "medium", "high", "max"), "high", "disabled", ("adaptive", "disabled"), **CLAUDE_CTX),
    "claude-haiku-4-5-20251001": ModelSpec("claude", (), "", "always", ("disabled",), context_tokens=200_000),
}


def models_for(provider):
    return [name for name, spec in MODELS.items() if spec.provider == provider]


@dataclass(frozen=True)
class GenerationConfig:
    model: str
    effort: str
    thinking: str = ""
    max_tokens: int = 8192

    @property
    def spec(self):
        if self.model not in MODELS:
            raise ValueError(f"Unknown model: {self.model}")
        return MODELS[self.model]

    @property
    def allows_temperature(self):
        rule = self.spec.temperature
        return rule == "always" or (rule == "none" and self.effort == "none") or (rule == "disabled" and self.thinking == "disabled")

    def validate(self, temperature=None):
        spec = self.spec
        if self.effort not in spec.efforts and (spec.efforts or self.effort):
            raise ValueError(f"Unsupported reasoning effort for {self.model}: {self.effort}")
        if self.thinking not in spec.thinking_modes and (spec.thinking_modes or self.thinking):
            raise ValueError(f"Unsupported thinking mode for {self.model}: {self.thinking}")
        if self.thinking == "between_tools" and self.effort not in ("low", "medium", "high"):
            raise ValueError("between_tools requires low, medium, or high effort.")
        if self.model == "claude-haiku-5-5" and self.thinking == "disabled" and self.effort not in ("low", "medium", "high"):
            raise ValueError("Haiku 5.5 thinking 'disabled' works only at low, medium or high effort.")
        if type(self.max_tokens) is not int or not 256 <= self.max_tokens <= spec.max_tokens:
            raise ValueError(f"Output token limit must be 256–{spec.max_tokens}.")
        if temperature is not None:
            if not self.allows_temperature:
                raise ValueError("Temperature is not available for this model/configuration.")
            upper = 1 if spec.provider == "claude" else 2
            if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0 <= temperature <= upper:
                raise ValueError(f"Temperature must be between 0 and {upper}.")

    def metadata(self, temperature=None):
        self.validate(temperature)
        return {**asdict(self), "provider": self.spec.provider, "temperature": temperature,
                "app_version": APP_VERSION, "catalog_date": CATALOG_DATE}


def request_payload(config, prompt, user_message, temperature=None, *, batch=False, cache_user_message=False,
                    structured_schema=None, style="paper"):
    """The same payload builder is used for normal requests and batch requests.

    Prompt caching: the instructions come first and the per-row text last, so the
    shared prefix can be reused. Claude needs an explicit breakpoint after the system
    prompt (1 h in batches, which can run longer than the 5 min default; 1 h writes
    cost more). `cache_user_message` adds a second breakpoint for a large user turn
    that several requests of the same run reuse. OpenAI caches the prefix
    automatically; `prompt_cache_key` only routes identical prompts together.
    Gemini caches implicitly. Prompts below the provider's minimum size are not cached.

    `style="paper"` reproduces Code/text_llms_new.py: Gemini gets the prompt and the row in
    one `contents` string and no system_instruction. Claude and OpenAI are unchanged.
    `style="system"` is v1.0.1. `structured_schema` (a JSON schema dict) asks the provider
    for schema-constrained JSON.
    """
    if style not in ("paper", "system"):
        raise ValueError(f"Unknown request style: {style}")
    config.validate(temperature)
    provider = config.spec.provider
    params = {"model": config.model}
    if temperature is not None and provider != "gemini":
        params["temperature"] = temperature  # Gemini takes it inside `config` (below)
    if provider == "chatgpt":
        params.update(max_completion_tokens=config.max_tokens, reasoning_effort=config.effort,
                      prompt_cache_key=hashlib.sha256(prompt.encode()).hexdigest()[:32],
                      messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user_message}])
    elif provider == "claude":
        breakpoint_ = {"type": "ephemeral", **({"ttl": "1h"} if batch else {})}
        content = user_message
        if cache_user_message:
            content = [{"type": "text", "text": user_message, "cache_control": {"type": "ephemeral"}}]
        params.update(max_tokens=config.max_tokens,
                      system=[{"type": "text", "text": prompt, "cache_control": breakpoint_}],
                      messages=[{"role": "user", "content": content}], thinking={"type": config.thinking})
        output_config = {"effort": config.effort} if config.effort else {}
        if structured_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": structured_schema}
        if output_config:
            params["output_config"] = output_config
    elif provider == "gemini":
        gen = {"max_output_tokens": config.max_tokens, "thinking_config": {"thinking_level": config.effort}}
        if temperature is not None:
            gen["temperature"] = temperature
        if style == "paper":
            params["contents"] = prompt + "\n\n" + user_message
        else:
            params["contents"] = user_message
            gen = {"system_instruction": prompt, **gen}
        if structured_schema is not None:
            # `response_json_schema` takes standard JSON Schema; `response_schema` is an OpenAPI subset
            gen.update(response_mime_type="application/json", response_json_schema=structured_schema)
        params["config"] = gen
    else:
        raise ValueError("Unsupported provider")
    if provider == "chatgpt" and structured_schema is not None:
        params["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "labels", "schema": structured_schema, "strict": True}}
    return params


def run_fingerprint(config, prompt, dataset_json, message_col, game_col, keep_cols, run_label="run-1"):
    """Include ordered data and prompt so row IDs cannot resume a different dataset."""
    content = {"config": config.metadata(), "prompt": prompt, "data": dataset_json,
               "message_col": message_col, "game_col": game_col, "keep_cols": keep_cols,
               "run_label": run_label}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
