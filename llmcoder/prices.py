"""USD per 1M tokens (input, output), standard tier, from docs/specs/2026-11-26-model-api-reference.md,
re-checked on 2026-12-14 against the providers' pages: platform.claude.com/docs/en/about-claude/pricing,
developers.openai.com/api/docs/pricing and aistudio.google.com/docs/pricing.

`PRICES` keeps one (input, output) tuple per model: the price in effect when the reference was read.
Dated changes live in `PRICE_CHANGES`, cache rates in their own tables; `price_for` and `usage_cost` are
the lookups the engine uses.
"""
from datetime import date

PRICES_DATE = "2026-12-14"
PRICES_MAX_AGE_DAYS = 30  # the reference doc's rule: re-read the sources when older than 30 days
# Batch APIs of all three providers bill at half the standard price (24 h turnaround).
BATCH_DISCOUNT = 0.5


def today() -> date:
    return date.today()


def _as_date(on) -> date:
    if on is None:
        return today()
    if isinstance(on, str):
        return date.fromisoformat(on[:10])
    return on.date() if hasattr(on, "hour") else on  # a datetime becomes its date


def token_cost(price: tuple[float, float], input_tokens: float, output_tokens: float) -> float:
    """USD for the given token counts at `price` (USD per 1M tokens: input, output)."""
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


def stale_warning(on=None) -> str | None:
    """A warning line when `PRICES_DATE` is more than `PRICES_MAX_AGE_DAYS` before `on` (default today)."""
    age = (_as_date(on) - date.fromisoformat(PRICES_DATE)).days
    if age > PRICES_MAX_AGE_DAYS:
        return (f"WARNING: the price table was last checked on {PRICES_DATE} ({age} days ago); "
                "re-read the providers' pricing pages before relying on this estimate.")
    return None


PRICES: dict[str, tuple[float, float]] = {
    # Claude
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens (see LONG_PROMPT)
    "claude-sonnet-5-6": (2.0, 10.0),  # 5.6 models: Anthropic pricing page, checked 2026-12-21
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    # OpenAI
    "gpt-6.3-astra": (8.0, 40.0),  # checked 2026-12-21
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6-sol": (2.0, 10.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-sol": (5.0, 30.0),  # standard price after its $4 / $20 promotion ended 2026-11-30
    "gpt-5.6-terra": (2.0, 12.0),
    "gpt-5.6-luna": (0.20, 1.20),
    "gpt-5.5": (5.0, 30.0),
    "gpt-5.4": (2.50, 15.0),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.2": (1.75, 14.0),
    # Gemini
    "gemini-helium": (1.50, 7.50),  # checked 2026-12-21
    "gemini-4-neon": (3.0, 15.0),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-carbon": (2.0, 10.0),  # until 2026-11-30; see PRICE_CHANGES
    "gemini-4-argon": (2.0, 10.0),  # same as carbon; deprecated: from 2026-12-15 Google serves it as carbon
    "gemini-3.8-flash": (0.75, 3.75),  # until 2026-12-31; see PRICE_CHANGES
    "gemini-3.6-flash": (0.75, 3.75),  # same as 3.8 Flash
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-pro-preview": (2.0, 12.0),  # prompts up to 200K tokens (see LONG_PROMPT)
    "gemini-3-flash-preview": (0.50, 3.00),
}

# Dated price changes (reference doc): (first day in effect, (input, output)). The price used is the one in
# effect on the run's date: today at estimate/run time, the batch submit date at collect time.
PRICE_CHANGES: dict[str, list[tuple[str, tuple[float, float]]]] = {
    "gemini-4-carbon": [("2026-12-01", (4.0, 20.0))],
    "gemini-4-argon": [("2026-12-01", (4.0, 20.0))],
    "gemini-3.8-flash": [("2027-01-01", (1.50, 7.50))],
    "gemini-3.6-flash": [("2027-01-01", (1.50, 7.50))],
}

# Prompt-size tiers: a request whose prompt exceeds the limit is billed at the higher (input, output) price.
# Haiku 5.5 above 100K tokens (Anthropic pricing page); OpenAI above 272K input tokens and gemini-3.1-pro-preview
# above 200K (providers' pages, checked 2026-12-14). Per-row coding prompts are far below these; category
# creation chunks can reach them, because they are sized from the model's context window.
LONG_PROMPT: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
    "gpt-6.3-astra": (272_000, (16.0, 60.0)),
    "gpt-6.2-astra": (272_000, (16.0, 60.0)), "gpt-6.2-sol": (272_000, (4.0, 15.0)),
    "gpt-6.1-sol": (272_000, (4.0, 15.0)), "gpt-6.1-terra": (272_000, (2.0, 7.5)),
    "gpt-6-astra": (272_000, (20.0, 75.0)), "gpt-6-sol": (272_000, (4.0, 15.0)),
    "gpt-6-luna": (272_000, (0.20, 0.75)), "gpt-5.6-sol": (272_000, (10.0, 45.0)),
    "gpt-5.6-terra": (272_000, (4.0, 18.0)),
    "gpt-5.6-luna": (272_000, (0.40, 1.80)), "gpt-5.5": (272_000, (10.0, 45.0)),
    "gpt-5.4": (272_000, (5.0, 22.5)),
    "gemini-3.1-pro-preview": (200_000, (4.0, 18.0)),
}


def price_for(model: str, on=None, input_tokens: float = 0, prices: dict | None = None):
    """(input, output) USD per 1M tokens for `model` on date `on` (default today) for a request of
    `input_tokens`; None when no price is known. `prices` overrides the table (tests patch it)."""
    price = (PRICES if prices is None else prices).get(model)
    if price is None:
        return None
    day = _as_date(on).isoformat()
    for since, new in sorted(PRICE_CHANGES.get(model, [])):
        if since <= day:
            price = new
    limit = LONG_PROMPT.get(model)
    if limit and input_tokens > limit[0]:
        price = limit[1]
    return price


# Cached-input pricing.
# Claude. Source: Anthropic's prompt-caching and cost docs as bundled in the Claude API skill, checked by the
# controller on 2026-11-27. A cache read costs a fraction of the input price (per model); a cache write costs
# 1.25x input with the 5-minute TTL and 2x with the 1-hour TTL. Our batch payload sets ttl "1h"
# (`catalog.request_payload`); online sets none (5 minutes). The 50% batch discount applies to every token,
# cache reads and writes included (the source states the discounts stack).
CLAUDE_CACHE_READ = {"claude-haiku-5-5": 0.10, "claude-sonnet-5-5": 0.05, "claude-opus-5-5": 0.05,
                     "claude-sonnet-5-6": 0.05, "claude-opus-5-6": 0.05,
                     "claude-fable-5-2": 0.025, "claude-fable-5-1": 0.025}
CLAUDE_CACHE_READ_DEFAULT = 0.10  # every other Claude model in the catalog
CLAUDE_WRITE_5M, CLAUDE_WRITE_1H = 1.25, 2.0

# OpenAI: the "Cached input" column of developers.openai.com/api/docs/pricing (checked 2026-12-14). The Batch
# table there lists cached input at half the standard cached price, so the 50% batch discount stacks.
OPENAI_CACHED: dict[str, float] = {
    "gpt-6.3-astra": 0.40, "gpt-6.2-astra": 0.40, "gpt-6.2-sol": 0.10, "gpt-6.1-sol": 0.10, "gpt-6.1-terra": 0.05,
    "gpt-6-astra": 1.0, "gpt-6-sol": 0.20, "gpt-6-luna": 0.01,
    "gpt-5.6-sol": 0.50, "gpt-5.6-terra": 0.20, "gpt-5.6-luna": 0.02,
    "gpt-5.5": 0.50, "gpt-5.4": 0.25, "gpt-5.4-mini": 0.075, "gpt-5.2": 0.175,
}

# OpenAI cache writes: 1.25x input on GPT-5.6 and later (the "30m write" column of the pricing page, checked
# 2026-12-22; its Long and Batch columns scale the same way). The rate replaces the input price, it is not added
# to it. Earlier models have no write charge. OpenAI does not say that Chat Completions' `prompt_tokens` includes
# the written tokens; we assume so, because its caching guide subtracts them from the Responses API input total.
OPENAI_WRITE = 1.25
OPENAI_WRITE_MODELS = {
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-astra", "gpt-6-sol",
    "gpt-6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
}

# Gemini: implicit-cache (cached input) price as a fraction of the input price, from aistudio.google.com/docs/
# pricing (checked 2026-12-14). Gemini 4 models: 0.05x (e.g. neon $0.15 on $3.00; carbon $0.10, then $0.20 from
# 2026-12-01, follows the dated input price). Earlier models: 0.10x. Batch prices there halve the cached
# price too, so the 50% batch discount stacks. Cache storage fees (explicit caches) are not modelled.
GEMINI_CACHE_READ = {"gemini-helium": 0.05, "gemini-4-neon": 0.05, "gemini-4-hydrogen": 0.05, "gemini-4-carbon": 0.05,
                     "gemini-4-argon": 0.05}
GEMINI_CACHE_READ_DEFAULT = 0.10
# From 2027-01-12 cache writes on Gemini 4 models cost 1.25x the input price (caching page, checked 2026-12-22).
# Batch jobs are exempt for now. The API does not report how many tokens it wrote, so all uncached input of a
# prompt long enough to be cached is priced as written: an upper bound, disclosed by `cost_notes`.
GEMINI_WRITE, GEMINI_WRITE_SINCE, GEMINI_CACHE_MIN_TOKENS = 1.25, "2027-01-12", 4096
GEMINI_WRITE_MODELS = {"gemini-helium", "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-argon"}


def _gemini_charges_writes(model: str, batch: bool, on) -> bool:
    return model in GEMINI_WRITE_MODELS and not batch and _as_date(on).isoformat() >= GEMINI_WRITE_SINCE


def _provider(model: str) -> str | None:
    from llmcoder.catalog import MODELS
    spec = MODELS.get(model)
    return spec.provider if spec else None


def usage_cost(model: str, input_tokens: int, cached_tokens: int, cache_write_tokens: int, output_tokens: int,
               *, batch: bool = False, on=None, prices: dict | None = None) -> float | None:
    """USD for one completion. `input_tokens` is the provider's total prompt count, cached tokens
    included (Claude and OpenAI: read + write + uncached). Thinking tokens are part of `output_tokens`.
    None when the model has no known price."""
    price = price_for(model, on, input_tokens, prices)
    if price is None:
        return None
    p_in, p_out = price
    cached, written = cached_tokens or 0, cache_write_tokens or 0
    provider = _provider(model)
    if provider == "claude":
        uncached = max(input_tokens - cached - written, 0)
        write_mult = CLAUDE_WRITE_1H if batch else CLAUDE_WRITE_5M
        read_mult = CLAUDE_CACHE_READ.get(model, CLAUDE_CACHE_READ_DEFAULT)
        total = (uncached * p_in + cached * p_in * read_mult + written * p_in * write_mult
                 + output_tokens * p_out) / 1e6
    elif provider == "chatgpt":
        # Long-prompt cached input doubles with the input price on OpenAI's page, so scale it the same way.
        base_in = price_for(model, on, 0, prices)[0]
        cached_price = OPENAI_CACHED[model] * p_in / base_in if model in OPENAI_CACHED else p_in
        uncached = max(input_tokens - cached, 0)
        written = min(written, uncached)
        write_mult = OPENAI_WRITE if model in OPENAI_WRITE_MODELS else 1.0
        total = ((uncached - written) * p_in + written * p_in * write_mult + cached * cached_price
                 + output_tokens * p_out) / 1e6
    else:  # Gemini: implicit-cache reads at their published fraction of the input price
        read_mult = GEMINI_CACHE_READ.get(model, GEMINI_CACHE_READ_DEFAULT)
        writes = _gemini_charges_writes(model, batch, on) and input_tokens >= GEMINI_CACHE_MIN_TOKENS
        total = (max(input_tokens - cached, 0) * p_in * (GEMINI_WRITE if writes else 1.0)
                 + cached * p_in * read_mult + output_tokens * p_out) / 1e6
    return total * (BATCH_DISCOUNT if batch else 1.0)


def cost_notes(model: str, batch: bool, on=None) -> list[str]:
    """Caveats to print next to a cost figure for `model` on date `on` (default today)."""
    if _gemini_charges_writes(model, batch, on):
        return ["Google does not report Gemini 4 cache writes (1.25x input), so recorded costs count all uncached "
                f"input of prompts of {GEMINI_CACHE_MIN_TOKENS:,}+ tokens as written: an upper bound"]
    return []
