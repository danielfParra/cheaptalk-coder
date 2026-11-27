"""USD per 1M tokens (input, output), standard tier, from docs/specs/2026-11-26-model-api-reference.md.

`PRICES` keeps one (input, output) tuple per model: the price in effect when the reference was read.
Dated changes live in `PRICE_CHANGES`, cache rates in their own tables; `price_for` and `usage_cost` are
the lookups the engine uses.
"""
from datetime import date

PRICES_DATE = "2026-11-26"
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
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    # OpenAI
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6-sol": (2.0, 10.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-sol": (4.0, 20.0),
    "gpt-5.6-terra": (2.0, 12.0),
    "gpt-5.6-luna": (0.20, 1.20),
    "gpt-5.5": (5.0, 30.0),
    "gpt-5.4": (2.50, 15.0),
    "gpt-5.4-mini": (0.75, 4.50),
    # gpt-5.2: the reference gives no price (its page was not read), so it is deliberately absent
    # Gemini
    "gemini-4-neon": (3.0, 15.0),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-carbon": (2.0, 10.0),  # until 2026-11-30; see PRICE_CHANGES
    "gemini-4-argon": (2.0, 10.0),  # same as carbon; see PRICE_CHANGES
    "gemini-3.8-flash": (0.75, 3.75),  # until 2026-12-31; see PRICE_CHANGES
    "gemini-3.6-flash": (0.75, 3.75),  # same as 3.8 Flash
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),  # unverified
    "gemini-3.1-pro-preview": (2.0, 12.0),  # unverified
    "gemini-3-flash-preview": (0.50, 3.00),  # unverified
}

# Dated price changes (reference doc): (first day in effect, (input, output)). The price used is the one in
# effect on the run's date: today at estimate/run time, the batch submit date at collect time.
PRICE_CHANGES: dict[str, list[tuple[str, tuple[float, float]]]] = {
    "gemini-4-carbon": [("2026-12-01", (4.0, 20.0))],
    "gemini-4-argon": [("2026-12-01", (4.0, 20.0))],
    "gemini-3.8-flash": [("2027-01-01", (1.50, 7.50))],
    "gemini-3.6-flash": [("2027-01-01", (1.50, 7.50))],
}

# Haiku 5.5 prices hold for prompts up to 100K tokens; beyond that: $0.50 / $2.50 (brief, 2026-11-27).
LONG_PROMPT: dict[str, tuple[int, tuple[float, float]]] = {"claude-haiku-5-5": (100_000, (0.50, 2.50))}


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
                     "claude-fable-5-2": 0.025, "claude-fable-5-1": 0.025}
CLAUDE_CACHE_READ_DEFAULT = 0.10  # every other Claude model in the catalog
CLAUDE_WRITE_5M, CLAUDE_WRITE_1H = 1.25, 2.0

# OpenAI: the "Cached" column of the reference doc (section 2). The reference lists no cached price for
# gpt-5.6-sol/-terra/-luna, so those use the full input price. Whether the batch discount stacks on cached
# input is UNVERIFIED; 0.5x is applied to it and the cost output says so.
OPENAI_CACHED: dict[str, float] = {
    "gpt-6.2-astra": 0.40, "gpt-6.2-sol": 0.10, "gpt-6.1-sol": 0.10, "gpt-6.1-terra": 0.05,
    "gpt-6-astra": 1.0, "gpt-6-sol": 0.20, "gpt-6-luna": 0.01,
    "gpt-5.5": 0.50, "gpt-5.4": 0.25, "gpt-5.4-mini": 0.075,
}

# Gemini 4: explicit caches are rejected and no implicit-cache price is published, so cached tokens are
# billed at the full input price.


def _provider(model: str) -> str | None:
    from llmcoder.catalog import MODELS
    spec = MODELS.get(model)
    return spec.provider if spec else None


def usage_cost(model: str, input_tokens: int, cached_tokens: int, cache_write_tokens: int, output_tokens: int,
               *, batch: bool = False, on=None, prices: dict | None = None) -> float | None:
    """USD for one completion. `input_tokens` is the provider's total prompt count, cached tokens
    included (Claude: read + write + uncached). Thinking tokens are part of `output_tokens`.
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
        cached_price = OPENAI_CACHED.get(model, p_in)
        total = (max(input_tokens - cached, 0) * p_in + cached * cached_price + output_tokens * p_out) / 1e6
    else:  # Gemini: cached tokens at the full input price
        total = token_cost(price, input_tokens, output_tokens)
    return total * (BATCH_DISCOUNT if batch else 1.0)


def cost_notes(model: str, batch: bool) -> list[str]:
    """Caveats to print next to a cost figure for `model`."""
    provider = _provider(model)
    if provider == "chatgpt" and batch:
        return ["batch + cache stacking unverified for OpenAI"]
    if provider == "gemini":
        return ["cached tokens at full price (no published cached rate)"]
    return []
