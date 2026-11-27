"""USD per 1M tokens (input, output), standard tier, from docs/specs/2026-11-26-model-api-reference.md."""

PRICES_DATE = "2026-11-26"

def token_cost(price: tuple[float, float], input_tokens: float, output_tokens: float) -> float:
    """USD for the given token counts at `price` (USD per 1M tokens: input, output)."""
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


PRICES: dict[str, tuple[float, float]] = {
    # Claude
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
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
    "gemini-4-carbon": (2.0, 10.0),  # doubles to 4.00 / 20.00 on 2026-12-01
    "gemini-4-argon": (2.0, 10.0),  # same as carbon; doubles on 2026-12-01
    "gemini-3.8-flash": (0.75, 3.75),  # doubles to 1.50 / 7.50 on 2027-01-01
    "gemini-3.6-flash": (0.75, 3.75),  # same as 3.8 Flash
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),  # unverified
    "gemini-3.1-pro-preview": (2.0, 12.0),  # unverified
    "gemini-3-flash-preview": (0.50, 3.00),  # unverified
}
