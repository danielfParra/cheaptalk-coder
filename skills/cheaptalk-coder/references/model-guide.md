# Model and API reference for the coding tool

last_verified: 2026-11-26
Sources: the official docs pages listed per provider, read on 2026-11-26. **(unverified)** marks points the pages did not state, or that came from a summary of a long page rather than its exact text. These must be confirmed with a test call before the engine relies on them.

This file is the seed of the skill's per-provider model guide (spec §5.13). Before relying on it, the skill checks `last_verified`. If it is older than 30 days, or a model is missing, the skill re-reads the source pages.

---

## 1. Claude (Anthropic)

Sources:
- platform.claude.com/docs/en/about-claude/models/overview
- /build-with-claude/effort
- /build-with-claude/structured-outputs
- /build-with-claude/prompt-caching
- /build-with-claude/batch-processing
- /build-with-claude/prompt-engineering/claude-prompting-best-practices
- /prompting-claude-haiku-5-5

### Current models (1M context, 128K max output unless noted; $/MTok in / out)

| Model ID | In / Out | Retirement not before | Notes |
|---|---|---|---|
| `claude-haiku-5-5` | 0.10 / 0.50 (≤100K prompt) | 2027-10-07 | Cheapest; good candidate for bulk coding |
| `claude-sonnet-5-5` | 2 / 10 | 2027-09-28 | |
| `claude-opus-5-5` | 4 / 20 | 2027-09-22 | |
| `claude-fable-5-2` | 8 / 40 | 2027-11-09 | **Missing from `model_config.py`** (has `claude-fable-5-1`) |
| `claude-fable-5-1` | 10 / 50 | — | |
| `claude-opus-5`, `claude-sonnet-5`, `claude-fable-5` | 5/25, 2/10, 10/50 | — | Previous generation |
| `claude-opus-4-8`, `-4-7`, `-4-6` | 5 / 25 | — | |
| `claude-sonnet-4-6` | 3 / 15 | — | |
| `claude-haiku-4-5-20251001` | 1 / 5 | — | 200K / 64K |

- Deprecated: `claude-opus-4-5-20251101`, `claude-sonnet-4-5-20250929`.
- Retired: Opus 4.1, Opus 4, Sonnet 4.
- Mythos models have limited availability and are not for the tool.

### How to call
- Messages API. `system=[{"type":"text","text": <prompt>, "cache_control":{"type":"ephemeral"}}]`, `messages=[{"role":"user","content": <row message>}]`, `max_tokens`.
- **Effort:** `output_config={"effort": "low"|"medium"|"high"|"xhigh"|"max"}`. Defaults: Haiku 5.5 `medium`, Sonnet 5.5 `high`, Opus 5.5 `medium`.
- **Thinking:**
  - Haiku 5.5: `{"type":"adaptive"}` (default on) or `{"type":"disabled"}`. Disabled works only at `low`/`medium`/`high`; at `xhigh`/`max` it returns 400. `budget_tokens` returns 400.
  - Opus 5.5: thinking is always on; `disabled` returns 400.
  - Sonnet 5.5: `between_tools` only at `low`/`medium`/`high`.
- **Temperature:** on API version `2026-10-21` and later, `temperature`, `top_p` or `top_k` return 400 for Haiku 5.5 **(unverified for other models: summary)**. v1.0.1 still sends temperature for `claude-haiku-4-5` and for 4.6 models with thinking disabled. A test call per model is needed.
- **Prefill** (a partial assistant turn at the end of the request): returns 400 on Claude 4.6 and later.
- **Structured output:** `output_config={"format":{"type":"json_schema","schema":{...}}}`. Every object needs `additionalProperties: false`. No `oneOf`, no numeric or length constraints. The old `output_format` parameter is deprecated. The Python SDK offers `client.messages.parse(...)`.
- **Caching:**
  - `cache_control: {"type":"ephemeral"}`, with optional `"ttl":"1h"`.
  - Minimum cacheable prompt: 512 tokens for Haiku 5.5; 4,096 for Haiku 4.5 **(summary)**.
  - Check `cache_read_input_tokens` to confirm it worked.
- **Batch:**
  - `client.messages.batches.create(requests=[{custom_id, params}])`, then `.retrieve`, then `.results`.
  - 50% discount.
  - Limits: 100,000 requests or 256 MB per batch. A batch expires after 24 h. Results are kept 29 days.
  - `custom_id` must match `^[a-zA-Z0-9_-]{1,64}$`.
- **Model-specific cautions:**
  - Haiku 5.5 may refuse (`stop_reason: "refusal"`, `reasoning_extraction`) when the prompt asks for its reasoning in the answer. This is a risk for the CoT `reason` field; check it in a pilot.
  - At `low` effort, Haiku 5.5 skips more checks.

### Prompt guidance (prompting best practices)
- Explain *why* a rule exists; the model generalizes from the reason.
- No capitals or "MUST"/"CRITICAL": current models over-apply them.
- Say what to do rather than what not to do.
- Use 3–5 varied examples in `<example>` tags inside `<examples>`.
- Use XML tags for the sections.
- A role in the system prompt helps.
- Remove rules that over-trigger.

---

## 2. OpenAI (GPT)

Sources:
- developers.openai.com/api/docs/models and the pages of each model
- /guides/latest-model
- /guides/reasoning
- /guides/structured-outputs
- /guides/prompt-caching
- /guides/batch
- /deprecations

### Current models (1.05M context, 128K max output unless noted; $/1M in / out / cached in)

| Model ID | In / Out / Cached | `reasoning_effort` values [default] | In `model_config.py`? |
|---|---|---|---|
| `gpt-6.2-astra` | 8 / 40 / 0.40 | low, medium, high, xhigh, max (`none` → 400) [unverified] | **No** |
| `gpt-6.2-sol` | 2 / 10 / 0.10 | low, medium, high, xhigh, max (`none` → 400) [unverified] | **No** |
| `gpt-6.1-sol` | 2 / 10 / 0.10 | low, medium, high, xhigh, max [medium] | yes |
| `gpt-6.1-terra` | 1 / 5 / 0.05 | none, low, medium, high, xhigh, max [medium] | yes |
| `gpt-6-astra` | 10 / 50 / 1 | low … max (`none` → 400) | yes |
| `gpt-6-sol` | 2 / 10 / 0.20 | none … max [medium] | **No** |
| `gpt-6-luna` | 0.10 / 0.50 / 0.01 | none … max [medium] | yes |
| `gpt-5.6-sol` / `-terra` / `-luna` | sol 5/30/0.50 (since its promo ended 2026-11-30; checked 2026-12-14), 2/12/0.20, 0.20/1.20/0.02 | none … max [medium] | **No** |
| `gpt-5.5` | 5 / 30 / 0.50 | none … xhigh [medium] | **No** |
| `gpt-5.4` | 2.50 / 15 / 0.25 | none … xhigh [none] | yes |
| `gpt-5.4-mini` (400K context) | 0.75 / 4.50 / 0.075 | none … xhigh [none] | yes |

Shutdowns:
- **2026-12-11:** `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro` and their dated snapshots. Replacements: `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6-luna`.
- **2027-04-01:** `gpt-5.1`, `gpt-5.4-nano`.
- `gpt-5.2`: $1.75 / $14 / $0.175 cached (OpenAI pricing page, 2026-11-29). Its context size is not on that page; cheaptalk-coder assumes 200K.
- OpenAI prompts above 272K input tokens cost about 2× input and 1.5× output (relevant to category creation, not per-row coding).

### How to call
- **Responses API is recommended for reasoning models.** Chat Completions is still supported for basic calls on every model above. v1.0.1 uses Chat Completions.
- Responses request shape: `{"model": ..., "reasoning": {"effort": "low"}, "max_output_tokens": N, "input": [{"role":"developer","content": <prompt>}, {"role":"user","content": <row message>}]}`.
- On GPT-6.2 and later, put the reusable prompt in a leading `developer` message. Top-level `instructions` is appended after `input` and billed uncached on every request.
- Chat Completions uses top-level `reasoning_effort`. Its max-token parameter name was not confirmed on these pages **(unverified)**; v1.0.1 uses `max_completion_tokens`.
- **Temperature / top_p:** the GPT-6.2 migration guide says to omit them (and `logprobs` / `top_logprobs`). Rules for older models are **unverified**.
- **Structured output (Responses):** `"text": {"format": {"type":"json_schema","name": ..., "schema": {...}, "strict": true}}`. The root must be an object, every field in `required`, `additionalProperties: false`. The Chat Completions `response_format` shape is **unverified**.
- **Caching:**
  - Automatic.
  - GPT-5.6 and later: minimum prefix 1,024 tokens. Use `prompt_cache_options.ttl` = `"30m"` (default) or `"12h"` (Responses only). `prompt_cache_key` is optional.
  - Older models: `prompt_cache_retention`.
- **Batch:**
  - Endpoints `/v1/responses` and `/v1/chat/completions`. One JSONL line per request: `{"custom_id","method":"POST","url","body"}`.
  - One model per file. 50% discount. Window `"24h"`.
  - Limits: 50,000 requests and 200 MB per file. Output files are kept 30 days by default (`output_expires_after` 1 h–30 d).

### Prompt guidance (latest-model guide)
- GPT-6.2 is more concise by default; remove redundant "be concise" instructions.
- With ambiguous intent it may propose a next step and wait. For the classifier, say explicitly that it must return the labels and not ask questions.
- Keep the prompt prefix unchanged across requests so it stays cached.

---

## 3. Gemini (Google)

Sources (ai.google.dev/gemini-api/docs/* redirects to aistudio.google.com/docs/*):
- /docs/models
- /docs/thinking
- /docs/structured-output
- /docs/batch-api
- /docs/caching
- /docs/pricing
- /docs/deprecations
- /docs/whats-new-gemini-4-neon

### Current models (1,048,576 context; 65,536 default max output for Gemini 4 and 3.5 Flash-Lite; $/1M in / out, standard)

| Model ID | In / Out (batch) | `thinking_level` values [default] | In `model_config.py`? |
|---|---|---|---|
| `gemini-4-neon` | 3.00 / 15.00 (1.50 / 7.50) | low, medium, high, xhigh [high]; `minimal` → error | **No** |
| `gemini-4-hydrogen` (stable) | 1.50 / 7.50 (0.75 / 3.75) | low, medium, high, xhigh [high] | **No** |
| `gemini-4-carbon` | 2.00 / 10.00 → **4.00 / 20.00 from 2026-12-01** | low, medium, high [medium] | **No** |
| `gemini-4-argon` | same as carbon (4.00 / 20.00); **deprecated**: from 2026-12-15 Google serves it as carbon | low, medium, high [medium] | yes |
| `gemini-3.8-flash` | 0.75 / 3.75 → **1.50 / 7.50 from 2027-01-01** | low, medium, high [medium]; no `minimal` | yes |
| `gemini-3.6-flash` | same as 3.8 Flash | minimal, low, medium, high [medium] | **No** |
| `gemini-3.5-flash-lite` | 0.30 / 2.50 (0.15 / 1.25) | minimal, low, medium, high [minimal] | yes |
| `gemini-3.1-flash-lite` (shutdown 2027-05-07) | 0.25 / 1.50 (summary) | minimal … high [minimal] | **No** |
| `gemini-3.1-pro-preview` | 2.00 / 12.00 (summary) | low, medium, high [high] | yes |
| `gemini-3-flash-preview` (replacement: 3.6 Flash) | 0.50 / 3.00 (summary) | minimal … high [high] | yes |

Other dated changes:
- From 2026-12-01, `gemini-2.5-flash` routes to `gemini-3.5-flash-lite` and `gemini-2.5-pro` to `gemini-3.8-flash`.
- Shut down: `gemini-3-pro-preview` and `gemini-3.1-flash-lite-preview`.

### How to call
- **Two APIs:**
  - The docs' main path is the **Interactions API**: `client.interactions.create(model=, input=, generation_config={"thinking_level": "low"}, response_format={...})`.
  - **Batch works only with `generateContent`**: `client.models.generate_content(model=, contents=, config=types.GenerateContentConfig(system_instruction=..., response_mime_type="application/json", response_schema=..., max_output_tokens=...))`. v1.0.1 uses this one. The exact `thinking_config` field shape in `generateContent` is **unverified**.
- **Temperature / top_p / top_k:** removed on Gemini 4. In-range values are ignored, out-of-range values return 400. Older models **unverified**.
- **Thinking cannot be turned off on Gemini 4.** `max_output_tokens` covers thinking plus the answer: small caps give empty or incomplete output. **v1.0.1's 8192 default may be too low**; Google says to remove low caps.
- **Structured output:** supported on Gemini 4, 3.8 Flash and 3.5 Flash-Lite. Google says to use it instead of asking for JSON in the prompt. `minItems`/`maxItems` are enforced; length and property-count limits are not.
- **Caching:**
  - Implicit by default. Minimum input: 4,096 tokens for Gemini 4, 3.8/3.6 Flash and 3.1 Pro.
  - **Explicit caches (`cached_content`, `caches.create`) are rejected on all Gemini 4 models.** They still work on Gemini 3 and 2.5 (beta, `v1beta`).
- **Batch:**
  - `client.batches.create(model=, src=, config={"display_name": ...})`.
  - Input: inline (under 20 MB total), or a JSONL file (`{"key", "request"}` per line, up to 2 GB) uploaded with `client.files.upload`.
  - 50% discount. Target turnaround 24 h; the job expires after 48 h.
  - Result retention **unverified**.
- The docs mention a `gemini-decision-1` / Decisions API for single-choice classification **(not read; worth a look)**.

### Prompt guidance (Gemini 4 Neon page)
- Evaluate at every thinking level with a high `max_output_tokens`, then keep the lowest level that meets the quality bar.
- For high-volume, low-latency classification, Google points to Gemini 3.5 Flash-Lite instead of Neon.

---

## 4. Suggested effort for coding chat messages (skill's starting point)

The **(builder's call)** suggestions below come from the provider guidance above, to be confirmed with the pilot at two levels (spec §5.13):

| Task difficulty | Claude | GPT | Gemini |
|---|---|---|---|
| Clear, surface-level categories (e.g. paper Application 2: promises, appeals) | Haiku 5.5 `low`, thinking `disabled` | `gpt-6.1-terra` / `gpt-6-luna` `none` or `low`; GPT-6.2 `low` (its minimum) | 3.5 Flash-Lite `minimal`/`low`; Gemini 4 `low` |
| Inductive or many categories (e.g. Application 3) | Haiku 5.5 `medium` (adaptive) or Sonnet 5.5 `low`/`medium` | `low` / `medium` | Gemini 4 `low` / `medium` |
| Conversational, multi-label, needs context (e.g. Application 1) | Sonnet 5.5 or Opus 5.5 `medium`/`high` | `medium` / `high` | Gemini 4 `medium` / `high` |

`xhigh`/`max` are not suggested for coding: docs warn they can exhaust output limits on simple JSON tasks.

## 5. Changes this implies for `model_config.py` (core build)

- **Add:**
  - `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-sol`, `gpt-5.6-*`, `gpt-5.5`;
  - `claude-fable-5-2`;
  - `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-3.6-flash`.

  Each one with verified efforts and defaults.
- **Fix:**
  - Gemini 4 efforts (add `xhigh` for Neon and Hydrogen; no `minimal`);
  - Claude temperature rules after a test call per model;
  - `max_tokens` defaults for models whose thinking counts against output.
- **Remove or flag:** models shut down or about to be (GPT-5 family on 2026-12-11).
- **Bump** `CATALOG_DATE`.
