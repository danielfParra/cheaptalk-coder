# Model and API reference for the coding tool

last_verified: 2026-12-21
Sources: the official docs pages listed per provider, read on 2026-12-21. No test calls were made. **(unverified)** marks points the pages do not state; confirm them with a test call before relying on them. **(not re-checked)** marks points kept from the 2026-11-26 reading because the page is no longer served.

Before relying on this guide, check `last_verified`. If it is older than 30 days, or a model is missing, re-read the source pages.

---

## 1. Claude (Anthropic)

Sources:
- platform.claude.com/docs/en/about-claude/models/overview
- /build-with-claude/effort
- /build-with-claude/structured-outputs (and its schema-rules, later-models and output-that-never-matches pages)
- /build-with-claude/thinking/reference/configuration
- /build-with-claude/prompt-caching
- /build-with-claude/batch-processing
- /build-with-claude/prompt-engineering/claude-prompting-best-practices
- /prompting-claude-haiku-5-5
- /about-claude/pricing, /about-claude/model-deprecations, /manage-claude/api-and-data-retention

### Current models (1M context, 128K max output unless noted; $/MTok in / out)

| Model ID | In / Out | Retirement not before | Notes |
|---|---|---|---|
| `claude-haiku-5-5` | 0.10 / 0.50 (≤100K prompt) | 2027-10-07 | Cheapest; good candidate for bulk coding |
| `claude-sonnet-5-6` | 2 / 10 | 2027-12-21 | Current Sonnet |
| `claude-opus-5-6` | 4 / 20 | 2027-12-21 | Current Opus; needs 30-day data retention (see below) |
| `claude-sonnet-5-5` | 2 / 10 | 2027-09-28 | The only 5.5 or 5.6 Sonnet/Opus that can skip up-front thinking (`between_tools`) |
| `claude-opus-5-5` | 4 / 20 | 2027-09-22 | |
| `claude-fable-5-2` | 8 / 40 | 2027-11-09 | Needs 30-day data retention |
| `claude-fable-5-1` | 10 / 50 | 2027-09-01 | Needs 30-day data retention |
| `claude-opus-4-6` | 5 / 25 | 2027-02-05 | |
| `claude-sonnet-4-6` | 3 / 15 | 2027-02-17 | |
| `claude-haiku-4-5-20251001` | 1 / 5 | 2026-10-15 (date passed; still active) | 200K / 64K |

- Served but not in the catalog: `claude-opus-5`, `claude-sonnet-5`, `claude-fable-5`, `claude-opus-4-8`, `claude-opus-4-7`.
- Deprecated: `claude-opus-4-5-20251101` (retires 2027-01-22).
- Retired: Sonnet 4.5 (2026-11-30), Opus 4.1, Opus 4, Sonnet 4.
- Haiku 5.5 prompts above 100K tokens cost 0.50 / 2.50.
- **Data retention:** Opus 5.6 and the Fable models require 30-day retention of prompts and answers; an account with standard retention already meets this. Zero data retention needs an agreement between the organization and Anthropic: choosing a model does not provide it. Under such an agreement, Opus 5.5, Sonnet 5.6 and Haiku 5.5 can be used, and Opus 5.6 and Fable only if Anthropic allows it. **`--batch` is never zero-retention:** Anthropic stores the requests and answers for up to 29 days. If the ethics approval or consent form promises zero retention, confirm the agreement first and do not use `--batch`.
- Mythos models have limited availability and are not for the tool.

### How to call
- Messages API. `system=[{"type":"text","text": <prompt>, "cache_control":{"type":"ephemeral"}}]`, `messages=[{"role":"user","content": <row message>}]`, `max_tokens`.
- **Effort:** `output_config={"effort": "low"|"medium"|"high"|"xhigh"|"max"}`. Defaults: `medium` on Haiku 5.5, Opus 5.5, Opus 5.6 and Sonnet 5.6; `high` on Sonnet 5.5 and the Fable models. A level is calibrated per model: pilot again when changing model.
- **Thinking:**
  - Haiku 5.5: `{"type":"adaptive"}` (default on) or `{"type":"disabled"}`. Disabled works only at `low`/`medium`/`high`; at `xhigh`/`max` it returns 400. `budget_tokens` returns 400.
  - Opus 5.5, Opus 5.6, Sonnet 5.6 and the Fable models: thinking is always on; `disabled` and `between_tools` return 400. Lower the effort instead.
  - Sonnet 5.5: `between_tools` only at `low`/`medium`/`high`.
- **Temperature:** the engine uses API version `2023-06-01`. There, models from 4.7 on accept only the default; Opus 4.6, Sonnet 4.6 and Haiku 4.5 accept 0–1 with thinking off. API version `2026-10-21` rejects `temperature`, `top_p` and `top_k` on every model.
- **Prefill** (a partial assistant turn at the end of the request): returns 400 on Claude 4.6 and later.
- **Structured output:** `output_config={"format":{"type":"json_schema","schema":{...}}}`. Every object needs `additionalProperties: false`. No `oneOf`, no `minimum`/`maximum`; length limits are not enforced. On the 5.6 models the answer can stop with `stop_reason: "schema_enforcement_failed"` (HTTP 200, billed): the engine discards it and records the row as an error, so running again retries it. That cost is not in the run's `usage.json`.
- **Caching:**
  - `cache_control: {"type":"ephemeral"}`, with optional `"ttl":"1h"`.
  - Minimum cacheable prompt: 512 tokens for the 5.5 and 5.6 models and Fable; 1,024 for Sonnet 4.6; 4,096 for Opus 4.6 and Haiku 4.5.
  - Check `cache_read_input_tokens` to confirm it worked.
- **Batch:**
  - `client.messages.batches.create(requests=[{custom_id, params}])`, then `.retrieve`, then `.results`.
  - 50% discount.
  - Limits: 100,000 requests or 256 MB per batch. A batch expires after 24 h. Results are kept 29 days.
  - `custom_id` must match `^[a-zA-Z0-9_-]{1,64}$`.
- **Model-specific cautions:**
  - Haiku 5.5 may refuse (`stop_reason: "refusal"`, `reasoning_extraction`) when the prompt asks for its reasoning in the answer. This is a risk for the CoT `reason` field; check it in a pilot.
  - At `low` effort, Haiku 5.5 is more likely to skip a check in long agent prompts.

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
- /pricing
- /guides/latest-model
- /guides/reasoning
- /guides/structured-outputs
- /guides/prompt-caching
- /guides/batch
- /deprecations

### Current models (1.05M context, 128K max output unless noted; $/1M in / out / cached in)

| Model ID | In / Out / Cached | `reasoning_effort` values [provider default] |
|---|---|---|
| `gpt-6.3-astra` | 8 / 40 / 0.40 | low, medium, high, xhigh [medium]; `max` only in the Responses API, so the engine does not offer it |
| `gpt-6.2-astra` | 8 / 40 / 0.40 | low, medium, high, xhigh, max (`none` → 400) [unverified] |
| `gpt-6.2-sol` | 2 / 10 / 0.10 | low, medium, high, xhigh, max (`none` → 400) [unverified] |
| `gpt-6.1-sol` | 2 / 10 / 0.10 | low, medium, high, xhigh, max [medium] |
| `gpt-6.1-terra` | 1 / 5 / 0.05 | none, low, medium, high, xhigh, max [medium] |
| `gpt-6-astra` | 10 / 50 / 1 | low … max (`none` → 400) [unverified] |
| `gpt-6-sol` | 2 / 10 / 0.20 | none … max [medium] |
| `gpt-6-luna` | 0.10 / 0.50 / 0.01 | none … max [medium] |
| `gpt-5.6-sol` / `-terra` / `-luna` | 5/30/0.50, 2/12/0.20, 0.20/1.20/0.02 | none … max [medium] |
| `gpt-5.5` | 5 / 30 / 0.50 | none … xhigh [medium] |
| `gpt-5.4` | 2.50 / 15 / 0.25 | none … xhigh [none] |
| `gpt-5.4-mini` (400K context) | 0.75 / 4.50 / 0.075 | none … xhigh [none] |
| `gpt-5.2` (400K context; the engine plans with 200K) | 1.75 / 14 / 0.175 | none … xhigh [none] |

- Shut down: `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro`. Shutting down 2027-04-01: `gpt-5.1`, `gpt-5.4-nano`.
- Prompts above 272K input tokens cost 2× input and 1.5× output on the 1.05M-context models (relevant to category creation, not per-row coding).
- Cache writes cost 1.25× input on GPT-5.6 and later. The engine's recorded costs include it.

### How to call
- **Responses API is recommended for reasoning models.** Chat Completions is still supported on every model above, and the engine uses it.
- Responses request shape: `{"model": ..., "reasoning": {"effort": "low"}, "max_output_tokens": N, "input": [{"role":"developer","content": <prompt>}, {"role":"user","content": <row message>}]}`.
- On GPT-6.2 and later, put the reusable prompt in a leading `developer` message. Top-level `instructions` is appended after `input` and billed uncached on every request.
- Chat Completions uses top-level `reasoning_effort`. The engine sends `max_completion_tokens` (the pages read do not name the Chat Completions parameter: **unverified**).
- **Temperature / top_p:** omit them on GPT-6.2 (and `logprobs` / `top_logprobs`) **(not re-checked)**. On `gpt-5.4` they can return 400 when reasoning is on. Rules for other models are **unverified**.
- **Structured output (Responses):** `"text": {"format": {"type":"json_schema","name": ..., "schema": {...}, "strict": true}}`. The root must be an object, every field in `required`, `additionalProperties: false`. Chat Completions takes the same schema in `"response_format": {"type":"json_schema","json_schema": {"name": ..., "strict": true, "schema": {...}}}`.
- **Caching:**
  - Automatic.
  - GPT-5.6 and later: minimum prefix 1,024 tokens. Use `prompt_cache_options.ttl` = `"30m"` (default) or `"12h"` (Responses only). `prompt_cache_key` is optional.
  - Older models: `prompt_cache_retention`.
- **Batch:**
  - Endpoints `/v1/responses` and `/v1/chat/completions`. One JSONL line per request: `{"custom_id","method":"POST","url","body"}`.
  - One model per file. 50% discount. Window `"24h"`.
  - Limits: 50,000 requests and 200 MB per file. Output files are kept 30 days by default (`output_expires_after` 1 h–30 d).

### Prompt guidance (latest-model guide)
- GPT-6.2 is more concise by default; remove redundant "be concise" instructions **(not re-checked)**.
- With ambiguous intent GPT-6.2 may propose a next step and wait. For the classifier, say explicitly that it must return the labels and not ask questions **(not re-checked)**.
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

| Model ID | In / Out (batch) | `thinking_level` values [default] |
|---|---|---|
| `gemini-helium` (a Gemini 4 model, released 2026-12-18; Hydrogen's successor for high-volume work) | 1.50 / 7.50 (0.75 / 3.75) | minimal, low, medium, high, xhigh [high] |
| `gemini-4-neon` | 3.00 / 15.00 (1.50 / 7.50) | low, medium, high, xhigh [high]; `minimal` → error |
| `gemini-4-hydrogen` | 1.50 / 7.50 (0.75 / 3.75) | low, medium, high, xhigh [high] |
| `gemini-4-carbon` | 4.00 / 20.00 (2.00 / 10.00) | low, medium, high [medium] |
| `gemini-3.8-flash` | 0.75 / 3.75 → **1.50 / 7.50 from 2027-01-01** | low, medium, high [medium]; no `minimal` |
| `gemini-3.6-flash` | same as 3.8 Flash | minimal, low, medium, high [medium] |
| `gemini-3.5-flash-lite` | 0.30 / 2.50 (0.15 / 1.25) | minimal, low, medium, high [minimal] |
| `gemini-3.1-flash-lite` (shutdown 2027-05-07) | 0.25 / 1.50 | minimal … high [minimal] |
| `gemini-3.1-pro-preview` | 2.00 / 12.00 (≤200K prompt; 4.00 / 18.00 above) | low, medium, high [high] |
| `gemini-3-flash-preview` (replacement: 3.6 Flash) | 0.50 / 3.00 | minimal … high [high] |

- `gemini-4-argon` is retired: since 2026-12-15 Google answers its requests with `gemini-4-carbon`, and the engine refuses it.

Other dated changes:
- **From 2027-01-12**, cache writes on Gemini 4 models cost 1.25× input for online calls (batch jobs are exempt for now). Google does not report the written tokens, so the engine counts all uncached input of prompts of 4,096+ tokens as written (an upper bound).
- Since 2026-12-01, `gemini-2.5-flash` routes to `gemini-3.5-flash-lite` and `gemini-2.5-pro` to `gemini-3.8-flash`.
- Shut down: `gemini-3-pro-preview` and `gemini-3.1-flash-lite-preview`.

### How to call
- **Two APIs:**
  - The docs' main path is the **Interactions API**: `client.interactions.create(model=, input=, generation_config={"thinking_level": "low"}, response_format={...})`.
  - **Batch works only with `generateContent`**: `client.models.generate_content(model=, contents=, config=types.GenerateContentConfig(system_instruction=..., response_mime_type="application/json", response_json_schema=..., thinking_config={"thinking_level": ...}, max_output_tokens=...))`. The engine uses this one.
- **Temperature / top_p / top_k:** deprecated on Gemini 4 and on 3.5 Flash-Lite, 3.6 Flash and 3.8 Flash. In-range values are ignored, out-of-range values return 400.
- **Thinking cannot be turned off on Gemini 4.** `max_output_tokens` covers thinking plus the answer: small caps give empty or incomplete output. Google says to remove low caps such as 8,192; the engine defaults to 32,768 on Gemini 4.
- **Structured output:** supported on every Gemini model above except `gemini-3-flash-preview`, which Google's support table does not list **(unverified)**. `response_json_schema` takes standard JSON Schema; properties come back in schema order. Length and property-count limits are not enforced.
- **Caching:**
  - Implicit by default. Minimum input: 4,096 tokens for Gemini 4, 3.8/3.6 Flash and 3.1 Pro.
  - **Explicit caches (`cached_content`, `caches.create`) are rejected on all Gemini 4 models.** They still work on earlier models.
- **Batch:**
  - `client.batches.create(model=, src=, config={"display_name": ...})`.
  - Input: inline (under 20 MB total), or a JSONL file (`{"key", "request"}` per line, up to 2 GB) uploaded with `client.files.upload`.
  - 50% discount. Target turnaround 24 h; the job expires after 48 h.
  - Result retention **unverified**.
- **Decisions APIs (not used by the engine):** Google (`gemini-decision-2`) and OpenAI (`POST /v1/decisions`, `gpt-6-luna` only) answer yes/no, choice and score questions with a probability instead of text. They could suit yes/no labels, but would need their own validation against the paper's results.

### Prompt guidance (Gemini 4 Neon page)
- Evaluate at every thinking level with a high `max_output_tokens`, then keep the lowest level that meets the quality bar.
- Google suggests `minimal` thinking for simple classification, on the models that support it.

---

## 4. Suggested effort for coding chat messages (skill's starting point)

The **(builder's call)** suggestions below come from the provider guidance above, to be confirmed with the pilot at two levels (spec §5.13):

| Task difficulty | Claude | GPT | Gemini |
|---|---|---|---|
| Clear, surface-level categories (e.g. paper Application 2: promises, appeals) | Haiku 5.5 `low`, thinking `disabled` | `gpt-6.1-terra` / `gpt-6-luna` `none` or `low`; GPT-6.2 `low` (its minimum) | 3.5 Flash-Lite `minimal`/`low`; Gemini 4 `low` |
| Inductive or many categories (e.g. Application 3) | Haiku 5.5 `medium` (adaptive) or Sonnet 5.6 `low`/`medium` | `low` / `medium` | Gemini 4 `low` / `medium` |
| Conversational, multi-label, needs context (e.g. Application 1) | Sonnet 5.6 or Opus 5.6 `medium`/`high` (Opus 5.5 under zero data retention) | `medium` / `high` | Gemini 4 `medium` / `high` |

`xhigh`/`max` are not suggested for coding: docs warn they can exhaust output limits on simple JSON tasks.
