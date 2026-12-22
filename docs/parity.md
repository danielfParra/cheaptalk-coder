# Parity with the paper pipeline

Reference: `ANALYSIS/Code/text_llms_new.py` (it wins over `ANALYSIS/tool/` v1.0.1).
Checked by `tests/test_parity.py`, using verbatim copies in `tests/parity/` (`code_reference.py`,
`irr_reference.py`). Nothing under `ANALYSIS` is written by the tests.

## What is identical to Code/

- Prompt: `role, context, classificationTask, constraints, format` joined with `"\n"`, strategy text appended
  as `"\n" + text`; files read as UTF-8 and not stripped.
- Per-row user message, including the optional `Game {game}` preamble.
- `row_id` = index after `dropna(subset=[message]).reset_index(drop=True)`; result files are written in
  `row_id` order.
- Result file names (`results_line_temp{T}_modeuser.csv`; `-r{n}` for repeated runs, see below) and column order (label keys, `original_message`,
  `row_id`), and the paper folder layout `Results/{gpt,claude,gemini}/{project}/{strategy}/`.
- Gemini request: `contents = prompt + "\n\n" + user_message`, no system instruction (Code/ lines 511-515).
- Answer parsing: first `{` to last `}`, `literal_eval`, key normalization, missing keys filled with 0.
- `llm_irr.load_temp_files` (copied into the test references) reads the files that `cheaptalk-coder export` writes in
  an end-to-end run, with one entry per temperature. `metrics_analysis.paper_evaluation` is fed the file that
  `export --paper` writes after a fake paper-1 run (`test_end_to_end_paper1_matches_code`), with every
  output path inside a temp folder.
- End to end for paper 1 (`test_end_to_end_paper1_matches_code`): prompt, per-row user messages (with the
  `Game {game}` preamble), exported columns (the 16 keys, `original_message`, `row_id`) and the normalization of
  an aliased key (`discuss_coordinte`) equal what Code/ produces.
- Results are sorted by `row_id` (Code/ did this for GPT and Claude; Gemini was written in completion order).

## Deliberate differences (each with its reason)

1. **Effort and thinking parameters on new models.** Claude gets `thinking` and `output_config.effort`; OpenAI
   gets `reasoning_effort`; Gemini gets `thinking_config.thinking_level`. Code/ sent none of them. Current
   models reason by default and some reject `temperature` unless reasoning is off, so the engine must state
   it. For the paper models at temperature 0 the engine picks the setting that keeps temperature legal:
   `claude-sonnet-4-6` thinking `disabled`, `gpt-5.4-mini` effort `none`.
2. **No temperature where the model rejects it.** `temperature` is sent only when
   `GenerationConfig.allows_temperature`; otherwise the file name uses `temp default`. Code/ sent it
   unconditionally. `gemini-3-flash-preview` is catalogued as taking none although Code/ sent one: the live
   check (below) decides, and if it accepts it, set its `ModelSpec.temperature` to `"always"` and update
   `test_paper_models_payloads`.
3. **Output-token limits.** Code/ used `max_tokens=4096` for Claude and the provider default for OpenAI and
   Gemini. The engine always sends an explicit limit (default 8192), and Gemini 4 models default to 32768
   (65536 max) because their thinking cannot be turned off and counts against output.
4. **Parse failures are retried, not saved as `error` rows during the run.** Code/ writes an `error` row and
   moves on. The engine logs the failure in `errors.jsonl`, leaves the row out of the result file, and a
   resumed run codes it again. `cheaptalk-coder export` appends an `error` row only for rows that still fail, so
   exported files (with `--paper`) match Code/'s shape.
5. **Rows are coded concurrently** (thread pool) with 429/5xx backoff; results are still written atomically
   and sorted by `row_id`.
6. **JSON `true`/`null` parsing.** After `literal_eval` fails, the answer is parsed as JSON, so `true`,
   `false` and `null` work. Code/'s `literal_eval` raises on them and the row becomes an error.
7. **Case-insensitive prompt file names.** `0ShotCoT.txt` (Code/ constant) and `0shotCoT.txt` (the folders)
   both resolve. Code/ only works because Windows is case-insensitive; macOS may not be.
8. **Per-project label keys.** Code/'s `parse_llm_dict` uses one global `EXPECTED_LABEL_KEYS` (paper 1's 16
   keys) for every paper, so re-running papers 2-4 through it turns every row into an `error` row. The
   engine takes the keys per project (`--labels-from-paper` or `--labels`, read from the prompt's
   `format.txt`).
9. **`section_order` setting.** Default `code` (constraints before format), as Code/ and the 2026-05-06
   paper-1 results. `manuscript` (format before constraints) reproduces the earlier pipeline
   (`_archive/Code_legacy_text_llms.py`) behind the Feb-Mar 2026 results for papers 2-3. It is part of the
   run id.
10. **Original CSV stays outside the project; only `row_id`, message and game are sent**, after a
    personal-data scan. Keys live in the OS keychain.

## Paper re-runs

- For paper re-runs, export with `--paper`: keep columns (from `init --keep-col`) are left out, so files match
  Code/'s columns. A plain export keeps them, because the merge step needs them.
- `init --labels-from-paper managerial_leadership_Jordi_Cooper` without `--game-col` uses the CSV's `game` column
  when it has one (Code/ line 703 always sends it) and says so.
- A NaN `game` gives no preamble (Code/ would send "Game nan"); the paper data has none.
- Claude batch requests use a 1 h cache TTL (a batch can outlast the 5 min default).
- Re-runs for the paper use `cheaptalk-coder export --paper`: the keep columns are left out, so each file has exactly
  the label keys, `original_message` and `row_id` (plus `error` on rows that still fail), as Code/ writes them.
  Without `--paper` the keep columns stay (the merge step needs them).
- Repeated runs (`--runs N`) are exported with a run token inside the temperature token:
  `results_line_temp{t}-r{n}_modeuser.csv` (and the `_batch_` form) for run 2 and later; run 1 keeps the plain
  name. The token has no underscore, so `metrics_analysis` (`temp(?P<temp>[^_]+)_mode`) still reads every file.
- Export never silently replaces a file. `.llmcoder_export.json` in the destination folder records which run
  each exported file came from; a file that exists and is not recorded for the same run is refused, naming the
  file and offering `--overwrite`. Re-exporting the same run is allowed.
- Models without temperature export as `tempdefault`. `llm_irr` reads the token after `temp` up to `_mode`
  (`0`, `0.5`, `default`, `default-r2`, ...). With at least two numeric temperatures (files without a run suffix)
  the raters are those temperatures, as before. Otherwise the raters are the repeated runs of the single base
  (`tempdefault`, `tempdefault-r2`, ...; use `--runs N`), and the summary's "Temperatures (raters)" line lists the
  run tokens. A single `tempdefault` file gives no alpha. `llm_inter_irr` takes `temp0` as the representative
  file and falls back to `tempdefault`; a run-suffixed file is never the representative. The edits are in
  `IRR_analysis/llm_irr.py` and `llm_inter_irr.py`; `tests/test_irr.py` shows that numeric-only data gives
  identical outputs to the previous versions (kept in `tests/parity/legacy/`).
- Cost cap (`run --cap` / batch estimation): online runs stop at `--cap`. Batch runs print two lines before submitting (when the model is priced):
  - `Estimated cost: $X (output ~N tokens/row from <source>; assumes no cache hits)` — `<source>` is checked in order: `--expected-output-tokens N`, then the mean output tokens per coded row (including thinking tokens) of the most recent finished matching run (same project, model, effort, thinking) with at least 20 coded rows recorded in `usage.json`, then `max_tokens`.
  - `Maximum possible: $Y (every row at max_tokens=M)` — worst case if every row hits `max_tokens`.
  Input tokens stay conservative at `ceil(chars / 2)` with no assumed cache hits, summed over all unfinished rows, temperatures, and `--runs N` at 50% of the standard rate. If `Estimated cost` exceeds `--cap`, submission is refused. If `Estimated cost <= --cap < Maximum possible`, a warning is printed that the batch cannot be stopped once submitted and `--yes` is required to submit. Models with no known price (`gpt-5.2`) are refused with `--cap`.
- Grouping several messages per request is **not** planned: it breaks one-row-per-request parity with `Code/`. The model-cascade pilot first measures actual cache hits; Claude batch requests already set the 1 h cache TTL.
- Haiku 5.5 thinking `disabled`: `claude-haiku-5-5` accepts `--thinking disabled` at `low`, `medium`, and `high` effort (rejected at `xhigh`/`max`), sending `{"type": "disabled"}`. `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-opus-5-6` and `claude-sonnet-5-6` stay without `disabled`.
- `--structured`: the schema asks for one number per label (0.5 is allowed; values come back as `1` or `1.0`, which the metrics read alike), plus the text `reason` when the prompt asks for it. `reason` stays in `raw_responses.jsonl` and is not a CSV column. The schema version is part of structured run ids only; ids without `--structured` are unchanged. Gemini gets the schema as `response_json_schema`; the online and inline-batch requests were checked offline through the SDK, but the field name in the JSONL file used for large Gemini batches is unverified (Google's page shows no example), so try a small one first. On the Claude 5.6 models an answer that never fits the schema (`schema_enforcement_failed`) is recorded as an error and coded again on the next run; it is billed, and its tokens are in `usage.json` (see billed failures below).
- Output token limit (`run --max-tokens N`): sets `GenerationConfig.max_tokens` (validated `256` to the model's cap), is included in the run fingerprint and run id, and defaults to the model's default (`8192`, or `32768` on Gemini 4, Helium included).
- Subset runs (`--rows FILE`, `--sample N [--seed S] [--stratify COL]`, `--exclude-run RUN_ID`): `--rows` reads integer `row_id`s from a text file or CSV `row_id` column; `--sample` draws a reproducible sample (default `--seed 42`, proportionally stratified by `--stratify COL` with at least 1 per stratum when `N` allows); `--exclude-run` codes the complement of rows already coded in `RUN_ID` (combinable with `--rows`, mutually exclusive with `--sample`) and refuses if `RUN_ID` has pending or ended-but-uncollected batches. Original `row_id`s are never renumbered. Chosen `row_id`s are frozen in `spec.json` and hashed into the run id; re-issuing `--exclude-run` after the excluded run gains rows refuses and names the existing run so no double-billed second run is created.
- Cached-token pricing and date-effective prices (`prices.py`, `usage.json`):
  - **Claude:** per-model cache-read multipliers (`0.10x` Haiku 5.5 and older models, `0.05x` Sonnet/Opus 5.5 and 5.6, `0.025x` Fable 5.1/5.2) and cache-write multipliers (`1.25x` for 5-min online TTL, `2.0x` for 1-hour batch TTL); the 50% batch discount stacks on all token types. Haiku 5.5 prompts exceeding 100K input tokens trigger the `$0.50 / $2.50` long-prompt tier (`estimate_batch` flags this when `ceil(chars / 2) > 100,000`).
  - **OpenAI:** cached tokens use `OPENAI_CACHED` (OpenAI pricing page, checked 2026-11-29). The page's Batch table halves the cached price too, so batch + cache stacking is verified and 0.5x applies to cached input. Cache writes (`prompt_tokens_details.cache_write_tokens`) cost 1.25x input on GPT-5.6 and later, batch discount included (checked 2026-12-22); earlier models have no write charge.
  - **Gemini:** implicit-cache reads (`cached_content_token_count`) are priced at the published fraction of the input price (checked 2026-11-29): 0.05x for Gemini 4 models, 0.10x for earlier ones. Batch halves them too. Explicit-cache storage fees are not modelled. From 2027-01-12 cache writes on Gemini 4 models cost 1.25x input in online calls (batch jobs are exempt for now). Google does not report the written tokens, so all uncached input of prompts of 4,096+ tokens is priced as written: an upper bound. Estimates, foreground runs and category creation print this note; `status` and the web page do not.
  - **Billed failures:** cut, refused, off-schema and empty answers count in `usage.json`, in `raw_responses.jsonl` and towards the cost cap, online, in batches and in category creation. Claude refusals that Anthropic does not bill (before any output, in the `cyber`, `cryptanalysis`, `general_harms` or null category) are left out.
  - **Cache warm-up:** an online run sends its first request alone, so the other workers read the cached prompt instead of each paying to write it.
  - **Date-effective switches:** `gemini-4-carbon` and `gemini-4-argon` switch from `$2.00 / $10.00` to `$4.00 / $20.00` on `2026-12-01`; `gemini-3.8-flash` and `gemini-3.6-flash` switch from `$0.75 / $3.75` to `$1.50 / $7.50` on `2027-01-01`. Estimates and online runs use today's date; `collect` uses the batch `submitted_utc` date stored in batch metadata. `stale_warning` warns when `PRICES_DATE` is older than 30 days. `gpt-5.2` is priced at `$1.75 / $14.00` (cached `$0.175`) since 2026-11-29. `gpt-5.6-sol` is priced at `$5.00 / $30.00` (cached `$0.50`, above 272K input `$10 / $45`) since its `$4 / $20` promotion ended on 2026-11-30 (checked 2026-12-14).
- `cheaptalk-coder collect` goes on past a batch that fails (`BatchCollectError`, not ready), prints one `FAILED` /
  `NOT READY` line per problem (run id, batch id, reason) on stderr. It exits 1 if any batch really failed
  (collect error, missing key, network), 2 if the only problem is batches still running, 0 otherwise. A stuck batch is dropped with
  `cheaptalk-coder collect PROJECT --abandon BATCH_ID --yes`: the batch file is kept, marked `abandoned` (shown by
  `status`), no provider call is made, `collect` skips it and its rows may be submitted again. If the provider
  still finishes that batch, it will be billed, and its results will not be collected.
- `str(ParseError)` carries the reason and the answer length, not the model's answer. The snippet stays in
  `errors.jsonl` and in exported `error` rows.

## Notes on the analysis scripts

- `metrics_analysis.py` calls `main()` at import time, which evaluates and **overwrites** every table and PNG
  under `utils.RESULTS_PATH`. The test therefore patches `utils.RESULTS_PATH`/`DATA_PATH` to a temp tree
  before importing it, and asserts that `ANALYSIS/Results` and `ANALYSIS/IRR_analysis` are unchanged.
- Trust-promises is paper id 3 in `metrics_analysis.PAPERS` (id 2 is commented out), not 2.
- `paper_evaluation` evaluates the three labels of `PAPERS[3]` (`is_promise`, `is_efficiency`,
  `is_ethics`); `uninformative`, which the prompt's `format.txt` also asks for, has no human column in
  `real_answers.csv`.

## Notes on the spec-gaps additions

- `raw_responses.jsonl` (per run, `llmcoder/rawlog.py`) is an extra file. Result CSV names, columns and row
  order do not change. It holds one JSON line per outcome with status `ok`, `rule_violation`, `parse_error`
  or `api_error`, the raw text, token counts, violations and a timestamp. Rule-violation rows are still
  written to the result CSV, as the paper does. A retried row appends another line, so readers take the last
  line per (`row_id`, temperature). `api_error` lines have an empty raw text; the error text is in
  `errors.jsonl`. Status uses the codebook frozen into the run folder at creation, not the current project
  codebook. Projects without a codebook or without rules never get `rule_violation`.
- Prompt versions (`llmcoder/prompt_versions.py`): run ids depend on the prompt text only, never on the
  version number, so a run id changes only when the prompt text changes. `run --prompt-version K` reproduces
  the old run id. The manifest records `prompt_version` and `prompt_sha256`. History lives in
  `prompts_history/v{n}/`.
- Data panel (`llmcoder/dataflow.py`): printed before every run (CLI and web) after the guards pass. Its first
  line is exactly "Your data goes only to the model providers you choose. We never receive it." It does not
  change any result file. The README setup block sits between `<!-- llmcoder:setup -->` markers.
- `--stratify-length` samples a pilot by length terciles of the sent text. Plain `--sample` output is
  unchanged.

## To fill after the live check

Run (USER ONLY; spends API credits):

    cheaptalk-coder check-models --model claude-sonnet-4-6 gpt-5.4-mini gemini-3-flash-preview claude-haiku-5-5 gpt-6.2-sol gemini-4-neon

| Model | Accepted | Rejected | Catalog change |
|---|---|---|---|
| claude-sonnet-4-6 | | | |
| gpt-5.4-mini | | | |
| gemini-3-flash-preview | | | |
| claude-haiku-5-5 | | | |
| gpt-6.2-sol | | | |
| gemini-4-neon | | | |

Where a rule marked unverified proves wrong, fix `catalog.py` and add a test for each fix.
