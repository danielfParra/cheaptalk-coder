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
- `llm_irr.load_temp_files` (copied into the test references) reads the files that `llmcoder export` writes in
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
   resumed run codes it again. `llmcoder export` appends an `error` row only for rows that still fail, so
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
- Re-runs for the paper use `llmcoder export --paper`: the keep columns are left out, so each file has exactly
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
- Cost cap: online runs stop at `--cap`. Batch runs also take `--cap`, as a pre-submit check: the estimate for
  every row still to be sent, at every temperature and in every run of the command (`--runs N`, summed), at
  50% of the standard rate, must not exceed the cap, or nothing is submitted. It is a conservative estimate
  (1 input token per 2 characters, every row billed at the full output-token limit; Gemini thinking counts
  inside that limit and `PRICES` has no long-prompt tiers), so it leans high. A model with no known price is refused with `--cap`.
- `llmcoder collect` goes on past a batch that fails (`BatchCollectError`, not ready), prints one `FAILED` /
  `NOT READY` line per problem (run id, batch id, reason) on stderr. It exits 1 if any batch really failed
  (collect error, missing key, network), 2 if the only problem is batches still running, 0 otherwise. A stuck batch is dropped with
  `llmcoder collect PROJECT --abandon BATCH_ID --yes`: the batch file is kept, marked `abandoned` (shown by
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

## To fill after the live check

Run (USER ONLY; spends API credits):

    llmcoder check-models --model claude-sonnet-4-6 gpt-5.4-mini gemini-3-flash-preview claude-haiku-5-5 gpt-6.2-sol gemini-4-neon

| Model | Accepted | Rejected | Catalog change |
|---|---|---|---|
| claude-sonnet-4-6 | | | |
| gpt-5.4-mini | | | |
| gemini-3-flash-preview | | | |
| claude-haiku-5-5 | | | |
| gpt-6.2-sol | | | |
| gemini-4-neon | | | |

Where a rule marked unverified proves wrong, fix `catalog.py` and add a test for each fix.
