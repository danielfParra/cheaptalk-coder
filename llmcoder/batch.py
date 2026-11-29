"""Batch submit / status / collect for Claude, OpenAI and Gemini.

`client` is the raw SDK client (`providers.sdk_client`): `anthropic.Anthropic`, `openai.OpenAI` or
`google.genai.Client`. Each submitted batch is tracked in `run_dir/batches/<safe_batch_id>.json`
(the real id is stored inside; Gemini ids contain "/"). Request params are built by the same
`request_payload` as the online runner, with `batch=True`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from llmcoder.catalog import GenerationConfig, request_payload
from llmcoder.parse import ParseError, parse_answer
from llmcoder.prices import (BATCH_DISCOUNT, LONG_PROMPT, PRICES, cost_notes, price_for, stale_warning,
                             today, token_cost, usage_cost)
from llmcoder.prompt import user_message
from llmcoder.providers import (Completion, FatalError, check_gemini_finish, claude_completion,
                                gemini_completion, _need_text)
from llmcoder.rawlog import append_raw, row_status, run_codebook
from llmcoder.results import ResultFile, make_row, result_filename
from llmcoder.run import (RunSpec, RunSummary, _load_usage, _save_usage, _structured_schema, _write_json,
                          append_error, assembled_prompt, effective_temperatures, is_run_locked, run_dir)

GEMINI_INLINE_MAX_BYTES = 20 * 1024 * 1024  # inline requests must stay under 20 MB, else upload a file

_PENDING_GEMINI = {"JOB_STATE_UNSPECIFIED", "JOB_STATE_QUEUED", "JOB_STATE_PENDING", "JOB_STATE_RUNNING",
                   "JOB_STATE_CANCELLING", "JOB_STATE_PAUSED", "JOB_STATE_UPDATING"}


class BatchPendingError(RuntimeError):
    def __init__(self, temperature, batch_id: str):
        self.batch_id = batch_id
        super().__init__(f"A batch for temperature {temperature} is still pending or not yet collected "
                         f"({batch_id}). Run collect for it first (or wait for it to end), otherwise "
                         "every row would be sent and billed twice.")


class BatchNotReadyError(RuntimeError):
    pass


class BatchCollectError(RuntimeError):
    """Results cannot be attributed to rows safely; nothing was written."""


def temp_to_id_token(temp) -> str:
    """Safe token for custom_id (only [a-zA-Z0-9_-]); same formula as Code/text_llms_new.py."""
    if temp is None:
        return "default"
    return str(temp).replace(".", "p").replace("-", "m")


def _safe_name(batch_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", batch_id)


def _batches_dir(directory: Path) -> Path:
    return Path(directory) / "batches"


def _meta_path(directory: Path, batch_id: str) -> Path:
    digest = hashlib.sha256(batch_id.encode("utf-8")).hexdigest()[:8]
    return _batches_dir(directory) / f"{_safe_name(batch_id)}-{digest}.json"


def _load_meta(directory: Path, batch_id: str) -> dict:
    path = _meta_path(directory, batch_id)
    if not path.exists():
        raise FileNotFoundError(f"No batch file for {batch_id} in {_batches_dir(directory)}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_meta(directory: Path, meta: dict) -> None:
    _batches_dir(directory).mkdir(parents=True, exist_ok=True)
    path = _meta_path(directory, meta["batch_id"])
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("batch_id") != meta["batch_id"]:
        raise RuntimeError(f"Batch file {path} belongs to a different batch id; refusing to overwrite it.")
    _write_json(path, meta)


def abandon_batch(directory: Path, batch_id: str) -> dict:
    """Mark a batch as abandoned (local bookkeeping only: no provider call, the meta file is kept)."""
    meta = _load_meta(directory, batch_id)
    if meta.get("status") == "collected":
        raise ValueError(f"Batch {batch_id} is already collected; there is nothing to abandon.")
    meta["status"] = "abandoned"
    meta["abandoned_utc"] = datetime.now(timezone.utc).isoformat()
    _save_meta(directory, meta)
    return meta


@dataclass
class BatchEstimate:
    estimated_usd: float
    max_usd: float
    expected_output_tokens: int
    output_source: str
    max_tokens: int
    rows: int
    long_prompt_tier: bool = False
    notes: list[str] = field(default_factory=list)


def _is_finished_run(d: Path, spec_data: dict) -> bool:
    if spec_data.get("batch"):
        bdir = d / "batches"
        if not bdir.is_dir():
            return False
        metas = [json.loads(p.read_text(encoding="utf-8")) for p in bdir.glob("*.json")]
        return bool(metas) and any(m.get("status") == "collected" for m in metas) and not any(
            m.get("status") in ("pending", "ended") for m in metas)
    prog_path = d / "progress.json"
    if not prog_path.exists() or is_run_locked(d):
        return False
    prog = json.loads(prog_path.read_text(encoding="utf-8"))
    total = int(prog.get("total", 0) or 0)
    return (not prog.get("capped") and total > 0
            and int(prog.get("done", 0) or 0) + int(prog.get("failed", 0) or 0) >= total)


def measured_output_tokens(project_dir: Path, generation: GenerationConfig, strategy: str | None = None,
                           structured: bool | None = None) -> tuple[int, str] | None:
    """Mean output tokens/row from the most recent finished matching run with >= 20 coded rows.

    A run matches on model, effort, thinking and max_tokens, and (when given) strategy and structured: a
    zero-shot pilot says little about chain-of-thought output."""
    runs_dir = Path(project_dir) / "runs"
    if not runs_dir.is_dir():
        return None
    matches: list[tuple[str, float, Path, dict]] = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        sp, up = d / "spec.json", d / "usage.json"
        if not sp.exists() or not up.exists():
            continue
        try:
            spec_data = json.loads(sp.read_text(encoding="utf-8"))
            usage = json.loads(up.read_text(encoding="utf-8"))
        except ValueError:
            continue
        gen = spec_data.get("generation") or {}
        if (gen.get("model") != generation.model or gen.get("effort") != generation.effort
                or gen.get("thinking") != generation.thinking or gen.get("max_tokens") != generation.max_tokens):
            continue
        if strategy is not None and spec_data.get("strategy") != strategy:
            continue
        if structured is not None and bool(spec_data.get("structured")) != bool(structured):
            continue
        coded = int(usage.get("coded_rows", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        if coded < 20 or out_tok <= 0 or not _is_finished_run(d, spec_data):
            continue
        matches.append((str(usage.get("updated_utc") or ""), up.stat().st_mtime, d, usage))
    if not matches:
        return None
    matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, best_dir, best_usage = matches[0]
    coded = int(best_usage["coded_rows"])
    mean_out = max(1, math.ceil(int(best_usage["output_tokens"]) / coded))
    return mean_out, f"run {best_dir.name} ({coded} rows)"


def estimate_batch(spec: RunSpec, directory: Path | None = None, *,
                   expected_output_tokens: int | None = None, on=None, batch: bool = True) -> BatchEstimate:
    """Uncached pre-submit cost estimate and worst-case maximum at `max_tokens`.

    `batch=True` (default) prices at the batch rate and skips rows done in the batch result file;
    `batch=False` prices an online run at the full rate and skips rows done in the online result file."""
    if expected_output_tokens is not None and (type(expected_output_tokens) is not int or expected_output_tokens < 1):
        raise ValueError("--expected-output-tokens must be a positive integer.")
    est_date = on if on is not None else today()
    if price_for(spec.generation.model, on=est_date, prices=PRICES) is None:
        raise ValueError(f"No price is known for model {spec.generation.model}.")
    if expected_output_tokens is not None:
        exp_out, source = expected_output_tokens, "--expected-output-tokens"
    elif (measured := measured_output_tokens(spec.project_dir, spec.generation, spec.strategy,
                                         spec.structured)) is not None:
        exp_out, source = measured
    else:
        exp_out, source = spec.generation.max_tokens, "max_tokens"

    directory = Path(directory) if directory is not None else run_dir(spec)
    prompt_chars = len(assembled_prompt(spec))
    est_sum, max_sum, row_count = 0.0, 0.0, 0
    long_prompt_tier = False
    lp_spec = LONG_PROMPT.get(spec.generation.model)
    for temperature in effective_temperatures(spec):
        done = ResultFile(directory / result_filename(temperature, batch=batch), spec.label_keys,
                          spec.dataset.keep_cols).done_ids()
        for row in spec.dataset.rows:
            if row.row_id in done:
                continue
            est_in = math.ceil((prompt_chars + len(user_message(row.message, row.game))) / 2)
            row_price = price_for(spec.generation.model, on=est_date, input_tokens=est_in, prices=PRICES)
            if lp_spec and est_in > lp_spec[0]:
                long_prompt_tier = True
            est_sum += token_cost(row_price, est_in, exp_out)
            max_sum += token_cost(row_price, est_in, spec.generation.max_tokens)
            row_count += 1

    notes: list[str] = []
    if long_prompt_tier and lp_spec:
        notes.append(f"long-prompt tier applied (> {lp_spec[0]:,} input tokens)")
    notes.extend(cost_notes(spec.generation.model, batch=batch))
    discount = BATCH_DISCOUNT if batch else 1.0
    return BatchEstimate(
        estimated_usd=discount * est_sum,
        max_usd=discount * max_sum,
        expected_output_tokens=exp_out,
        output_source=source,
        max_tokens=spec.generation.max_tokens,
        rows=row_count,
        long_prompt_tier=long_prompt_tier,
        notes=notes,
    )


def estimate_batch_cost(spec: RunSpec, directory: Path | None = None, *,
                        expected_output_tokens: int | None = None, on=None) -> float:
    """Expected USD cost of submitting `spec` as batches (uncached, at BATCH_DISCOUNT)."""
    return estimate_batch(spec, directory, expected_output_tokens=expected_output_tokens, on=on).estimated_usd


def _same_temperature(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and a == b)


# ---------------------------------------------------------------- submit
def submit_batch(spec: RunSpec, temperature, client, directory: Path | None = None) -> str:
    directory = Path(directory) if directory is not None else run_dir(spec)
    directory.mkdir(parents=True, exist_ok=True)
    temperature = temperature if spec.generation.allows_temperature else None
    for path in _batches_dir(directory).glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("status") in ("pending", "ended") and _same_temperature(meta.get("temperature"), temperature):
            raise BatchPendingError(temperature, meta["batch_id"])

    done = ResultFile(directory / result_filename(temperature, batch=True), spec.label_keys,
                      spec.dataset.keep_cols).done_ids()
    rows = [r for r in spec.dataset.rows if r.row_id not in done]
    if not rows:
        raise ValueError("Nothing to submit: every row already has a result for this temperature.")
    token = temp_to_id_token(temperature)
    prompt, schema = assembled_prompt(spec), _structured_schema(spec)
    provider = spec.generation.spec.provider
    rowmap: dict[str, int] = {}
    requests: list[tuple[str, dict]] = []
    for row in rows:
        custom_id = f"t{token}_r{row.row_id}"
        rowmap[custom_id] = row.row_id
        requests.append((custom_id, request_payload(spec.generation, prompt, user_message(row.message, row.game),
                                                    temperature, batch=True, structured_schema=schema)))

    mode = "file"
    if provider == "claude":
        batch_id = client.messages.batches.create(
            requests=[{"custom_id": cid, "params": params} for cid, params in requests]).id
    elif provider == "chatgpt":
        path = directory / f"batch_input_temp{token}.jsonl"
        path.write_text("".join(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                                            "body": params}, ensure_ascii=False) + "\n"
                                for cid, params in requests), encoding="utf-8")
        with open(path, "rb") as fh:
            input_file = client.files.create(file=fh, purpose="batch")
        batch_id = client.batches.create(input_file_id=input_file.id, endpoint="/v1/chat/completions",
                                         completion_window="24h").id
    elif provider == "gemini":
        # The model is passed separately; the rest of the payload is the request.
        # `metadata.key` comes back on each inline response, so results are matched by key, not position.
        inline = [{**{k: v for k, v in params.items() if k != "model"}, "metadata": {"key": cid}}
                  for cid, params in requests]
        if len(json.dumps(inline).encode("utf-8")) < GEMINI_INLINE_MAX_BYTES:
            mode = "inline"
            batch_id = client.batches.create(model=spec.generation.model, src=inline,
                                             config={"display_name": f"cheaptalk-coder-{token}"}).name
        else:
            path = directory / f"batch_input_temp{token}.jsonl"
            path.write_text("".join(
                json.dumps({"key": cid, "request": _gemini_file_request(req)}, ensure_ascii=False) + "\n"
                for (cid, _), req in zip(requests, inline)), encoding="utf-8")
            uploaded = client.files.upload(file=str(path),
                                           config={"display_name": path.name, "mime_type": "jsonl"})
            batch_id = client.batches.create(model=spec.generation.model, src=uploaded.name,
                                             config={"display_name": f"cheaptalk-coder-{token}"}).name
    else:
        raise ValueError(f"Unknown provider: {provider}")

    try:
        _save_meta(directory, {"batch_id": batch_id, "provider": provider, "temperature": temperature,
                               "rowmap": rowmap, "mode": mode, "status": "pending",
                               "submitted_utc": datetime.now(timezone.utc).isoformat()})
    except Exception:
        # The provider already accepted (and will bill) this batch: never lose its id.
        print(f"WARNING: batch {batch_id} was submitted but could not be recorded in {directory}. "
              "Keep this id to collect it.", file=sys.stderr)
        try:
            _batches_dir(directory).mkdir(parents=True, exist_ok=True)
            (_batches_dir(directory) / f"UNSAVED_{_safe_name(batch_id)}.txt").write_text(
                f"{batch_id}\n", encoding="utf-8")
        except OSError:
            pass
        raise
    return batch_id


def _gemini_file_request(req: dict) -> dict:  # `metadata` is not part of a file line (it has a "key")
    """REST shape of a request line for the Gemini batch input file."""
    return {"contents": [{"role": "user", "parts": [{"text": req["contents"]}]}],
            "generation_config": req["config"]}


# ---------------------------------------------------------------- status
def _poll(meta: dict, client):
    """Return (normalized status, raw SDK batch object)."""
    provider, batch_id = meta["provider"], meta["batch_id"]
    if provider == "claude":
        raw = client.messages.batches.retrieve(batch_id)
        return ("ended" if raw.processing_status == "ended" else "pending"), raw
    if provider == "chatgpt":
        raw = client.batches.retrieve(batch_id)
        s = raw.status
        if s == "completed":
            return "ended", raw
        if s == "expired":
            return "expired", raw
        if s in ("failed", "cancelled"):
            return "failed", raw
        return "pending", raw
    raw = client.batches.get(name=batch_id)
    state = getattr(raw.state, "name", str(raw.state))
    if state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
        return "ended", raw
    if state == "JOB_STATE_EXPIRED":
        return "expired", raw
    if state in _PENDING_GEMINI:
        return "pending", raw
    return "failed", raw


def batch_status(directory, batch_id: str, client) -> str:
    meta = _load_meta(directory, batch_id)
    if meta["status"] == "abandoned":
        return "abandoned"  # local decision: never asks the provider
    status, _ = _poll(meta, client)
    if meta["status"] != "collected":  # a collected batch stays collected
        meta["status"] = status
        _save_meta(directory, meta)
    return status


# ---------------------------------------------------------------- collect
def _openai_body_completion(body: dict) -> Completion:
    """Same extraction as v1.0.1 `get_openai_response_text`, plus usage, on a JSON response body."""
    choices = body.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        reason = choices[0].get("finish_reason") if choices else "none"
        raise FatalError(f"No complete answer (finish_reason={reason}). "
                         "Check the output token limit or provider refusal.")
    content = (choices[0].get("message") or {}).get("content", "")
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    usage = body.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return Completion(_need_text(str(content) if content else ""), usage.get("prompt_tokens") or 0, cached,
                      usage.get("completion_tokens") or 0, "stop", body.get("model") or "")


def _gemini_dict_completion(resp: dict) -> Completion:
    """A response line of a Gemini batch output file (REST JSON, camelCase)."""
    cands = resp.get("candidates") or []
    finish = str(cands[0].get("finishReason", "")) if cands else ""
    check_gemini_finish(finish, (resp.get("promptFeedback") or {}).get("blockReason"))
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    u = resp.get("usageMetadata") or {}
    out = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
    return Completion(_need_text(text), u.get("promptTokenCount") or 0, u.get("cachedContentTokenCount") or 0,
                      out, finish, resp.get("modelVersion") or "")


def _file_text(file_response) -> str:
    """Same as v1.0.1 `get_openai_file_text`."""
    text_attr = getattr(file_response, "text", None)
    if callable(text_attr):
        return text_attr()
    if isinstance(text_attr, str):
        return text_attr
    if hasattr(file_response, "read"):
        data = file_response.read()
        return data.decode("utf-8") if isinstance(data, bytes) else str(data)
    if isinstance(file_response, bytes):
        return file_response.decode("utf-8")
    return str(file_response)


def _claude_results(client, meta, raw):
    for item in client.messages.batches.results(meta["batch_id"]):
        res = item.result
        if res.type == "succeeded":
            yield item.custom_id, (lambda m=res.message: claude_completion(m))
        else:
            yield item.custom_id, f"Batch result was {res.type}."


def _openai_results(client, meta, raw):
    for fid in (raw.output_file_id, getattr(raw, "error_file_id", None)):
        if not fid:
            continue
        for line in _file_text(client.files.content(fid)).splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            response = item.get("response") or {}
            if item.get("error") or response.get("status_code") != 200:
                detail = item.get("error") or (response.get("body") or {}).get("error") or {}
                msg = detail.get("code") or detail.get("type") if isinstance(detail, dict) else str(detail)
                yield item.get("custom_id"), f"Request failed (HTTP {response.get('status_code')}, {msg})."
            else:
                yield item.get("custom_id"), (lambda b=response.get("body") or {}: _openai_body_completion(b))


def _gemini_results(client, meta, raw):
    dest = raw.dest
    if meta.get("mode") == "inline":
        items = list(getattr(dest, "inlined_responses", None) or [])
        # All validation happens before the first yield, so a refusal leaves no partial writes.
        ended = getattr(raw.state, "name", str(raw.state)) in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED")
        if not items:
            if ended:
                raise BatchCollectError(
                    f"Gemini reported batch {meta['batch_id']} as finished but returned no inline results. "
                    "Nothing was written; the batch is not marked collected.")
            return  # failed or expired job: collect_batch reports every row as missing
        keys = [(getattr(it, "metadata", None) or {}).get("key") for it in items]
        if any(keys):
            if not all(keys):
                raise BatchCollectError(
                    f"Gemini returned keys for only some of its {len(items)} inline results, so the rest "
                    "cannot be matched to rows. Nothing was written; the batch is not marked collected.")
            ids = keys
        elif len(items) == len(meta["rowmap"]):
            ids = list(meta["rowmap"])  # no keys at all: request order, only when the counts match
        else:
            raise BatchCollectError(
                f"Gemini returned {len(items)} inline results for {len(meta['rowmap'])} requests and no keys, "
                "so they cannot be matched to rows. Nothing was written; the batch is not marked collected.")
        for custom_id, item in zip(ids, items):
            if getattr(item, "error", None) or item.response is None:
                yield custom_id, f"Request failed ({getattr(item.error, 'message', 'no response')})."
            else:
                yield custom_id, (lambda r=item.response: gemini_completion(r))
    elif getattr(dest, "file_name", None):
        for line in _file_text(client.files.download(file=dest.file_name)).splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("error") or not item.get("response"):
                yield item.get("key"), f"Request failed ({(item.get('error') or {}).get('message', 'no response')})."
            else:
                yield item.get("key"), (lambda r=item["response"]: _gemini_dict_completion(r))


_RESULTS = {"claude": _claude_results, "chatgpt": _openai_results, "gemini": _gemini_results}


def collect_batch(spec: RunSpec, batch_id: str, client, directory: Path | None = None) -> RunSummary:
    directory = Path(directory) if directory is not None else run_dir(spec)
    meta = _load_meta(directory, batch_id)
    if meta["status"] == "collected":
        return RunSummary()  # collecting twice adds nothing: no tokens, cost or error lines
    if meta["status"] == "abandoned":
        return RunSummary()  # skipped on purpose: no provider call, nothing written
    status, raw = _poll(meta, client)
    meta["status"] = status
    _save_meta(directory, meta)
    if status == "pending":
        raise BatchNotReadyError(f"Batch {batch_id} is still running. Try again later.")

    temperature, rowmap = meta["temperature"], meta["rowmap"]
    keep = spec.dataset.keep_cols
    by_id = {r.row_id: r for r in spec.dataset.rows}
    result = ResultFile(directory / result_filename(temperature, batch=True), spec.label_keys, keep)
    already = result.done_ids()
    submit_on = meta.get("submitted_utc") or today()
    prior_usage = _load_usage(directory)
    codebook = run_codebook(directory)
    summary = RunSummary()
    new_rows: list[dict] = []
    seen: set[int] = set()

    def fail(row_id, message):
        if row_id is not None:
            summary.failed[(temperature, row_id)] = message
        append_error(directory, row_id, temperature, message, batch=True)

    def raw_line(row_id, status, raw="", comp=None, violations=()):
        append_raw(directory, row_id=row_id, temperature=temperature, batch=True, status=status, raw=raw,
                   input_tokens=comp.input_tokens if comp else 0,
                   output_tokens=comp.output_tokens if comp else 0, violations=list(violations))

    has_output = getattr(raw, "output_file_id", None) or getattr(raw, "error_file_id", None)
    if status != "failed" or has_output or meta["provider"] != "chatgpt":
        for custom_id, outcome in _RESULTS[meta["provider"]](client, meta, raw):
            row_id = rowmap.get(custom_id)
            if row_id is None or row_id not in by_id:
                fail(None, f"Result for unknown custom_id {custom_id!r} ignored.")
                continue
            if row_id in already or row_id in seen:
                continue  # collected before (idempotent) or duplicate line
            seen.add(row_id)
            if isinstance(outcome, str):
                fail(row_id, outcome)
                raw_line(row_id, "api_error")
                continue
            try:
                comp = outcome()
            except FatalError as e:
                fail(row_id, str(e)[:300])
                raw_line(row_id, "api_error")
                continue
            summary.input_tokens += comp.input_tokens
            summary.cached_tokens += comp.cached_tokens
            summary.cache_write_tokens += comp.cache_write_tokens
            summary.output_tokens += comp.output_tokens
            cost = usage_cost(spec.generation.model, comp.input_tokens, comp.cached_tokens,
                              comp.cache_write_tokens, comp.output_tokens, batch=True,
                              on=submit_on, prices=PRICES)
            if cost is not None:
                summary.est_cost_usd += cost
            try:
                labels = parse_answer(comp.text, spec.label_keys, spec.label_aliases)
            except ParseError as e:
                fail(row_id, e.snippet)
                raw_line(row_id, "parse_error", comp.text, comp)
                continue
            row_stat, violations = row_status(labels, codebook, None)
            raw_line(row_id, row_stat, comp.text, comp, violations)
            new_rows.append(make_row(labels, by_id[row_id], keep))
            summary.done += 1
    # Rows the provider returned nothing for (expired/failed batch, dropped lines).
    for row_id in rowmap.values():
        if row_id not in already and row_id not in seen and row_id in by_id:
            fail(row_id, f"No result returned by the provider batch (status {status}).")
            raw_line(row_id, "api_error")

    if new_rows:
        result.append(new_rows)
    total = len(spec.dataset.rows)
    _write_json(directory / "progress.json", {
        "temperature": temperature, "done": len(already) + summary.done, "total": total,
        "failed": len(summary.failed), "est_cost_usd": summary.est_cost_usd})
    _save_usage(directory, prior_usage, summary)
    meta["status"] = "collected"
    _save_meta(directory, meta)
    return summary
