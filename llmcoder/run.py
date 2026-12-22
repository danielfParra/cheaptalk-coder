"""Run setup, manifest, online runner, run lock and background process launch.

Run id: `run_fingerprint` (catalog, unchanged) over the generation config, the assembled prompt, the
dataset SHA-256 (as `dataset_json`), message/game/keep columns, and
`run_label = f"{spec.run_label}|{spec.strategy}|structured={spec.structured}"`, so strategy and the
structured flag (with its schema version) change the id. The id is deterministic.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from llmcoder.catalog import GenerationConfig, request_payload, run_fingerprint
from llmcoder.dataset import (Dataset, load_dataset, overlay_sendable, sendable_digest, subset_dataset,
                              write_sendable_file)
from llmcoder.parse import ParseError, parse_answer
from llmcoder.prices import PRICES, price_for, stale_warning, today, usage_cost
from llmcoder.prompt import CODE_ORDER, MANUSCRIPT_ORDER, PromptSections, assemble_prompt, user_message
from llmcoder.providers import Completion, FatalError, Provider, with_retry
from llmcoder.rawlog import append_raw, freeze_codebook, row_status, run_codebook
from llmcoder.results import ResultFile, make_row, replace_with_retry, result_filename

FLUSH_EVERY = 10
ENDPOINTS = {
    "claude": "api.anthropic.com",
    "chatgpt": "api.openai.com",
    "gemini": "generativelanguage.googleapis.com",
}


@dataclass
class RunSpec:
    project_dir: Path
    dataset: Dataset
    sections: PromptSections
    strategy: str
    label_keys: list[str]
    generation: GenerationConfig
    temperatures: list[float | None]
    run_label: str = "run-1"
    batch: bool = False
    structured: bool = False
    workers: int = 8
    cost_cap_usd: float | None = None
    label_aliases: dict[str, str] | None = None
    section_order: str = "code"
    row_ids: list[int] | None = None
    excluded_run: str | None = None
    base_row_ids: list[int] | None = None
    codebook_sha256: str | None = None  # codebook.yaml the run was set up with (None: project has none)
    prompt_version: int | None = None  # which prompt version `sections` came from; record-only, never in the run id


@dataclass
class RunSummary:
    done: int = 0
    failed: dict[tuple, str] = field(default_factory=dict)  # (temperature, row_id) -> message
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0
    capped: bool = False  # the run stopped early because the cost cap was reached

    def bill(self, comp: Completion, model: str, *, batch: bool, on, prices: dict) -> None:
        """Add one billed completion (usable or not) to the token and cost totals."""
        self.input_tokens += comp.input_tokens
        self.cached_tokens += comp.cached_tokens
        self.cache_write_tokens += comp.cache_write_tokens
        self.output_tokens += comp.output_tokens
        self.est_cost_usd += usage_cost(model, comp.input_tokens, comp.cached_tokens, comp.cache_write_tokens,
                                        comp.output_tokens, batch=batch, on=on, prices=prices) or 0.0


class RunLockedError(RuntimeError):
    def __init__(self, path: Path):
        self.path = Path(path)
        super().__init__(f"This run is already in progress (lock file {self.path}). "
                         "Wait for it to finish; the lock is released when that process ends.")


STRUCTURED_SCHEMA_VERSION = 2  # part of structured run ids; raise it when `_structured_schema` changes


def assembled_prompt(spec: RunSpec) -> str:
    if spec.section_order not in ("code", "manuscript"):
        raise ValueError(f"Unknown section_order: {spec.section_order!r} (use 'code' or 'manuscript').")
    order = CODE_ORDER if spec.section_order == "code" else MANUSCRIPT_ORDER
    return assemble_prompt(spec.sections, spec.strategy, order=order)


def run_id(spec: RunSpec) -> str:
    ds = spec.dataset
    label = f"{spec.run_label}|{spec.strategy}|structured={spec.structured}|order={spec.section_order}"
    if spec.structured:  # a run started under another schema must not be resumed with this one
        label += f"|schema={STRUCTURED_SCHEMA_VERSION}"
    if spec.row_ids is not None:
        rhash = hashlib.sha256(json.dumps(sorted(spec.row_ids)).encode("utf-8")).hexdigest()[:12]
        label += f"|rows={rhash}"
    if spec.codebook_sha256:  # a codebook edit is a new run (never resumes the old one); paper ids unchanged
        label += f"|codebook={spec.codebook_sha256[:12]}"
    if ds.sendable:  # masked or row-excluded: never share an id (or results) with the unmasked data
        label += f"|sendable={sendable_digest(ds)[:12]}"
    return run_fingerprint(spec.generation, assembled_prompt(spec), ds.source_sha256, ds.message_col,
                           ds.game_col, ds.keep_cols, label)


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def check_run_id(project_dir: Path, rid: str) -> Path:
    """The run folder for `rid`, only if `rid` is a plain id and the folder exists under project/runs/."""
    if not isinstance(rid, str) or not RUN_ID_PATTERN.fullmatch(rid):
        raise ValueError(f"Invalid run id {str(rid)[:40]!r}: use the id shown in the runs list.")
    runs_dir = (Path(project_dir) / "runs").resolve()
    path = (runs_dir / rid).resolve()
    if path.parent != runs_dir or not path.is_dir():
        raise ValueError(f"Run {rid} not found in {project_dir}.")
    return path


def run_dir(spec: RunSpec) -> Path:
    return Path(spec.project_dir) / "runs" / run_id(spec)


def effective_temperatures(spec: RunSpec) -> list[float | None]:
    if not spec.generation.allows_temperature:
        return [None]
    return list(dict.fromkeys(spec.temperatures))


def write_manifest(spec: RunSpec, directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ds = spec.dataset
    prompt = assembled_prompt(spec)
    provider = spec.generation.spec.provider
    manifest = {
        "generations": [spec.generation.metadata(t) for t in effective_temperatures(spec)],
        "strategy": spec.strategy,
        "run_label": spec.run_label,
        "structured": spec.structured,
        "section_order": spec.section_order,
        "subset": spec.row_ids is not None,
        **({"excluded_run": spec.excluded_run} if spec.excluded_run else {}),
        **({"codebook_sha256": spec.codebook_sha256} if spec.codebook_sha256 else {}),
        **({"prompt_version": spec.prompt_version} if spec.prompt_version is not None else {}),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "dataset_sha256": ds.source_sha256,
        "source_path": str(ds.source_path),
        "data_flow": {
            "provider": provider,
            "endpoint": ENDPOINTS.get(provider, ""),
            "mode": "batch" if spec.batch else "online",
            "columns_sent": [ds.message_col] + ([ds.game_col] if ds.game_col else []),
            "rows": len(ds.rows),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _asks_for_reason(spec: RunSpec) -> bool:
    """True when the prompt asks for a 'reason' key next to the labels (most chain-of-thought prompts do).

    False when a label, or an alias of one, would be read as `reason`: `parse_answer` compares keys on
    letters and underscores only, so the text would overwrite that label."""
    names = [*spec.label_keys, *(spec.label_aliases or {})]
    if any(re.sub(r"[^a-z_]", "", str(n).lower()) == "reason" for n in names):
        return False
    return re.search(r"""['"]reason\b""", assembled_prompt(spec)) is not None


def _structured_schema(spec: RunSpec):
    """JSON schema for `--structured`: one number per label (the paper's codings use 0.5), plus the text
    `reason` when the prompt asks for it. The allowed values are in the prompt, not in the schema."""
    if not spec.structured:
        return None
    properties = {k: {"type": "number"} for k in spec.label_keys}
    if _asks_for_reason(spec):
        properties["reason"] = {"type": "string"}  # last, as in the prompts; kept in raw_responses.jsonl only
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    replace_with_retry(tmp, path, f"The file {path} is locked. Close it in other programs and try again.")


def _load_usage(directory: Path) -> dict:
    p = Path(directory) / "usage.json"
    if not p.exists():
        return {"coded_rows": 0, "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
                "output_tokens": 0, "est_cost_usd": 0.0}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {"coded_rows": 0, "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
                "output_tokens": 0, "est_cost_usd": 0.0}


def _save_usage(directory: Path, prior: dict, summary: RunSummary) -> None:
    data = {
        "coded_rows": int(prior.get("coded_rows", 0)) + summary.done,
        "input_tokens": int(prior.get("input_tokens", 0)) + summary.input_tokens,
        "cached_tokens": int(prior.get("cached_tokens", 0)) + summary.cached_tokens,
        "cache_write_tokens": int(prior.get("cache_write_tokens", 0)) + summary.cache_write_tokens,
        "output_tokens": int(prior.get("output_tokens", 0)) + summary.output_tokens,
        "est_cost_usd": float(prior.get("est_cost_usd", 0.0)) + summary.est_cost_usd,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(Path(directory) / "usage.json", data)


def append_error(directory: Path, row_id: int | None, temperature, message: str, batch: bool = False) -> None:
    with open(Path(directory) / "errors.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"row_id": row_id, "temperature": temperature, "batch": batch, "error": message},
                           ensure_ascii=False) + "\n")


def run_online(spec: RunSpec, provider: Provider, *, directory: Path | None = None,
               progress: Callable[[dict], None] | None = None,
               sleep=time.sleep, rand=random.uniform, on=None) -> RunSummary:
    """Code the missing rows for each temperature. All bookkeeping and file writes happen in this
    (the calling) thread; pool threads only call the provider. `directory` is the run folder (the one
    that holds spec.json); it defaults to `run_dir(spec)`."""
    directory = Path(directory) if directory is not None else run_dir(spec)
    directory.mkdir(parents=True, exist_ok=True)
    prompt = assembled_prompt(spec)
    schema = _structured_schema(spec)
    keep = spec.dataset.keep_cols
    summary = RunSummary()
    prior_usage = _load_usage(directory)
    codebook = run_codebook(directory)
    run_date = on if on is not None else today()
    warnings: list[str] = []
    if stale := stale_warning(run_date):
        warnings.append(stale)
    price = price_for(spec.generation.model, on=run_date, prices=PRICES)
    if price is None:
        warnings.append(f"No price known for model {spec.generation.model}; cost estimate is 0.")
    cap = spec.cost_cap_usd
    if cap is not None and price is None:  # the cap could never trigger: refuse instead of spending freely
        raise ValueError(f"Cannot enforce a cost cap: no price is known for model {spec.generation.model}.")
    workers = max(1, spec.workers)
    total = len(spec.dataset.rows)
    # The first request runs alone so that it writes the provider's prompt cache and the others read it;
    # started together, each worker would pay for its own write. The prompt is the same at every temperature.
    warm = False

    for temperature in effective_temperatures(spec):
        result = ResultFile(directory / result_filename(temperature, batch=False), spec.label_keys, keep)
        already = result.done_ids()
        todo = [r for r in spec.dataset.rows if r.row_id not in already]
        done_here = len(already)
        pending_rows: list[dict] = []

        def report():
            data = {"temperature": temperature, "done": done_here, "total": total,
                    "failed": sum(1 for t, _ in summary.failed if t == temperature),  # this temperature only
                    "est_cost_usd": summary.est_cost_usd, "capped": summary.capped}
            if warnings:
                data["warnings"] = warnings
            _write_json(directory / "progress.json", data)
            _save_usage(directory, prior_usage, summary)
            if progress:
                progress(data)

        def flush():
            if pending_rows:
                result.append(pending_rows)
                pending_rows.clear()
            report()

        def call(row):
            params = request_payload(spec.generation, prompt, user_message(row.message, row.game),
                                     temperature if spec.generation.allows_temperature else None,
                                     structured_schema=schema)
            return with_retry(lambda: provider.complete(params), sleep=sleep, rand=rand)

        def log_error(row_id: int, message: str):
            summary.failed[(temperature, row_id)] = message
            append_error(directory, row_id, temperature, message)

        iterator = iter(todo)
        inflight: dict[Future, object] = {}
        successes = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    while len(inflight) < (workers if warm else 1) and not summary.capped:
                        row = next(iterator, None)
                        if row is None:
                            break
                        if cap is not None and summary.est_cost_usd >= cap:
                            summary.capped = True
                            break
                        inflight[pool.submit(call, row)] = row
                    if not inflight:
                        break
                    finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    warm = True  # also after a failure: an error must not serialize the run
                    for fut in finished:
                        row = inflight.pop(fut)
                        try:
                            comp = fut.result()
                        except FatalError as e:
                            if e.usage:  # no usable answer, but billed: it counts towards the cap
                                summary.bill(e.usage, spec.generation.model, batch=False, on=run_date,
                                             prices=PRICES)
                            log_error(row.row_id, str(e)[:300])
                            append_raw(directory, row_id=row.row_id, temperature=temperature, batch=False,
                                       status="api_error", raw="",
                                       input_tokens=e.usage.input_tokens if e.usage else 0,
                                       output_tokens=e.usage.output_tokens if e.usage else 0, violations=[])
                            continue
                        summary.bill(comp, spec.generation.model, batch=False, on=run_date, prices=PRICES)
                        try:
                            labels = parse_answer(comp.text, spec.label_keys, spec.label_aliases)
                        except ParseError as e:
                            log_error(row.row_id, e.snippet)
                            append_raw(directory, row_id=row.row_id, temperature=temperature, batch=False,
                                       status="parse_error", raw=comp.text, input_tokens=comp.input_tokens,
                                       output_tokens=comp.output_tokens, violations=[])
                            continue
                        status, violations = row_status(labels, codebook, None)
                        append_raw(directory, row_id=row.row_id, temperature=temperature, batch=False,
                                   status=status, raw=comp.text, input_tokens=comp.input_tokens,
                                   output_tokens=comp.output_tokens, violations=violations)
                        pending_rows.append(make_row(labels, row, keep))
                        summary.done += 1
                        done_here += 1
                        successes += 1
                        if successes % FLUSH_EVERY == 0:
                            flush()
        finally:
            flush()
        if summary.capped:
            break
    return summary


_LOCK_OFFSET = 1 << 20  # Windows locks are mandatory: lock a byte far past the PID text so it stays readable


def _lock_fd(fd: int) -> None:
    """Take an exclusive, non-blocking OS lock on the open file; raises OSError if another handle holds it."""
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def acquire_lock(directory: Path):
    """Hold an OS lock on `run.lock` for the whole `with` block. The lock dies with the handle or the
    process, so a crashed run never leaves a stale lock. The PID written inside is for display only.
    The file itself is left in place on exit (deleting it would reopen a race)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.lock"
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)  # no O_TRUNC
    except OSError:
        raise RunLockedError(path) from None
    try:
        try:
            _lock_fd(fd)
        except OSError:
            raise RunLockedError(path) from None
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        try:
            yield path
        finally:
            try:
                _unlock_fd(fd)
            except OSError:
                pass
    finally:
        os.close(fd)


def is_run_locked(directory: Path) -> bool:
    """True when another process currently holds an OS lock on `run.lock`."""
    lock = Path(directory) / "run.lock"
    if not lock.exists():
        return False
    try:
        fd = os.open(lock, os.O_RDWR | getattr(os, "O_BINARY", 0))
    except OSError:
        return True
    try:
        _lock_fd(fd)
        _unlock_fd(fd)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def save_spec(spec: RunSpec, path: Path) -> None:
    ds = spec.dataset
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset_ref = {"source_path": str(ds.source_path), "message_col": ds.message_col,
                   "game_col": ds.game_col, "keep_cols": ds.keep_cols, "source_sha256": ds.source_sha256}
    if ds.sendable:  # freeze exactly what was gated (masked text, excluded rows gone) next to the spec
        frozen = write_sendable_file(ds, path.parent / SENDABLE_FILE)
        dataset_ref["sendable"] = {"file": SENDABLE_FILE,
                                   "sha256": hashlib.sha256(frozen.read_bytes()).hexdigest()}
    data = {
        "project_dir": str(spec.project_dir),
        "dataset": dataset_ref,
        "sections": asdict(spec.sections),
        "strategy": spec.strategy,
        "label_keys": spec.label_keys,
        "generation": asdict(spec.generation),
        "temperatures": spec.temperatures,
        "run_label": spec.run_label,
        "batch": spec.batch,
        "structured": spec.structured,
        "workers": spec.workers,
        "cost_cap_usd": spec.cost_cap_usd,
        "label_aliases": spec.label_aliases,
        "section_order": spec.section_order,
        "row_ids": sorted(spec.row_ids) if spec.row_ids is not None else None,
        "excluded_run": spec.excluded_run,
        "base_row_ids": sorted(spec.base_row_ids) if spec.base_row_ids is not None else None,
        "codebook_sha256": spec.codebook_sha256,
        "prompt_version": spec.prompt_version,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    freeze_codebook(spec.project_dir, path.parent)  # the run is pinned to this codebook (§5.2)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


SENDABLE_FILE = "sendable.csv"


def _project_gates_rows(project_dir: Path) -> bool:
    cfg_path = Path(project_dir) / "project.yaml"
    if not cfg_path.is_file():
        return False
    import yaml
    pii = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("pii") or {}
    return bool(pii.get("masked") or pii.get("excluded_rows"))


def load_spec(path: Path) -> RunSpec:
    """Read spec.json. `project_dir` comes from where the file lives (project/runs/<id>/spec.json), not
    from the stored absolute path, so a moved project folder keeps working."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    project_dir = Path(d["project_dir"])
    resolved = Path(path).resolve()
    if resolved.parent.parent.name == "runs":
        project_dir = resolved.parent.parent.parent
    ref = d["dataset"]
    ds = load_dataset(Path(ref["source_path"]), ref["message_col"], ref["game_col"], ref["keep_cols"])
    if ds.source_sha256 != ref["source_sha256"]:
        raise ValueError(f"The dataset {ref['source_path']} changed since this run was set up "
                         "(SHA-256 differs). Start a new run for the new data.")
    frozen_ref = ref.get("sendable")
    if frozen_ref:  # load exactly what was gated, never the original text
        frozen = resolved.parent / str(frozen_ref["file"])
        if not frozen.is_file():
            raise ValueError(f"The frozen sendable data {frozen} is missing. Nothing was sent; "
                             "set up the run again.")
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != frozen_ref["sha256"]:
            raise ValueError(f"The frozen sendable data {frozen} changed since this run was set up "
                             "(SHA-256 differs). Nothing was sent; set up the run again.")
        ds = overlay_sendable(ds, frozen)
    elif _project_gates_rows(project_dir):
        raise ValueError("This project masks or excludes rows, but this run's spec does not point at the "
                         "gated data (it predates the freeze). Nothing was sent; set up a new run.")
    row_ids = d.get("row_ids")
    if row_ids is not None:
        row_ids = sorted(int(i) for i in row_ids)
        ds = subset_dataset(ds, row_ids)
    return RunSpec(
        project_dir=project_dir, dataset=ds, sections=PromptSections(**d["sections"]),
        strategy=d["strategy"], label_keys=d["label_keys"], generation=GenerationConfig(**d["generation"]),
        temperatures=d["temperatures"], run_label=d["run_label"], batch=d["batch"],
        structured=d["structured"], workers=d["workers"], cost_cap_usd=d["cost_cap_usd"],
        label_aliases=d.get("label_aliases"), section_order=d.get("section_order", "code"),
        row_ids=row_ids, excluded_run=d.get("excluded_run"), base_row_ids=d.get("base_row_ids"),
        codebook_sha256=d.get("codebook_sha256"), prompt_version=d.get("prompt_version"))


def start_background(spec_path: Path, env: dict[str, str]) -> int:
    """Launch the worker detached. The API key travels only in `env` (the child's environment)."""
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL, "env": {**os.environ, **env}}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-m", "llmcoder.worker", str(spec_path)], **kwargs)
    return proc.pid
