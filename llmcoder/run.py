"""Run setup, manifest, online runner, run lock and background process launch.

Run id: `run_fingerprint` (catalog, unchanged) over the generation config, the assembled prompt, the
dataset SHA-256 (as `dataset_json`), message/game/keep columns, and
`run_label = f"{spec.run_label}|{spec.strategy}|structured={spec.structured}"`, so strategy and the
structured flag change the id. The id is deterministic.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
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
from llmcoder.dataset import Dataset, load_dataset
from llmcoder.parse import ParseError, parse_answer
from llmcoder.prices import PRICES
from llmcoder.prompt import CODE_ORDER, MANUSCRIPT_ORDER, PromptSections, assemble_prompt, user_message
from llmcoder.providers import FatalError, Provider, with_retry
from llmcoder.results import ResultFile, make_row, result_filename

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


@dataclass
class RunSummary:
    done: int = 0
    failed: dict[int, str] = field(default_factory=dict)
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0


class RunLockedError(RuntimeError):
    def __init__(self, path: Path):
        self.path = Path(path)
        super().__init__(f"This run is already in progress (lock file {self.path}). "
                         "Wait for it to finish, or delete the lock file if that process is gone.")


def assembled_prompt(spec: RunSpec) -> str:
    if spec.section_order not in ("code", "manuscript"):
        raise ValueError(f"Unknown section_order: {spec.section_order!r} (use 'code' or 'manuscript').")
    order = CODE_ORDER if spec.section_order == "code" else MANUSCRIPT_ORDER
    return assemble_prompt(spec.sections, spec.strategy, order=order)


def run_id(spec: RunSpec) -> str:
    ds = spec.dataset
    return run_fingerprint(spec.generation, assembled_prompt(spec), ds.source_sha256, ds.message_col,
                           ds.game_col, ds.keep_cols,
                           f"{spec.run_label}|{spec.strategy}|structured={spec.structured}|order={spec.section_order}")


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


def _structured_schema(spec: RunSpec):
    if not spec.structured:
        return None
    keys = list(spec.label_keys)
    return {"type": "object", "properties": {k: {"type": "integer"} for k in keys},
            "required": keys, "additionalProperties": False}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def append_error(directory: Path, row_id: int | None, temperature, message: str) -> None:
    with open(Path(directory) / "errors.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"row_id": row_id, "temperature": temperature, "error": message},
                           ensure_ascii=False) + "\n")


def run_online(spec: RunSpec, provider: Provider, *, progress: Callable[[dict], None] | None = None,
               sleep=time.sleep, rand=random.uniform) -> RunSummary:
    """Code the missing rows for each temperature. All bookkeeping and file writes happen in this
    (the calling) thread; pool threads only call the provider."""
    directory = run_dir(spec)
    directory.mkdir(parents=True, exist_ok=True)
    prompt = assembled_prompt(spec)
    schema = _structured_schema(spec)
    keep = spec.dataset.keep_cols
    summary = RunSummary()
    warnings: list[str] = []
    price = PRICES.get(spec.generation.model)
    if price is None:
        warnings.append(f"No price known for model {spec.generation.model}; cost estimate is 0.")
    cap = spec.cost_cap_usd
    capped = False
    workers = max(1, spec.workers)
    total = len(spec.dataset.rows)

    for temperature in effective_temperatures(spec):
        result = ResultFile(directory / result_filename(temperature, batch=False), spec.label_keys, keep)
        already = result.done_ids()
        todo = [r for r in spec.dataset.rows if r.row_id not in already]
        done_here = len(already)
        pending_rows: list[dict] = []

        def report():
            data = {"temperature": temperature, "done": done_here, "total": total,
                    "failed": len(summary.failed), "est_cost_usd": summary.est_cost_usd}
            if warnings:
                data["warnings"] = warnings
            _write_json(directory / "progress.json", data)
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
            summary.failed[row_id] = message
            append_error(directory, row_id, temperature, message)

        iterator = iter(todo)
        inflight: dict[Future, object] = {}
        successes = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    while len(inflight) < workers and not capped:
                        if cap is not None and summary.est_cost_usd >= cap:
                            capped = True
                            break
                        row = next(iterator, None)
                        if row is None:
                            break
                        inflight[pool.submit(call, row)] = row
                    if not inflight:
                        break
                    finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        row = inflight.pop(fut)
                        try:
                            comp = fut.result()
                        except FatalError as e:
                            log_error(row.row_id, str(e)[:300])
                            continue
                        summary.input_tokens += comp.input_tokens
                        summary.cached_tokens += comp.cached_tokens
                        summary.output_tokens += comp.output_tokens
                        if price:  # cached tokens priced at the input rate (conservative)
                            summary.est_cost_usd += (comp.input_tokens * price[0]
                                                     + comp.output_tokens * price[1]) / 1e6
                        try:
                            labels = parse_answer(comp.text, spec.label_keys, spec.label_aliases)
                        except ParseError as e:
                            log_error(row.row_id, e.snippet)
                            continue
                        summary.failed.pop(row.row_id, None)
                        pending_rows.append(make_row(labels, row, keep))
                        summary.done += 1
                        done_here += 1
                        successes += 1
                        if successes % FLUSH_EVERY == 0:
                            flush()
        finally:
            flush()
        if capped:
            break
    return summary


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@contextmanager
def acquire_lock(directory: Path):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.lock"
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(path.read_text().strip())
            except (OSError, ValueError):
                pid = 0
            if pid and _pid_alive(pid):
                raise RunLockedError(path) from None
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        break
    else:
        raise RunLockedError(path)
    try:
        yield path
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def save_spec(spec: RunSpec, path: Path) -> None:
    ds = spec.dataset
    data = {
        "project_dir": str(spec.project_dir),
        "dataset": {"source_path": str(ds.source_path), "message_col": ds.message_col,
                    "game_col": ds.game_col, "keep_cols": ds.keep_cols, "source_sha256": ds.source_sha256},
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
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_spec(path: Path) -> RunSpec:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ref = d["dataset"]
    ds = load_dataset(Path(ref["source_path"]), ref["message_col"], ref["game_col"], ref["keep_cols"])
    if ds.source_sha256 != ref["source_sha256"]:
        raise ValueError(f"The dataset {ref['source_path']} changed since this run was set up "
                         "(SHA-256 differs). Start a new run for the new data.")
    return RunSpec(
        project_dir=Path(d["project_dir"]), dataset=ds, sections=PromptSections(**d["sections"]),
        strategy=d["strategy"], label_keys=d["label_keys"], generation=GenerationConfig(**d["generation"]),
        temperatures=d["temperatures"], run_label=d["run_label"], batch=d["batch"],
        structured=d["structured"], workers=d["workers"], cost_cap_usd=d["cost_cap_usd"],
        label_aliases=d.get("label_aliases"), section_order=d.get("section_order", "code"))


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
