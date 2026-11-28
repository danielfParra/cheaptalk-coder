"""Per-row status and the raw response log (`raw_responses.jsonl`), spec §5.2 and §5.5.

The status lives only in the log: result CSVs keep the paper's columns, and rows that break a codebook
rule are still written to them. A run is pinned to the codebook frozen in its own folder.
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from llmcoder.codebook import Codebook, check_rules, load_codebook_file

STATUSES = ("ok", "rule_violation", "parse_error", "api_error")
RAW_FILE = "raw_responses.jsonl"
CODEBOOK_FILE = "codebook.yaml"


def row_status(labels: dict | None, codebook: Codebook | None, error_kind: str | None) -> tuple[str, list[str]]:
    """(status, violation descriptions). `error_kind` is "parse", "api" or None."""
    if error_kind == "parse":
        return "parse_error", []
    if error_kind == "api":
        return "api_error", []
    if codebook is not None and codebook.rules and labels is not None:
        violations = check_rules(codebook, labels)
        if violations:
            return "rule_violation", [v.message for v in violations]
    return "ok", []


def append_raw(directory: Path, *, row_id: int, temperature, batch: bool, status: str, raw: str,
               input_tokens: int, output_tokens: int, violations: list[str]) -> None:
    if status not in STATUSES:
        raise ValueError(f"Unknown row status {status!r}.")
    line = {"row_id": row_id, "temperature": temperature, "batch": batch, "status": status, "raw": raw,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "violations": violations,
            "ts": datetime.now(timezone.utc).isoformat()}
    with open(Path(directory) / RAW_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def freeze_codebook(project_dir: Path, directory: Path) -> None:
    """Copy the project's codebook into the run folder once; later calls never replace the frozen copy."""
    src = Path(project_dir) / CODEBOOK_FILE
    dest = Path(directory) / CODEBOOK_FILE
    if not src.is_file() or dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".yaml.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def run_codebook(directory: Path) -> Codebook | None:
    """The codebook frozen in this run folder, or None (paper projects have none)."""
    path = Path(directory) / CODEBOOK_FILE
    return load_codebook_file(path) if path.is_file() else None
