"""Paper-format result files with atomic writes and resume."""
import os
import time
from pathlib import Path

import pandas as pd

from llmcoder.dataset import Row

REPLACE_TRIES = 5
REPLACE_BACKOFF = 0.2  # 0.2+0.4+0.6+0.8 = 2 s total
_sleep = time.sleep


def replace_with_retry(tmp: Path, path: Path, locked_message: str) -> None:
    """os.replace(tmp, path), retrying while another program (Excel, antivirus, a sync client) holds `path`."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:
            if attempt == REPLACE_TRIES - 1:
                raise PermissionError(locked_message) from e
            _sleep(REPLACE_BACKOFF * (attempt + 1))


def result_filename(temperature: float | None, batch: bool) -> str:
    t = "default" if temperature is None else str(temperature)
    prefix = "results_line_batch" if batch else "results_line"
    return f"{prefix}_temp{t}_modeuser.csv"


def make_row(labels: dict, row: Row, keep_cols: list[str]) -> dict:
    out = dict(labels)
    out["original_message"] = row.message
    out["row_id"] = row.row_id
    for c in keep_cols:
        out[c] = row.keep.get(c)
    return out


def error_row(snippet: str, row: Row) -> dict:
    return {"error": snippet, "original_message": row.message, "row_id": row.row_id}


class ResultFile:
    def __init__(self, path: Path, label_keys: list[str], keep_cols: list[str]):
        self.path = Path(path)
        self.columns = [*label_keys, "original_message", "row_id", *keep_cols]

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        df = pd.read_csv(self.path, encoding="utf-8", dtype=str, keep_default_na=False)
        out = df.to_dict("records")
        for r in out:
            r["row_id"] = int(r["row_id"])
        return out

    def done_ids(self) -> set[int]:
        return {int(r["row_id"]) for r in self.rows()}

    def append(self, rows: list[dict]) -> None:
        merged = self.rows() + list(rows)
        df = pd.DataFrame(merged, columns=self.columns)
        df = df.drop_duplicates(subset="row_id", keep="last").sort_values("row_id", kind="stable")  # file in row order, as Code/ writes it
        tmp = self.path.with_suffix(".csv.tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(tmp, index=False, encoding="utf-8")
        replace_with_retry(tmp, self.path, f"The results file {self.path} is locked. Close it in Excel or "
                           "other programs and re-run; resume will pick up from here.")
