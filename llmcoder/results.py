"""Paper-format result files with atomic writes and resume."""
import os
from pathlib import Path

import pandas as pd

from llmcoder.dataset import Row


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
        df = pd.read_csv(self.path, encoding="utf-8", keep_default_na=False)
        return df.to_dict("records")

    def done_ids(self) -> set[int]:
        return {int(r["row_id"]) for r in self.rows()}

    def append(self, rows: list[dict]) -> None:
        merged = self.rows() + list(rows)
        df = pd.DataFrame(merged, columns=self.columns)
        df = df.drop_duplicates(subset="row_id", keep="last")
        tmp = self.path.with_suffix(".csv.tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, self.path)
