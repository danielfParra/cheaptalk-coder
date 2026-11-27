"""Dataset loading with the paper's row_id rule, and the sendable copy."""
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8", "utf-8-sig", "cp1252")


@dataclass
class Row:
    row_id: int
    message: str
    game: object | None
    keep: dict[str, object] = field(default_factory=dict)


@dataclass
class Dataset:
    rows: list[Row]
    source_path: Path
    source_sha256: str
    message_col: str
    game_col: str | None
    keep_cols: list[str]


def _read(path: Path) -> pd.DataFrame:
    last: Exception | None = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise last  # type: ignore[misc]


def csv_columns(path: Path) -> list[str]:
    """Column names of a CSV (same encodings as `load_dataset`), without loading the rows."""
    last: Exception | None = None
    for enc in ENCODINGS:
        try:
            return list(pd.read_csv(path, encoding=enc, nrows=0).columns)
        except UnicodeDecodeError as e:
            last = e
    raise last  # type: ignore[misc]


def _clean(v):
    return None if pd.isna(v) else v


def load_dataset(csv_path: Path, message_col: str, game_col: str | None = None,
                 keep_cols: list[str] | None = None) -> Dataset:
    csv_path = Path(csv_path)
    keep_cols = list(keep_cols or [])
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    df = _read(csv_path)
    wanted = [message_col] + ([game_col] if game_col else []) + keep_cols
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in {csv_path.name}: {', '.join(missing)}")
    df = df.dropna(subset=[message_col]).reset_index(drop=True)
    rows = [
        Row(row_id=int(i), message=r[message_col],
            game=_clean(r[game_col]) if game_col else None,
            keep={c: _clean(r[c]) for c in keep_cols})
        for i, r in df.iterrows()
    ]
    return Dataset(rows, csv_path, sha, message_col, game_col, keep_cols)


def write_sendable(dataset: Dataset, project_dir: Path) -> Path:
    """Write data/sendable.csv: row_id, message and game only (never keep columns)."""
    out_dir = Path(project_dir) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = {"row_id": [r.row_id for r in dataset.rows],
            dataset.message_col: [r.message for r in dataset.rows]}
    if dataset.game_col:
        cols[dataset.game_col] = [r.game for r in dataset.rows]
    out = out_dir / "sendable.csv"
    pd.DataFrame(cols).to_csv(out, index=False, encoding="utf-8")
    return out


def load_column(csv_path: Path, message_col: str, col: str) -> dict[int, str]:
    """Values of `col` keyed by `row_id` (same `dropna` index as `load_dataset`)."""
    csv_path = Path(csv_path)
    df = _read(csv_path)
    missing = [c for c in (message_col, col) if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in {csv_path.name}: {', '.join(missing)}")
    df = df.dropna(subset=[message_col]).reset_index(drop=True)
    return {int(i): ("" if pd.isna(v) else str(v)) for i, v in enumerate(df[col])}


def subset_dataset(dataset: Dataset, row_ids: list[int]) -> Dataset:
    """Filter `dataset` to `row_ids` (sorted, original row_ids preserved without renumbering)."""
    by_id = {r.row_id: r for r in dataset.rows}
    unknown = [rid for rid in row_ids if rid not in by_id]
    if unknown:
        preview = ", ".join(str(x) for x in unknown[:10])
        more = f" (+{len(unknown) - 10} more)" if len(unknown) > 10 else ""
        raise ValueError(f"Unknown row_id(s) not in dataset: {preview}{more}.")
    wanted = set(row_ids)
    rows = [r for r in dataset.rows if r.row_id in wanted]
    return Dataset(rows, dataset.source_path, dataset.source_sha256,
                   dataset.message_col, dataset.game_col, list(dataset.keep_cols))
