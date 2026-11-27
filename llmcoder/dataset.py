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
