"""Dataset loading with the paper's row_id rule, and the sendable copy."""
import hashlib
import json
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
    sendable: bool = False  # True when rows come from a masked / row-excluded sendable copy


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
    out = out_dir / "sendable.csv"
    write_sendable_file(dataset, out)
    return out


def write_sendable_file(dataset: Dataset, out: Path) -> Path:
    """Write row_id, message and game (never keep columns) to `out`."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = {"row_id": [r.row_id for r in dataset.rows],
            dataset.message_col: [r.message for r in dataset.rows]}
    if dataset.game_col:
        cols[dataset.game_col] = [r.game for r in dataset.rows]
    pd.DataFrame(cols).to_csv(out, index=False, encoding="utf-8")
    return out


def sendable_digest(dataset: Dataset) -> str:
    """Hash of exactly what would be sent (row_id, message, game); identifies a masked/excluded dataset."""
    payload = [[r.row_id, str(r.message), None if r.game is None else str(r.game)] for r in dataset.rows]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def overlay_sendable(orig: Dataset, sendable_path: Path) -> Dataset:
    """Rows of `sendable_path` (masked text, excluded rows dropped) with keep columns from `orig`."""
    df = pd.read_csv(sendable_path, dtype=str, keep_default_na=False)
    by_id = {r.row_id: r for r in orig.rows}
    rows: list[Row] = []
    for _, rec in df.iterrows():
        rid = int(str(rec["row_id"]).strip())
        base = by_id.get(rid)
        if base is None:
            continue
        if orig.game_col and orig.game_col in df.columns:
            raw_game = str(rec[orig.game_col])
            game = None if raw_game == "" else raw_game
        else:
            game = base.game
        rows.append(Row(row_id=rid, message=str(rec[orig.message_col]), game=game, keep=dict(base.keep)))
    return Dataset(rows, orig.source_path, orig.source_sha256, orig.message_col, orig.game_col,
                   list(orig.keep_cols), sendable=True)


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
                   dataset.message_col, dataset.game_col, list(dataset.keep_cols), sendable=dataset.sendable)
