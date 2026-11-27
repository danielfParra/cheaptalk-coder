"""Copy result files into the paper's folder layout, optionally appending still-failing rows."""
import json
import shutil
from pathlib import Path

import pandas as pd

from llmcoder.results import error_row, result_filename
from llmcoder.run import load_spec

PROVIDER_FOLDERS = {"chatgpt": "gpt", "claude": "claude", "gemini": "gemini"}


def _last_errors(run_dir: Path, default_batch: bool = False) -> dict[tuple, str]:
    """Last error per (batch, temperature, row_id). Lines written before the `batch` flag existed
    take `default_batch` (the run's own mode)."""
    path = run_dir / "errors.jsonl"
    out: dict[tuple, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                if e.get("row_id") is not None:
                    out[(bool(e.get("batch", default_batch)), e.get("temperature"), e["row_id"])] = e.get("error", "")
    return out


def paper_layout(run_dir: Path, results_root: Path, provider_folder: str, project_name: str,
                 strategy_folder: str, include_errors: bool = True) -> list[Path]:
    run_dir = Path(run_dir)
    dest_dir = (Path(results_root) / PROVIDER_FOLDERS.get(provider_folder, provider_folder)
                / project_name / strategy_folder)
    dest_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / "spec.json"
    default_batch = bool(json.loads(spec_path.read_text(encoding="utf-8")).get("batch")) if spec_path.exists() else False
    errors = _last_errors(run_dir, default_batch) if include_errors else {}
    by_id, spec = {}, None
    if errors:
        if not spec_path.exists():
            raise FileNotFoundError(f"{spec_path} is needed to export error rows (original messages).")
        spec = load_spec(spec_path)
        by_id = {r.row_id: r for r in spec.dataset.rows}
    names = {p.name for p in run_dir.glob("results_line*_modeuser.csv")}
    if spec is not None:  # a temperature whose every row failed has no result file yet
        names |= {result_filename(t, batch=b) for b, t, _ in errors}
    out: list[Path] = []
    for name in sorted(names):
        src, dest = run_dir / name, dest_dir / name
        done = {int(i) for i in pd.read_csv(src, usecols=["row_id"])["row_id"]} if src.exists() else set()
        rows = [error_row(msg, by_id[row_id]) for (is_batch, temp, row_id), msg in errors.items()
                if row_id not in done and row_id in by_id and result_filename(temp, batch=is_batch) == name]
        if src.exists() and not rows:
            shutil.copy2(src, dest)
        elif src.exists():
            df = pd.concat([pd.read_csv(src, dtype=str, keep_default_na=False), pd.DataFrame(rows)],
                           ignore_index=True)
            df.to_csv(dest, index=False, encoding="utf-8")
        elif rows:
            cols = [*spec.label_keys, "original_message", "row_id", *spec.dataset.keep_cols, "error"]
            pd.DataFrame(rows).reindex(columns=cols).to_csv(dest, index=False, encoding="utf-8")
        else:
            continue
        out.append(dest)
    return out
