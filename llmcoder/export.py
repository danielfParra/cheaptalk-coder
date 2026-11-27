"""Copy result files into the paper's folder layout, optionally appending still-failing rows."""
import json
import shutil
from pathlib import Path

import pandas as pd

from llmcoder.results import error_row, result_filename
from llmcoder.run import load_spec

PROVIDER_FOLDERS = {"chatgpt": "gpt", "claude": "claude", "gemini": "gemini"}


def _last_errors(run_dir: Path) -> dict[tuple, str]:
    path = run_dir / "errors.jsonl"
    out: dict[tuple, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                if e.get("row_id") is not None:
                    out[(e.get("temperature"), e["row_id"])] = e.get("error", "")
    return out


def paper_layout(run_dir: Path, results_root: Path, provider_folder: str, project_name: str,
                 strategy_folder: str, include_errors: bool = True) -> list[Path]:
    run_dir = Path(run_dir)
    dest_dir = (Path(results_root) / PROVIDER_FOLDERS.get(provider_folder, provider_folder)
                / project_name / strategy_folder)
    dest_dir.mkdir(parents=True, exist_ok=True)
    errors = _last_errors(run_dir) if include_errors else {}
    by_id = {}
    if errors:
        spec_path = run_dir / "spec.json"
        if not spec_path.exists():
            raise FileNotFoundError(f"{spec_path} is needed to export error rows (original messages).")
        by_id = {r.row_id: r for r in load_spec(spec_path).dataset.rows}
    out: list[Path] = []
    for src in sorted(run_dir.glob("results_line*_modeuser.csv")):
        dest = dest_dir / src.name
        batch = src.name.startswith("results_line_batch")
        rows = []
        done = {int(i) for i in pd.read_csv(src, usecols=["row_id"])["row_id"]}
        for (temp, row_id), msg in errors.items():
            if row_id not in done and row_id in by_id and result_filename(temp, batch=batch) == src.name:
                rows.append(error_row(msg, by_id[row_id]))
        if rows:
            df = pd.concat([pd.read_csv(src, dtype=str, keep_default_na=False), pd.DataFrame(rows)],
                           ignore_index=True)
            df.to_csv(dest, index=False, encoding="utf-8")
        else:
            shutil.copy2(src, dest)
        out.append(dest)
    return out
