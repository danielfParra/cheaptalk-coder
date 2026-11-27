"""Copy result files into the paper's folder layout, optionally appending still-failing rows."""
import json
import shutil
from pathlib import Path

import pandas as pd

from llmcoder.results import error_row, result_filename, run_number, run_token
from llmcoder.run import load_spec

PROVIDER_FOLDERS = {"chatgpt": "gpt", "claude": "claude", "gemini": "gemini"}
PROVENANCE_FILE = ".llmcoder_export.json"  # destination folder: exported file name -> run id


class ExportConflictError(ValueError):
    pass


def _exported_name(name: str, run: int | None) -> str:
    """Run 2 and later carry `-r{n}` inside the temperature token; run 1 keeps the plain name."""
    token = run_token(run)
    return name[:-len("_modeuser.csv")] + token + "_modeuser.csv" if token else name


def _read_provenance(dest_dir: Path) -> dict[str, str]:
    path = dest_dir / PROVENANCE_FILE
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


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
                 strategy_folder: str, include_errors: bool = True, paper: bool = False,
                 overwrite: bool = False) -> list[Path]:
    """`paper=True` drops the keep columns, leaving label keys + original_message + row_id (+ error).
    Files of the second and later runs get `-r{n}` in the temperature token. A destination file that is
    not recorded (in `.llmcoder_export.json`) as coming from this run is never replaced unless `overwrite`."""
    run_dir = Path(run_dir)
    dest_dir = (Path(results_root) / PROVIDER_FOLDERS.get(provider_folder, provider_folder)
                / project_name / strategy_folder)
    spec_path = run_dir / "spec.json"
    spec_json = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    default_batch = bool(spec_json.get("batch"))
    run = run_number(spec_json.get("run_label"))
    keep_cols = (spec_json.get("dataset") or {}).get("keep_cols") or []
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
    recorded = _read_provenance(dest_dir)
    if not overwrite:  # refuse before writing anything
        for name in sorted(names):
            dest_name = _exported_name(name, run)
            if (dest_dir / dest_name).exists() and recorded.get(dest_name) != run_dir.name:
                raise ExportConflictError(
                    f"{dest_dir / dest_name} already exists and does not come from run {run_dir.name}. "
                    "Nothing was exported. Pass --overwrite to replace it.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for name in sorted(names):
        src, dest = run_dir / name, dest_dir / _exported_name(name, run)
        done = {int(i) for i in pd.read_csv(src, usecols=["row_id"])["row_id"]} if src.exists() else set()
        rows = [error_row(msg, by_id[row_id]) for (is_batch, temp, row_id), msg in errors.items()
                if row_id not in done and row_id in by_id and result_filename(temp, batch=is_batch) == name]
        if src.exists() and not rows and not paper:
            shutil.copy2(src, dest)
        elif src.exists():
            df = pd.read_csv(src, dtype=str, keep_default_na=False)
            if rows:
                df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
            if paper:
                df = df.drop(columns=[c for c in keep_cols if c in df.columns])
            df.to_csv(dest, index=False, encoding="utf-8")
        elif rows:
            cols = [*spec.label_keys, "original_message", "row_id", *([] if paper else spec.dataset.keep_cols),
                    "error"]
            pd.DataFrame(rows).reindex(columns=cols).to_csv(dest, index=False, encoding="utf-8")
        else:
            continue
        out.append(dest)
        recorded[dest.name] = run_dir.name
    if out:
        (dest_dir / PROVENANCE_FILE).write_text(json.dumps(recorded, indent=2, sort_keys=True), encoding="utf-8")
    return out
