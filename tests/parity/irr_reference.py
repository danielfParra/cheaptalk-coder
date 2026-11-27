"""Verbatim copy of `binarize`, `compute_alpha_across_temps` (plus `interpretation`) and
`load_temp_files` from ANALYSIS/IRR_analysis/llm_irr.py, lines 49-62, 65-102 and 104-162.
Deviation in `load_temp_files`: the results root is a parameter (`results`) instead of the
module-level `RESULTS = Path(__file__).parent.parent / "Results"` (llm_irr.py line 21).
Copied rather than imported because importing llm_irr runs `OUT.mkdir(...)` inside ANALYSIS
(a side effect on a read-only tree)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import krippendorff


def interpretation(alpha: float) -> str:
    if pd.isna(alpha):
        return "No variance / insufficient data"
    if alpha >= 0.80:
        return "Strong (>=0.80)"
    elif alpha >= 0.67:
        return "Tentative (0.67-0.80)"
    else:
        return "Unreliable (<0.67)"


def binarize(series: pd.Series) -> pd.Series:
    """Binarize: > 0.5 → 1, else 0. NaN stays NaN."""
    return series.map(lambda v: np.nan if pd.isna(v) else (1.0 if v > 0.5 else 0.0))


def compute_alpha_across_temps(
    temp_dfs: dict[str, pd.DataFrame],
    labels: list[str],
) -> pd.DataFrame:
    temps = sorted(temp_dfs.keys(), key=lambda x: float(x))
    if len(temps) < 2:
        return pd.DataFrame()

    common_ids = set(temp_dfs[temps[0]].index)
    for t in temps[1:]:
        common_ids &= set(temp_dfs[t].index)
    common_ids = sorted(common_ids)

    if len(common_ids) < 2:
        return pd.DataFrame()

    rows = []
    for label in labels:
        mat = []
        for t in temps:
            df = temp_dfs[t]
            if label not in df.columns:
                continue
            col = binarize(df.loc[common_ids, label])
            mat.append(col.values)

        if len(mat) < 2:
            rows.append({
                "label": label, "n_raters": 0,
                "krippendorff_alpha": np.nan,
                "n_items": len(common_ids),
                "interpretation": "Insufficient raters",
            })
            continue

        mat = np.array(mat, dtype=float)

        flat_valid = mat[~np.isnan(mat)]
        if len(np.unique(flat_valid)) < 2:
            alpha = np.nan
            note = "No variance"
        else:
            alpha = krippendorff.alpha(mat, level_of_measurement="nominal")
            note = interpretation(alpha)

        rows.append({
            "label": label,
            "n_raters": len(mat),
            "krippendorff_alpha": round(float(alpha), 4) if not np.isnan(alpha) else np.nan,
            "n_items": len(common_ids),
            "interpretation": note,
        })
    return pd.DataFrame(rows)


def load_temp_files(llm: str, paper: str, strategy: str, results: Path) -> dict[str, pd.DataFrame]:
    """
    Returns {temp_str: df} for all temperature result files found.
    Uses results_line_batch_* files (produced by batch API), falling back
    to results_line_* (regular line-by-line).
    """
    folder = Path(results) / llm / paper / strategy
    if not folder.exists():
        return {}

    # Accept: results_line_batch_temp*, results_line_temp*, results_temp*
    # Prefer batch files when multiple files share the same temp.
    found: dict[str, Path] = {}
    for f in sorted(folder.iterdir()):
        if not f.name.endswith(".csv"):
            continue
        if not re.match(r"results_(line_)?(batch_)?temp", f.name):
            continue
        m = re.search(r"temp([\d.]+)", f.name)
        if not m:
            continue
        temp = m.group(1)
        if temp not in found or "batch" in f.name:
            found[temp] = f

    dfs = {}
    for temp, path in found.items():
        df = pd.read_csv(path)
        if "row_id" not in df.columns:
            # Some older exports (notably GPT trust-promises) omit row_id.
            # Fall back to positional index to preserve temperature alignment.
            df = df.copy()
            df["row_id"] = np.arange(len(df))
        # deduplicate row_ids if any (keep first occurrence)
        df = df.drop_duplicates(subset="row_id", keep="first")
        dfs[temp] = df.set_index("row_id")
    return dfs
