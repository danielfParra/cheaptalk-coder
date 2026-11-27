"""Verbatim copy of `binarize` and `compute_alpha_across_temps` (plus `interpretation`)
from ANALYSIS/IRR_analysis/llm_irr.py, lines 49-62 and 104-162.
Copied rather than imported because importing llm_irr runs `OUT.mkdir(...)` inside ANALYSIS
(a side effect on a read-only tree)."""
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
