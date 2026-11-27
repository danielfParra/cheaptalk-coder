"""Copy of `binarize`, `compute_alpha_across_temps` (plus `interpretation`), the rater helpers
(`TOKEN_RE`, `split_token`, `token_sort_key`, `select_raters`) and `load_temp_files` from
ANALYSIS/IRR_analysis/llm_irr.py, as edited for models without temperature (run tokens `-r{n}`).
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
    temps = sorted(temp_dfs.keys(), key=token_sort_key)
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


# A rater token is the text between "temp" and "_mode" in a file name: a temperature or "default"
# (models without temperature), optionally followed by "-r{n}" for the n-th repeated run.
TOKEN_RE = re.compile(r"^(?P<base>\d+(?:\.\d+)?|default)(?:-r(?P<run>\d+))?$")


def split_token(token: str) -> tuple[str, int | None]:
    """'0.5' -> ('0.5', None); 'default-r2' -> ('default', 2)."""
    m = TOKEN_RE.match(token)
    run = m.group("run") if m else None
    return (m.group("base"), int(run) if run else None) if m else (token, None)


def token_sort_key(token: str) -> tuple[float, int]:
    """Numeric base (or +inf for 'default') first, then the run number (a plain token is run 1)."""
    base, run = split_token(token)
    return (float("inf") if base == "default" else float(base), run or 1)


def select_raters(found: dict) -> dict:
    """Which files are raters. With >= 2 distinct numeric temperatures among files without a run
    suffix, exactly those files (the temperatures are the raters). Otherwise the files of a single
    base temperature, i.e. repeated runs (default, default-r2, ...)."""
    plain_numeric = {t: f for t, f in found.items() if TOKEN_RE.match(t) and split_token(t)[1] is None
                     and split_token(t)[0] != "default"}
    if len(plain_numeric) >= 2:
        return plain_numeric
    by_base: dict[str, dict] = {}
    for t, f in found.items():
        if TOKEN_RE.match(t):
            by_base.setdefault(split_token(t)[0], {})[t] = f
    if not by_base:
        return {}
    best = max(by_base, key=lambda b: (len(by_base[b]), b != "default"))  # most runs; numeric wins a tie
    return by_base[best]


def load_temp_files(llm: str, paper: str, strategy: str, results: Path) -> dict[str, pd.DataFrame]:
    """
    Returns {token: df} for the rater files found: normally one per temperature; for models without
    temperature (token "default"), one per repeated run ("default", "default-r2", ...).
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
        m = re.search(r"temp([^_]+)_mode", f.name)
        if not m or not TOKEN_RE.match(m.group(1)):
            continue
        temp = m.group(1)
        if temp not in found or "batch" in f.name:
            found[temp] = f

    dfs = {}
    for temp, path in select_raters(found).items():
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
