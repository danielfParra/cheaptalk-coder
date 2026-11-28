"""Inter-rater agreement across result CSVs (raters = temperatures, runs or models).

Alpha construction mirrors ANALYSIS/IRR_analysis/llm_irr.py (binarize at > 0.5,
(n_raters, n_items) matrix with NaN for missing, nominal Krippendorff alpha).
"""
from __future__ import annotations

import itertools
import os
import warnings
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

NO_VARIATION = "n/a (no variation)"


def binarize(series: pd.Series) -> pd.Series:
    """Binarize: > 0.5 -> 1, else 0. NaN stays NaN."""
    return series.map(lambda v: np.nan if pd.isna(v) else (1.0 if v > 0.5 else 0.0))


def _load(path: Path, label_keys: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "row_id" not in df.columns:
        raise ValueError(f"{path}: result CSV has no 'row_id' column")
    for k in label_keys:
        if k in df.columns:
            df[k] = pd.to_numeric(df[k], errors="coerce")  # "error" rows -> NaN
    return df.drop_duplicates(subset="row_id", keep="first").set_index("row_id")


def _kappa_mean(mat: np.ndarray) -> float:
    kappas = []
    for i, j in itertools.combinations(range(len(mat)), 2):
        ok = ~np.isnan(mat[i]) & ~np.isnan(mat[j])
        if not ok.any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k = cohen_kappa_score(mat[i][ok], mat[j][ok])
        if not np.isnan(k):
            kappas.append(k)
    return float(np.mean(kappas)) if kappas else np.nan


def agreement_table(files: dict[str, Path], label_keys: list[str]) -> pd.DataFrame:
    """One row per label: n_items, krippendorff_alpha, percent_agreement, cohen_kappa_mean, note.

    Joins differ by metric. `krippendorff_alpha` and the no-variation note use only the
    row_ids present in every file (intersection, as in llm_irr.py); with fewer than 2 common
    ids alpha is NaN. `n_items`, `percent_agreement` and `cohen_kappa_mean` use the union of
    row_ids with missing ratings as NaN. `n_items` is the number of row_ids rated by at least
    2 raters; `percent_agreement` is the share of items rated by all raters on which all give
    the same binarized value.
    """
    dfs = {name: _load(Path(p), label_keys) for name, p in files.items()}
    ids = sorted(set().union(*(d.index for d in dfs.values()))) if dfs else []
    common = sorted(set.intersection(*(set(d.index) for d in dfs.values()))) if dfs else []
    rows = []
    for label in label_keys:
        mat = [binarize(d[label].reindex(ids)).to_numpy(dtype=float)
               for d in dfs.values() if label in d.columns]
        row = {"label": label, "n_items": 0, "krippendorff_alpha": np.nan,
               "percent_agreement": np.nan, "cohen_kappa_mean": np.nan, "note": ""}
        if len(mat) < 2 or not ids:
            rows.append(row)
            continue
        mat = np.array(mat, dtype=float)
        row["n_items"] = int(((~np.isnan(mat)).sum(axis=0) >= 2).sum())
        complete = ~np.isnan(mat).any(axis=0)
        if complete.any():
            full = mat[:, complete]
            row["percent_agreement"] = float((full == full[0]).all(axis=0).mean())
        row["cohen_kappa_mean"] = _kappa_mean(mat)
        cmat = mat[:, np.isin(ids, common)]
        if cmat.shape[1] < 2:
            row["note"] = "n/a (fewer than 2 common items)"
        elif len(np.unique(cmat[~np.isnan(cmat)])) < 2:
            row["note"] = NO_VARIATION
        else:
            row["krippendorff_alpha"] = round(float(
                krippendorff.alpha(cmat, level_of_measurement="nominal")), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def disagreements(files: dict[str, Path], label_keys: list[str], messages: dict[int, str]) -> pd.DataFrame:
    """One row per (row_id, category) where the non-NaN binarized ratings are not all equal.

    Columns: row_id, category, one column per rater (0/1/NaN), message. Sorted by category, then
    row_id. `messages` must hold masked text only (the agent reads the CSV written from this).
    """
    dfs = {name: _load(Path(p), label_keys) for name, p in files.items()}
    ids = sorted(set().union(*(d.index for d in dfs.values()))) if dfs else []
    rows = []
    for label in label_keys:
        cols = {name: (binarize(d[label].reindex(ids)) if label in d.columns
                       else pd.Series(np.nan, index=ids)) for name, d in dfs.items()}
        for rid in ids:
            vals = {name: c.loc[rid] for name, c in cols.items()}
            if len({v for v in vals.values() if not pd.isna(v)}) > 1:
                rows.append({"row_id": int(rid), "category": label, **vals,
                             "message": messages.get(int(rid), "")})
    out = pd.DataFrame(rows, columns=["row_id", "category", *dfs, "message"])
    return out.sort_values(["category", "row_id"], kind="stable").reset_index(drop=True)


def write_agreement(df: pd.DataFrame, out_dir: Path, *, files: dict[str, Path] | None = None,
                    label_keys: list[str] | None = None,
                    messages: dict[int, str] | None = None, dis: pd.DataFrame | None = None) -> Path:
    """Write df to out_dir/agreement.csv (creating out_dir) and return the path.

    With `files` and `label_keys` it also writes disagreements.csv next to it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "agreement.csv"
    df.to_csv(path, index=False)
    if files is not None and label_keys is not None:
        if dis is None:
            dis = disagreements(files, label_keys, messages or {})
        tmp = out_dir / "disagreements.csv.tmp"
        dis.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, out_dir / "disagreements.csv")
    return path
