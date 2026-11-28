"""Subset selection helpers: --rows file parsing, stratified sampling, and --exclude-run checks."""
from __future__ import annotations

import csv
import json
import math
import re
import random
from bisect import bisect_left
from pathlib import Path

import pandas as pd


def _parse_int(text: str, source: Path) -> int:
    s = str(text).strip()
    try:
        return int(s)
    except ValueError:
        raise ValueError(f"Invalid row_id {s!r} in {source}.") from None


def load_row_ids_file(path: Path) -> list[int]:
    """Read integer row_ids from a CSV (`row_id` column) or plain text (one id per line)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"No row_ids found in {path}.")
    first_cols = [c.strip() for c in next(csv.reader([lines[0]]))]
    if "row_id" in first_cols:
        reader = csv.DictReader(lines)
        ids = [_parse_int(row["row_id"], path) for row in reader if str(row.get("row_id", "")).strip()]
    else:
        ids = [_parse_int(ln, path) for ln in lines]
    if not ids:
        raise ValueError(f"No row_ids found in {path}.")
    return sorted(set(ids))


def sample_row_ids(row_ids: list[int], n: int, seed: int = 42,
                   strata: dict[int, str] | None = None) -> list[int]:
    """Reproducible random or proportionally stratified sample of `n` row_ids."""
    pool = sorted(set(row_ids))
    if n < 1 or n > len(pool):
        raise ValueError(f"--sample must be between 1 and {len(pool)} (got {n}).")
    rng = random.Random(seed)
    if strata is None:
        return sorted(rng.sample(pool, n))

    groups: dict[str, list[int]] = {}
    for rid in pool:
        groups.setdefault(strata.get(rid, ""), []).append(rid)
    keys = sorted(groups)
    total = len(pool)

    # Largest-remainder allocation, ensuring at least 1 per stratum when n allows.
    exact = {k: n * len(groups[k]) / total for k in keys}
    if n >= len(keys):
        alloc = {k: min(len(groups[k]), max(1, math.floor(exact[k]))) for k in keys}
        while sum(alloc.values()) > n:
            # Trim 1 from the stratum with the smallest remainder above its floor=1
            cands = [k for k in keys if alloc[k] > 1]
            k_drop = min(cands, key=lambda k: (exact[k] - alloc[k], -alloc[k], k))
            alloc[k_drop] -= 1
    else:
        alloc = {k: math.floor(exact[k]) for k in keys}

    rem = n - sum(alloc.values())
    if rem > 0:
        order = sorted(
            [k for k in keys if alloc[k] < len(groups[k])],
            key=lambda k: (-(exact[k] - math.floor(exact[k])), k),
        )
        for k in order[:rem]:
            alloc[k] += 1

    chosen: list[int] = []
    for k in keys:
        chosen.extend(rng.sample(groups[k], alloc[k]))
    return sorted(chosen)


def length_strata(rows, buckets: int = 3) -> dict[int, str]:
    """Bucket each row ("L1", "L2", ...) by message character length (terciles by default).

    Ties go to the lower bucket; with fewer distinct lengths than `buckets` the bucket count shrinks.
    """
    if not rows:
        return {}
    lens = {r.row_id: len(str(r.message)) for r in rows}
    ordered = sorted(lens.values())
    n = len(ordered)
    top = ordered[-1]
    cuts = sorted({ordered[math.ceil(i * n / buckets) - 1] for i in range(1, buckets)} - {top})
    return {rid: f"L{bisect_left(cuts, ln) + 1}" for rid, ln in lens.items()}


def sample_rows(rows, n: int, seed: int = 42, strata: dict[int, str] | None = None,
                stratify_length: bool = False) -> list[int]:
    """`sample_row_ids` over dataset rows, optionally stratified by message length (alone or with `strata`).

    Lengths are those of `rows` (pass the sendable rows, so the buckets follow the text that is sent).
    """
    ids = [r.row_id for r in rows]
    if stratify_length:
        lens = length_strata(rows)
        strata = ({rid: lens[rid] for rid in ids} if strata is None
                  else {rid: f"{strata.get(rid, '')}|{lens[rid]}" for rid in ids})
    return sample_row_ids(ids, n, seed, strata)


def coded_row_ids_for_exclude(excl_dir: Path) -> set[int]:
    """Row_ids already coded in `excl_dir`; refuses if the run is missing or has uncollected batches."""
    excl_dir = Path(excl_dir)
    if not (excl_dir / "spec.json").exists():
        raise FileNotFoundError(f"Excluded run {excl_dir.name} not found in {excl_dir.parent}.")
    bdir = excl_dir / "batches"
    if bdir.is_dir():
        for p in sorted(bdir.glob("*.json")):
            meta = json.loads(p.read_text(encoding="utf-8"))
            if meta.get("status") in ("pending", "ended"):
                raise ValueError(
                    f"Cannot exclude run {excl_dir.name}: batch {meta['batch_id']} is still "
                    f"{meta.get('status')} (uncollected). Run `llmcoder collect` first."
                )
    from llmcoder.run import is_run_locked

    if is_run_locked(excl_dir):
        raise ValueError(f"Cannot exclude run {excl_dir.name}: it is still running, so the rows it has coded "
                         "so far are not final. Wait for it to finish (llmcoder status), then try again.")
    # A row counts as coded only when it is done at EVERY temperature of that run (online or batch file):
    # a row done at T=0 but failed at T=1 must stay in the rest-run.
    spec = json.loads((excl_dir / "spec.json").read_text(encoding="utf-8"))
    gen = spec.get("generation") or {}
    try:
        from llmcoder.catalog import GenerationConfig
        allows_temp = GenerationConfig(**gen).allows_temperature
    except (TypeError, KeyError, ValueError):
        allows_temp = True
    temps = spec.get("temperatures") or [None]
    tokens = ["default"] if not allows_temp else [("default" if t is None else str(t)) for t in dict.fromkeys(temps)]
    per_token: dict[str, set[int]] = {t: set() for t in tokens}
    for p in sorted(excl_dir.glob("results_line*_modeuser.csv")):
        m = re.fullmatch(r"results_line(?:_batch)?_temp(.+)_modeuser\.csv", p.name)
        if m is None or m.group(1) not in per_token or p.stat().st_size == 0:
            continue
        df = pd.read_csv(p, usecols=["row_id"])
        per_token[m.group(1)].update(int(x) for x in df["row_id"].dropna())
    return set.intersection(*per_token.values()) if per_token else set()
