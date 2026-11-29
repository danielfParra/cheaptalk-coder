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


def _parse_int(text: str, source) -> int:
    s = str(text).strip()
    try:
        return int(s)
    except ValueError:
        raise ValueError(f"Invalid row_id {s!r} in {source}.") from None


def parse_row_ids_text(text: str, source: Path | str = "the row list") -> list[int]:
    """Integer row_ids from CSV text (`row_id` column) or plain text (one id per line); sorted, unique."""
    lines = [ln for ln in str(text).lstrip("﻿").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"No row_ids found in {source}.")
    first_cols = [c.strip() for c in next(csv.reader([lines[0]]))]
    if "row_id" in first_cols:
        reader = csv.DictReader(lines)
        ids = [_parse_int(row["row_id"], source) for row in reader if str(row.get("row_id", "")).strip()]
    else:
        ids = [_parse_int(ln, source) for ln in lines]
    if not ids:
        raise ValueError(f"No row_ids found in {source}.")
    return sorted(set(ids))


def load_row_ids_file(path: Path) -> list[int]:
    """Read integer row_ids from a CSV (`row_id` column) or plain text (one id per line)."""
    path = Path(path)
    return parse_row_ids_text(path.read_text(encoding="utf-8-sig"), path)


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
                    f"{meta.get('status')} (uncollected). Run `cheaptalk-coder collect` first."
                )
    from llmcoder.run import is_run_locked

    if is_run_locked(excl_dir):
        raise ValueError(f"Cannot exclude run {excl_dir.name}: it is still running, so the rows it has coded "
                         "so far are not final. Wait for it to finish (cheaptalk-coder status), then try again.")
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


class NothingToCode(ValueError):
    """--exclude-run leaves no rows (the CLI exits with this message)."""


def select_subset(project_dir: Path, cfg: dict, dataset, *, row_ids: list[int] | None = None,
                  sample: int | None = None, seed: int = 42, stratify: str | None = None,
                  stratify_length: bool = False, exclude_run: str | None = None):
    """The one row-subset path for the CLI and the web form.

    Returns (chosen_ids, base_row_ids, n_excluded): `chosen_ids` None means all rows; `base_row_ids` is the
    explicit `row_ids` list (None otherwise); `n_excluded` is None unless `exclude_run` is given.
    Raises ValueError (NothingToCode when no rows are left) or FileNotFoundError with a plain message;
    the caller decides how to show it.
    """
    from llmcoder.dataset import load_column, subset_dataset
    from llmcoder.run import check_run_id

    base_row_ids: list[int] | None = None
    chosen_ids: list[int] | None = None
    if row_ids:
        chosen_ids = sorted(set(row_ids))
        subset_dataset(dataset, chosen_ids)  # validate unknown row_ids early
        base_row_ids = list(chosen_ids)
    elif sample is not None:
        strata = load_column(Path(cfg["csv_path"]), cfg["message_col"], stratify) if stratify else None
        chosen_ids = sample_rows(dataset.rows, sample, seed, strata, stratify_length)

    n_excluded = None
    if exclude_run:
        excluded = coded_row_ids_for_exclude(check_run_id(project_dir, exclude_run))
        n_excluded = len(excluded)
        base = chosen_ids if chosen_ids is not None else [r.row_id for r in dataset.rows]
        chosen_ids = sorted(rid for rid in base if rid not in excluded)
        if not chosen_ids:
            raise NothingToCode(f"Nothing to code: every row was already coded in {exclude_run}.")
    return chosen_ids, base_row_ids, n_excluded


def subset_args(*, rows: str | None = None, sample: int | None = None, seed: int = 42,
                stratify: str | None = None, stratify_length: bool = False,
                exclude_run: str | None = None) -> list[str] | None:
    """The row-subset flags as given, for the README's reproduce command (None: all rows)."""
    out: list[str] = []
    if rows:
        out += ["--rows", str(rows)]
    if sample is not None:
        out += ["--sample", str(sample), "--seed", str(seed)]
        if stratify:
            out += ["--stratify", stratify]
        if stratify_length:
            out += ["--stratify-length"]
    if exclude_run:
        out += ["--exclude-run", exclude_run]
    return out or None


def _prompt_sha(sections, strategy: str, section_order: str) -> str:
    import hashlib

    from llmcoder.prompt import CODE_ORDER, MANUSCRIPT_ORDER, assemble_prompt

    order = CODE_ORDER if section_order == "code" else MANUSCRIPT_ORDER
    return hashlib.sha256(assemble_prompt(sections, strategy, order=order).encode("utf-8")).hexdigest()


def prompt_mismatch_message(run_name: str, data: dict, sections, strategy: str, section_order: str,
                            current_version: int | None, what: str) -> str | None:
    """None when the run's assembled prompt equals the current one, else a message naming both versions and
    shas. The run's own strategy and section order are used for its side, so the sha shown is the one in its
    manifest, and coding the rest under another strategy is refused too."""
    from llmcoder.prompt import PromptSections

    old_sha = _prompt_sha(PromptSections(**data["sections"]), data.get("strategy", strategy),
                          data.get("section_order", "code"))
    new_sha = _prompt_sha(sections, strategy, section_order)
    if old_sha == new_sha:
        return None
    pv = data.get("prompt_version")
    old = f"version {pv}" if pv is not None else "an unknown version"
    cur = f"version {current_version}" if current_version is not None else "the current version"
    return (f"{what} {run_name} was set up with the prompt of {old} (sha {old_sha[:12]}), but the prompt "
            f"you are running now is {cur} (sha {new_sha[:12]}). Mixing prompts would code the remaining rows "
            "differently from the rows already coded. Run with the same prompt (for example "
            "--prompt-version N, the version the earlier run used), or code every row in a new run.")


def check_exclude_prompt(project_dir: Path, exclude_run: str, sections, strategy: str, section_order: str,
                         current_version: int | None) -> None:
    """Refuse --exclude-run when the current prompt text is not the one the excluded run was coded with."""
    from llmcoder.run import check_run_id

    spec_path = check_run_id(project_dir, exclude_run) / "spec.json"
    if not spec_path.exists():
        return  # coded_row_ids_for_exclude reports the missing run
    msg = prompt_mismatch_message(exclude_run, json.loads(spec_path.read_text(encoding="utf-8")), sections,
                                  strategy, section_order, current_version, "The excluded run")
    if msg:
        raise ValueError(msg)


def find_exclude_run(project_dir: Path, exclude_run: str, generation, strategy: str, structured: bool,
                     section_order: str, batch: bool, temps: list, run_label: str, source_sha256: str,
                     base_row_ids: list[int] | None, codebook_sha: str | None = None):
    """(run dir, spec dict) of the run already frozen for these exact --exclude-run settings, else None."""
    import dataclasses

    gen_d = dataclasses.asdict(generation)
    for d in sorted(p for p in (Path(project_dir) / "runs").glob("*") if p.is_dir()):
        sp = d / "spec.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        if (data.get("excluded_run") == exclude_run
                and data.get("base_row_ids") == base_row_ids
                and data.get("generation") == gen_d
                and data.get("strategy") == strategy
                and data.get("structured") == structured
                and data.get("section_order", "code") == section_order
                and data.get("batch") == batch
                and data.get("temperatures") == temps
                and data.get("run_label") == run_label
                and data.get("codebook_sha256") == codebook_sha
                and (data.get("dataset") or {}).get("source_sha256") == source_sha256):
            return d, data
    return None


def reuse_exclude_run(project_dir: Path, exclude_run: str, chosen_ids: list[int], *, sections=None,
                      current_version: int | None = None, **settings):
    """The shared --exclude-run reuse-or-refuse guard (CLI and web).

    Returns the frozen spec file's directory when the same settings already froze the same row list (reuse it,
    create nothing), None when there is no such run, and raises ValueError when the excluded run has coded more
    rows since, so a second paid run would be created.
    """
    existing = find_exclude_run(project_dir, exclude_run, **settings)
    if existing is None:
        return None
    ex_dir, ex_data = existing
    if sections is not None:  # never resume a frozen run whose prompt text is not the current one
        msg = prompt_mismatch_message(ex_dir.name, ex_data, sections, settings["strategy"],
                                      settings["section_order"], current_version, "The frozen run")
        if msg:
            raise ValueError(msg)
    ex_ids = sorted(int(x) for x in (ex_data.get("row_ids") or []))
    if ex_ids != chosen_ids:
        raise ValueError(
            f"Refusing to create a second run for --exclude-run {exclude_run}: "
            f"existing run {ex_dir.name} already froze its row list with these settings. "
            f"Resume or inspect {ex_dir.name} instead.")
    return ex_dir
