"""Flagged-message review (`review.jsonl`), label aggregation, coded CSV export, and replication ZIP."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import math
import re
from pathlib import Path
import statistics
import zipfile

import pandas as pd

from llmcoder.agreement import agreement_table
from llmcoder.codebook import Codebook, check_rules, load_codebook
from llmcoder.export import _last_errors
from llmcoder.project import load_project, load_project_dataset, load_sendable_dataset, runs_label_keys
from llmcoder.results import replace_with_retry

REVIEW_FILE = "review.jsonl"
REPLICATION_ITEMS = (
    "codebook",
    "manifests",
    "prompts",
    "labels",
    "agreement",
    "reviews",
    "decisions",
    "messages",
    "raw_responses",
)


@dataclass
class ReviewDecision:
    row_id: int
    action: str  # "accept" or "override"
    labels: dict[str, int | float]
    note: str = ""
    timestamp_utc: str = ""


@dataclass
class FlaggedRow:
    row_id: int
    message: str
    game: object | None
    reasons: list[str]
    rater_labels: dict[str, dict[str, object]]
    final_labels: dict[str, int | float | None]
    violations: list[str] = field(default_factory=list)
    error: str = ""
    review: ReviewDecision | None = None
    context: dict = field(default_factory=dict)  # {"game": ..., "previous": [up to 2 earlier masked messages]}


def _is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _clean_num(val: float) -> int | float:
    f = float(val)
    return int(f) if f.is_integer() else f


def load_reviews(project_dir: Path) -> dict[int, ReviewDecision]:
    """Load `<project_dir>/review.jsonl`; last entry per `row_id` wins."""
    path = Path(project_dir) / REVIEW_FILE
    if not path.exists():
        return {}
    out: dict[int, ReviewDecision] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        rid = int(raw["row_id"])
        labels = {str(k): _clean_num(float(v)) for k, v in (raw.get("labels") or {}).items()}
        out[rid] = ReviewDecision(
            row_id=rid,
            action=str(raw.get("action", "accept")),
            labels=labels,
            note=str(raw.get("note") or ""),
            timestamp_utc=str(raw.get("timestamp_utc") or ""),
        )
    return out


def save_review(project_dir: Path, decision: ReviewDecision) -> Path:
    """Validate and append one `ReviewDecision` to `<project_dir>/review.jsonl`."""
    if decision.action not in ("accept", "override"):
        raise ValueError(f"Invalid review action {decision.action!r}; expected 'accept' or 'override'.")
    if type(decision.row_id) is not int or decision.row_id < 0:
        raise ValueError(f"Review row_id must be a non-negative int (got {decision.row_id!r}).")
    cleaned: dict[str, int | float] = {}
    for k, v in decision.labels.items():
        if not _is_finite_number(v):
            raise ValueError(f"Review label {k!r}={v!r} must be a finite number (not bool).")
        cleaned[str(k)] = _clean_num(float(v))
    ts = decision.timestamp_utc or datetime.now(timezone.utc).isoformat()
    path = Path(project_dir) / REVIEW_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "row_id": decision.row_id,
        "action": decision.action,
        "labels": cleaned,
        "note": str(decision.note or ""),
        "timestamp_utc": ts,
    }
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _is_ordinal_key(key: str, vals: list[float], codebook: Codebook | None) -> bool:
    if codebook is not None:
        for cat in codebook.categories:
            if cat.name == key:
                allowed = {float(x) for x in cat.values}
                if len(allowed) > 2 or not allowed.issubset({0.0, 1.0}):
                    return True
                return False
    return any(v not in (0.0, 1.0) for v in vals)


def aggregate_labels(
    per_rater: list[dict[str, float]],
    label_keys: list[str],
    codebook: Codebook | None = None,
) -> dict[str, int | float | None]:
    """Combine rater label dicts: single rater unchanged, majority for binary, median for ordinal/ties."""
    if not per_rater:
        return {k: None for k in label_keys}
    if len(per_rater) == 1:
        single = per_rater[0]
        return {
            k: (_clean_num(single[k]) if k in single and _is_finite_number(single[k]) else None)
            for k in label_keys
        }

    out: dict[str, int | float | None] = {}
    for k in label_keys:
        vals = [float(r[k]) for r in per_rater if k in r and _is_finite_number(r[k])]
        if not vals:
            out[k] = None
            continue
        if _is_ordinal_key(k, vals, codebook):
            out[k] = _clean_num(statistics.median(vals))
        else:
            ones = sum(1 for v in vals if v > 0.5)
            zeros = len(vals) - ones
            if ones > zeros:
                out[k] = 1
            elif zeros > ones:
                out[k] = 0
            else:
                out[k] = int(round(statistics.median(vals)))
    return out


def _read_run_raters(
    project_dir: Path, run_ids: list[str], label_keys: list[str]
) -> tuple[dict[str, dict[int, dict[str, float]]], dict[int, list[str]]]:
    """Load numeric per-row label dicts for all result CSVs in `run_ids` and collect unresolved errors."""
    raters: dict[str, dict[int, dict[str, float]]] = {}
    unresolved_errors: dict[int, list[str]] = {}
    for rid in run_ids:
        rdir = Path(project_dir) / "runs" / rid
        if not rdir.is_dir():
            continue
        coded_in_run: set[int] = set()
        for f in sorted(rdir.glob("results_line*_modeuser.csv")):
            rater_name = f"{rid}/{f.name}"
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            if df.empty or "row_id" not in df.columns:
                continue
            has_err_col = "error" in df.columns
            by_row: dict[int, dict[str, float]] = {}
            for _, row in df.iterrows():
                if has_err_col and str(row["error"]).strip():
                    continue
                try:
                    row_id = int(str(row["row_id"]).strip())
                except ValueError:
                    continue
                row_labels: dict[str, float] = {}
                for k in label_keys:
                    if k not in df.columns:
                        continue
                    raw = str(row[k]).strip()
                    if raw == "":
                        continue
                    try:
                        val = float(raw)
                    except ValueError:
                        continue
                    if math.isfinite(val):
                        row_labels[k] = val
                by_row[row_id] = row_labels
                coded_in_run.add(row_id)
            raters[rater_name] = by_row

        spec_path = rdir / "spec.json"
        default_batch = False
        if spec_path.exists():
            try:
                default_batch = bool(json.loads(spec_path.read_text(encoding="utf-8")).get("batch"))
            except ValueError:
                pass
        for (_, _, row_id), msg in _last_errors(rdir, default_batch).items():
            if row_id not in coded_in_run:
                unresolved_errors.setdefault(row_id, []).append(f"{rid}: {msg}")
    return raters, unresolved_errors


def _context(row, by_game: dict[object, list[tuple[int, str]]]) -> dict:
    game = None if row.game is None or pd.isna(row.game) else row.game
    earlier = [m for i, m in sorted(by_game.get(game, [])) if i < row.row_id] if game is not None else []
    return {"game": game, "previous": earlier[-2:]}


def collect_flagged_rows(
    project_dir: Path, run_ids: list[str], *, codebook: Codebook | None = None
) -> list[FlaggedRow]:
    """Identify rows with cross-rater disagreement, codebook rule violations, or unresolved errors."""
    project_dir = Path(project_dir)
    cfg = load_project(project_dir)
    ds = load_sendable_dataset(project_dir, cfg)  # masked text; excluded rows were never coded
    label_keys = runs_label_keys(project_dir, run_ids, cfg)
    if codebook is None:
        codebook = _codebook_matching(project_dir, label_keys)

    reviews = load_reviews(project_dir)
    raters, unresolved_errors = _read_run_raters(project_dir, run_ids, label_keys)

    flagged: list[FlaggedRow] = []
    by_game: dict[object, list[tuple[int, str]]] = {}
    if ds.game_col:
        for r in ds.rows:
            if r.game is not None and not pd.isna(r.game):
                by_game.setdefault(r.game, []).append((r.row_id, str(r.message)))
    for row in ds.rows:
        rid = row.row_id
        per_rater_map: dict[str, dict[str, object]] = {}
        per_rater_list: list[dict[str, float]] = []
        for rname, rows_map in raters.items():
            if rid in rows_map:
                vals = rows_map[rid]
                per_rater_map[rname] = {k: _clean_num(v) for k, v in vals.items()}
                per_rater_list.append(vals)

        reasons: list[str] = []
        violations: list[str] = []

        if len(per_rater_list) >= 2:
            for k in label_keys:
                bins = [1 if r[k] > 0.5 else 0 for r in per_rater_list if k in r]
                if len(bins) >= 2 and len(set(bins)) > 1:
                    reasons.append("disagreement")
                    break

        if codebook is not None and per_rater_list:
            seen_msgs: set[str] = set()
            for r_labels in per_rater_list:
                for v in check_rules(codebook, r_labels):
                    if v.message not in seen_msgs:
                        seen_msgs.add(v.message)
                        violations.append(v.message)
            if violations:
                reasons.append("rule_violation")

        err_msgs = unresolved_errors.get(rid, [])
        if err_msgs:
            reasons.append("error")

        if not reasons:
            continue

        final_labels = aggregate_labels(per_rater_list, label_keys, codebook=codebook)
        flagged.append(
            FlaggedRow(
                row_id=rid,
                message=str(row.message),
                game=row.game,
                reasons=reasons,
                rater_labels=per_rater_map,
                final_labels=final_labels,
                violations=violations,
                error="; ".join(err_msgs),
                review=reviews.get(rid),
                context=_context(row, by_game),
            )
        )
    return flagged


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def excel_safe_cell(value):
    """Prefix ' to a text cell that a spreadsheet would run as a formula (CSV injection). Numbers, and text
    that parses as a number such as "-1", are returned unchanged."""
    if not isinstance(value, str) or not value.startswith(_FORMULA_START):
        return value
    try:
        float(value)
        return value
    except ValueError:
        return "'" + value


def _codebook_matching(project_dir: Path, label_keys: list[str]) -> Codebook | None:
    """The current codebook, or None when the runs were coded with other category names (a codebook
    renamed since): its value checks and rules would name labels those runs do not have."""
    if not (Path(project_dir) / "codebook.yaml").exists():
        return None
    cb = load_codebook(project_dir)
    return cb if [c.name for c in cb.categories] == list(label_keys) else None


def export_coded_csv(
    project_dir: Path, run_ids: list[str], out_path: Path, *, apply_reviews: bool = True,
    excel_safe: bool = False,
) -> Path:
    """Write aggregated final labels per row (with `review.jsonl` overrides applied when enabled).

    `excel_safe` escapes text cells that a spreadsheet would run as formulas. It changes the data, so it is
    for a file opened in Excel or Sheets, not one read back by analysis scripts."""
    project_dir = Path(project_dir)
    cfg = load_project(project_dir)
    ds = load_project_dataset(cfg)  # the researcher's export joins the ORIGINAL text back by row_id (spec §5.9.2)
    label_keys = runs_label_keys(project_dir, run_ids, cfg)
    codebook = _codebook_matching(project_dir, label_keys)
    reviews = load_reviews(project_dir) if apply_reviews else {}
    raters, _ = _read_run_raters(project_dir, run_ids, label_keys)

    records: list[dict[str, object]] = []
    for row in ds.rows:
        rid = row.row_id
        per_rater_list = [rm[rid] for rm in raters.values() if rid in rm]
        final = aggregate_labels(per_rater_list, label_keys, codebook=codebook)
        source = "model"
        if apply_reviews and rid in reviews:
            rev = reviews[rid]
            applied = [k for k in label_keys if k in rev.labels]
            for k in applied:
                final[k] = rev.labels[k]
            if applied:  # a review saved under other (renamed) labels applies to nothing here
                source = "review"
        rec: dict[str, object] = {k: ("" if final[k] is None else final[k]) for k in label_keys}
        rec["review_source"] = source
        rec["original_message"] = row.message
        rec["row_id"] = rid
        if ds.game_col:
            rec[ds.game_col] = "" if row.game is None else row.game
        for kc in ds.keep_cols:
            v = row.keep.get(kc)
            rec[kc] = "" if v is None else v
        records.append(rec)

    cols = [
        *label_keys,
        "review_source",
        "original_message",
        "row_id",
        *([ds.game_col] if ds.game_col else []),
        *ds.keep_cols,
    ]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    if excel_safe:
        records = [{k: excel_safe_cell(v) for k, v in rec.items()} for rec in records]
    pd.DataFrame(records, columns=cols).to_csv(tmp, index=False, encoding="utf-8")
    replace_with_retry(tmp, out, f"The file {out} is locked. Close it in other programs and try again.")
    return out


def _strip_messages_csv_bytes(csv_path: Path) -> bytes:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "original_message" in df.columns:
        df = df.drop(columns=["original_message"])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


_ABS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)[^\n]*$")


def _scrub_paths(value, project_dir: Path):
    if isinstance(value, dict):
        return {k: _scrub_paths(v, project_dir) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_paths(v, project_dir) for v in value]
    if isinstance(value, str) and len(value) < 500 and _ABS_PATH.match(value):
        try:
            rel = Path(value).resolve().relative_to(Path(project_dir).resolve())
            return rel.as_posix() if str(rel) != "." else "."
        except (ValueError, OSError):
            return "<redacted>"
    return value


def _scrub_paths_json_bytes(path: Path, project_dir: Path) -> bytes:
    """A run JSON with absolute local paths (home folder, original CSV) made relative or `<redacted>`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return json.dumps(_scrub_paths(data, project_dir), indent=2, ensure_ascii=False).encode("utf-8")


def export_replication_package(
    project_dir: Path, run_ids: list[str], items: list[str], out_zip: Path
) -> Path:
    """Create a ZIP containing strictly the researcher-selected replication artifacts."""
    selected = list(dict.fromkeys(items))
    if not selected:
        raise ValueError("Select at least one replication package item to export.")
    unknown = [i for i in selected if i not in REPLICATION_ITEMS]
    if unknown:
        raise ValueError(f"Unknown replication item(s): {', '.join(unknown)}.")

    project_dir = Path(project_dir)
    cfg = load_project(project_dir)
    selected_set = set(selected)
    include_messages = "messages" in selected_set

    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")

    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "included_items": selected,
            "run_ids": list(run_ids),
            "csv_sha256": cfg.get("csv_sha256", ""),
        }
        zf.writestr("REPLICATION_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))

        if "codebook" in selected_set:
            cb = project_dir / "codebook.yaml"
            if cb.is_file():
                zf.write(cb, "codebook.yaml")
            hist_dir = project_dir / "codebook_history"
            if hist_dir.is_dir():
                for p in sorted(hist_dir.glob("codebook_v*.yaml")):
                    zf.write(p, f"codebook_history/{p.name}")

        if "manifests" in selected_set:
            for rid in run_ids:
                rdir = project_dir / "runs" / rid
                for fname in ("manifest.json", "usage.json", "spec.json"):
                    fpath = rdir / fname
                    if fpath.is_file():
                        zf.writestr(f"runs/{rid}/{fname}", _scrub_paths_json_bytes(fpath, project_dir))

        if "prompts" in selected_set:
            for folder in ("prompts", "instructions"):
                fdir = project_dir / folder
                if fdir.is_dir():
                    for p in sorted(fdir.iterdir()):
                        if p.is_file():
                            zf.write(p, f"{folder}/{p.name}")

        if "labels" in selected_set:
            for rid in run_ids:
                rdir = project_dir / "runs" / rid
                if not rdir.is_dir():
                    continue
                for p in sorted(rdir.glob("results_line*_modeuser.csv")):
                    if include_messages:
                        zf.write(p, f"runs/{rid}/{p.name}")
                    else:
                        zf.writestr(f"runs/{rid}/{p.name}", _strip_messages_csv_bytes(p))

        if "agreement" in selected_set:
            ag_csv = project_dir / "agreement" / "agreement.csv"
            if ag_csv.is_file():
                zf.write(ag_csv, "agreement/agreement.csv")
            else:
                files: dict[str, Path] = {}
                for rid in run_ids:
                    rdir = project_dir / "runs" / rid
                    for p in sorted(rdir.glob("results_line*_modeuser.csv")):
                        files[f"{rid}/{p.name}"] = p
                if len(files) >= 2:
                    df = agreement_table(files, runs_label_keys(project_dir, run_ids, cfg))
                    buf = io.StringIO()
                    df.to_csv(buf, index=False)
                    zf.writestr("agreement/agreement.csv", buf.getvalue().encode("utf-8"))

        if "raw_responses" in selected_set:
            for rid in run_ids:
                raw = project_dir / "runs" / rid / "raw_responses.jsonl"
                if raw.is_file():
                    zf.write(raw, f"runs/{rid}/raw_responses.jsonl")

        if "reviews" in selected_set:
            rev = project_dir / REVIEW_FILE
            if rev.is_file():
                zf.write(rev, REVIEW_FILE)

        if "decisions" in selected_set:
            dec = project_dir / "decisions.md"
            if dec.is_file():
                zf.write(dec, "decisions.md")

        if include_messages:
            sendable = project_dir / "data" / "sendable.csv"
            if sendable.is_file():
                zf.write(sendable, "data/sendable.csv")
            if "labels" not in selected_set:
                for rid in run_ids:
                    rdir = project_dir / "runs" / rid
                    if rdir.is_dir():
                        for p in sorted(rdir.glob("results_line*_modeuser.csv")):
                            zf.write(p, f"runs/{rid}/{p.name}")

    replace_with_retry(tmp, out, f"The file {out} is locked. Close it in other programs and try again.")
    return out
