"""Codebook schema (`codebook.yaml`), validation, versioning, rule checking, and prompt/CSV rendering."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from llmcoder.results import replace_with_retry

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_OVERLAPS = ("multi_label", "single_label")
_CREATORS = ("api", "skill", "manual")
_RULE_TYPES = ("requires", "one_of", "exclusive")


class CodebookError(ValueError):
    """Raised when a codebook fails schema or semantic validation."""


@dataclass
class Example:
    text: str
    row_id: int | None = None


@dataclass
class Category:
    name: str
    definition: str
    use_when: str = ""
    do_not_use_when: str = ""
    examples: list[Example] = field(default_factory=list)
    values: list[int | float] = field(default_factory=lambda: [0, 1])


@dataclass
class Rule:
    type: str
    child: str | None = None
    parent: str | None = None
    categories: list[str] = field(default_factory=list)
    when: str | None = None


@dataclass
class Codebook:
    categories: list[Category]
    version: int = 1
    overlap: str = "multi_label"
    rules: list[Rule] = field(default_factory=list)
    created_by: str = "manual"
    model: str = ""
    date: str = ""


@dataclass
class RuleViolation:
    rule: str
    message: str
    categories: list[str]


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_codebook(cb: Codebook) -> None:
    """Validate structure, category names, allowed values, examples, and inter-category rules."""
    if type(cb.version) is not int or cb.version < 1:
        raise CodebookError(f"Codebook version must be an integer >= 1 (got {cb.version!r}).")
    if cb.overlap not in _OVERLAPS:
        raise CodebookError(f"Invalid overlap {cb.overlap!r}; expected one of {_OVERLAPS}.")
    if cb.created_by not in _CREATORS:
        raise CodebookError(f"Invalid created_by {cb.created_by!r}; expected one of {_CREATORS}.")
    if not cb.categories:
        raise CodebookError("Codebook must define at least one category.")

    names: list[str] = []
    seen: set[str] = set()
    for cat in cb.categories:
        if not isinstance(cat.name, str) or not _NAME_RE.fullmatch(cat.name):
            raise CodebookError(f"Category name {cat.name!r} must be snake_case matching ^[a-z][a-z0-9_]*$.")
        if cat.name in seen:
            raise CodebookError(f"Duplicate category name: {cat.name!r}.")
        seen.add(cat.name)
        names.append(cat.name)
        if not isinstance(cat.definition, str) or not cat.definition.strip():
            raise CodebookError(f"Category {cat.name!r} must have a non-empty definition.")
        if not cat.values:
            raise CodebookError(f"Category {cat.name!r} must define at least one allowed value.")
        seen_vals: set[float] = set()
        for v in cat.values:
            if isinstance(v, bool) or not _is_number(v):
                raise CodebookError(f"Category {cat.name!r} value {v!r} must be a finite number (not bool).")
            fv = float(v)
            if fv in seen_vals:
                raise CodebookError(f"Category {cat.name!r} has duplicate value {v!r}.")
            seen_vals.add(fv)
        if 0.0 not in seen_vals:
            raise CodebookError(f"Category {cat.name!r} values must include 0 (inactive/absent).")
        for ex in cat.examples:
            if not isinstance(ex.text, str) or not ex.text.strip():
                raise CodebookError(f"Example in category {cat.name!r} must have non-empty text.")
            if ex.row_id is not None and (type(ex.row_id) is not int or ex.row_id < 0):
                raise CodebookError(f"Example row_id in category {cat.name!r} must be a non-negative int.")

    cat_set = set(names)
    for r in cb.rules:
        if r.type not in _RULE_TYPES:
            raise CodebookError(f"Unknown rule type {r.type!r}; expected one of {_RULE_TYPES}.")
        if r.type == "requires":
            if not r.child or not r.parent or r.categories or r.when is not None:
                raise CodebookError("requires rule must set child and parent only (no categories/when).")
            if r.child not in cat_set or r.parent not in cat_set:
                raise CodebookError(f"requires rule references unknown category: {r.child!r} -> {r.parent!r}.")
            if r.child == r.parent:
                raise CodebookError(f"requires rule child and parent must differ ({r.child!r}).")
        elif r.type == "one_of":
            if r.child is not None or r.parent is not None or len(r.categories) < 2:
                raise CodebookError("one_of rule requires at least 2 categories and no child/parent.")
            if len(set(r.categories)) != len(r.categories):
                raise CodebookError(f"one_of rule has duplicate categories: {r.categories}.")
            unknown = [c for c in r.categories if c not in cat_set]
            if unknown:
                raise CodebookError(f"one_of rule references unknown category: {', '.join(unknown)}.")
            if r.when is not None:
                if r.when not in cat_set or r.when in r.categories:
                    raise CodebookError(f"one_of rule 'when' ({r.when!r}) must be a category outside categories.")
        elif r.type == "exclusive":
            if r.child is not None or r.parent is not None or r.when is not None or len(r.categories) < 2:
                raise CodebookError("exclusive rule requires at least 2 categories and no child/parent/when.")
            if len(set(r.categories)) != len(r.categories):
                raise CodebookError(f"exclusive rule has duplicate categories: {r.categories}.")
            unknown = [c for c in r.categories if c not in cat_set]
            if unknown:
                raise CodebookError(f"exclusive rule references unknown category: {', '.join(unknown)}.")


def _parse_example(item) -> Example:
    if isinstance(item, str):
        return Example(text=item)
    if not isinstance(item, dict):
        raise CodebookError(f"Example must be a mapping or string (got {type(item).__name__}).")
    text = item.get("text") if "text" in item else item.get("excerpt", "")
    return Example(text=text, row_id=item.get("row_id"))


def from_dict(data: dict) -> Codebook:
    """Parse and validate a Codebook from a mapping (YAML/JSON)."""
    if not isinstance(data, dict):
        raise CodebookError("Codebook must be a YAML/JSON mapping.")
    raw_cats = data.get("categories")
    if not isinstance(raw_cats, list):
        raise CodebookError("Codebook 'categories' must be a list.")
    cats: list[Category] = []
    for c in raw_cats:
        if not isinstance(c, dict):
            raise CodebookError("Each category entry must be a mapping.")
        examples = [_parse_example(e) for e in (c.get("examples") or [])]
        values = c.get("values", [0, 1])
        if not isinstance(values, list):
            raise CodebookError(f"Category {c.get('name')!r} 'values' must be a list.")
        cats.append(Category(
            name=c.get("name", ""),
            definition=c.get("definition", ""),
            use_when=str(c.get("use_when") or ""),
            do_not_use_when=str(c.get("do_not_use_when") or ""),
            examples=examples,
            values=list(values),
        ))
    rules: list[Rule] = []
    for r in (data.get("rules") or []):
        if not isinstance(r, dict):
            raise CodebookError("Each rule entry must be a mapping.")
        rules.append(Rule(
            type=r.get("type", ""),
            child=r.get("child"),
            parent=r.get("parent"),
            categories=list(r.get("categories") or []),
            when=r.get("when"),
        ))
    cb = Codebook(
        categories=cats,
        version=data.get("version", 1),
        overlap=data.get("overlap", "multi_label"),
        rules=rules,
        created_by=data.get("created_by", "manual"),
        model=str(data.get("model") or ""),
        date=str(data.get("date") or datetime.now(timezone.utc).date().isoformat()),
    )
    validate_codebook(cb)
    return cb


def to_dict(cb: Codebook) -> dict:
    """Serialize a Codebook to a clean YAML-ready dictionary."""
    validate_codebook(cb)
    cats_out = []
    for c in cb.categories:
        entry: dict = {"name": c.name, "definition": c.definition}
        if c.use_when:
            entry["use_when"] = c.use_when
        if c.do_not_use_when:
            entry["do_not_use_when"] = c.do_not_use_when
        if c.examples:
            entry["examples"] = [
                ({"text": ex.text, "row_id": ex.row_id} if ex.row_id is not None else {"text": ex.text})
                for ex in c.examples
            ]
        entry["values"] = list(c.values)
        cats_out.append(entry)

    rules_out = []
    for r in cb.rules:
        if r.type == "requires":
            rules_out.append({"type": "requires", "child": r.child, "parent": r.parent})
        elif r.type == "one_of":
            rd: dict = {"type": "one_of", "categories": list(r.categories)}
            if r.when is not None:
                rd["when"] = r.when
            rules_out.append(rd)
        else:
            rules_out.append({"type": r.type, "categories": list(r.categories)})

    out: dict = {
        "version": cb.version,
        "overlap": cb.overlap,
        "created_by": cb.created_by,
        "date": cb.date or datetime.now(timezone.utc).date().isoformat(),
    }
    if cb.model:
        out["model"] = cb.model
    out["categories"] = cats_out
    if rules_out:
        out["rules"] = rules_out
    return out


def load_codebook_file(path: Path) -> Codebook:
    """Load and validate a codebook YAML/JSON file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return from_dict(data)


def load_codebook(project_dir: Path) -> Codebook:
    """Load `<project_dir>/codebook.yaml`."""
    path = Path(project_dir) / "codebook.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return load_codebook_file(path)


def write_codebook(project_dir: Path, cb: Codebook) -> Path:
    """Validate and atomically write `<project_dir>/codebook.yaml`, archiving any prior version."""
    validate_codebook(cb)
    if not cb.date:
        cb.date = datetime.now(timezone.utc).date().isoformat()
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    target = project_dir / "codebook.yaml"
    if target.exists():
        old_bytes = target.read_bytes()
        old_raw = yaml.safe_load(old_bytes.decode("utf-8")) or {}
        old_ver = int(old_raw.get("version", 1))
        hist_dir = project_dir / "codebook_history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        hist_path = hist_dir / f"codebook_v{old_ver}.yaml"
        if hist_path.exists():
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            hist_path = hist_dir / f"codebook_v{old_ver}_{ts}.yaml"
        hist_path.write_bytes(old_bytes)
        cb.version = max(cb.version, old_ver + 1)

    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(to_dict(cb), sort_keys=False, allow_unicode=True), encoding="utf-8")
    replace_with_retry(tmp, target, f"The file {target} is locked. Close it in other programs and try again.")
    return target


def codebook_history(project_dir: Path) -> list[Path]:
    """Return archived codebook versions in `<project_dir>/codebook_history/`."""
    hist_dir = Path(project_dir) / "codebook_history"
    if not hist_dir.is_dir():
        return []
    return sorted(hist_dir.glob("codebook_v*.yaml"))


def _active(v) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return float(v) != 0.0


def check_rules(cb: Codebook, labels: dict) -> list[RuleViolation]:
    """Check `labels` against allowed values and rules without mutating `labels`."""
    violations: list[RuleViolation] = []
    allowed_map = {c.name: {float(v) for v in c.values} for c in cb.categories}

    for name, allowed in allowed_map.items():
        if name not in labels:
            continue
        val = labels[name]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        if isinstance(val, bool) or not _is_number(val) or float(val) not in allowed:
            violations.append(RuleViolation(
                rule="values",
                message=f"{name}={val!r} is not in allowed values {sorted(allowed)}",
                categories=[name],
            ))

    for r in cb.rules:
        if r.type == "requires":
            if _active(labels.get(r.child)) and not _active(labels.get(r.parent)):
                violations.append(RuleViolation(
                    rule="requires",
                    message=f"{r.child} is active without {r.parent}",
                    categories=[r.child or "", r.parent or ""],
                ))
        elif r.type == "exclusive":
            active = [c for c in r.categories if _active(labels.get(c))]
            if len(active) > 1:
                violations.append(RuleViolation(
                    rule="exclusive",
                    message=f"mutually exclusive categories active together: {', '.join(active)}",
                    categories=active,
                ))
        elif r.type == "one_of":
            active = [c for c in r.categories if _active(labels.get(c))]
            if r.when is None:
                if len(active) != 1:
                    violations.append(RuleViolation(
                        rule="one_of",
                        message=f"expected exactly 1 active of {{{', '.join(r.categories)}}}, got {len(active)}",
                        categories=list(r.categories),
                    ))
            else:
                when_on = _active(labels.get(r.when))
                if when_on and len(active) != 1:
                    violations.append(RuleViolation(
                        rule="one_of",
                        message=(f"when {r.when} is active, expected exactly 1 of "
                                 f"{{{', '.join(r.categories)}}}, got {len(active)}"),
                        categories=[r.when, *r.categories],
                    ))
                elif not when_on and active:
                    violations.append(RuleViolation(
                        rule="one_of",
                        message=(f"when {r.when} is inactive, expected 0 of "
                                 f"{{{', '.join(r.categories)}}}, got {', '.join(active)}"),
                        categories=[r.when, *active],
                    ))

    if cb.overlap == "single_label":
        all_names = [c.name for c in cb.categories]
        active = [c for c in all_names if _active(labels.get(c))]
        if len(active) != 1:
            violations.append(RuleViolation(
                rule="single_label",
                message=f"single_label codebook requires exactly 1 active category, got {len(active)}",
                categories=all_names,
            ))
    return violations


def check_result_file(cb: Codebook, csv_path: Path) -> list[tuple[int, list[RuleViolation]]]:
    """Check every coded row in a result CSV against `cb` (read-only)."""
    df = pd.read_csv(Path(csv_path), dtype=str, keep_default_na=False)
    if df.empty or "row_id" not in df.columns:
        return []
    cat_names = [c.name for c in cb.categories if c.name in df.columns]
    has_err_col = "error" in df.columns
    findings: list[tuple[int, list[RuleViolation]]] = []
    for _, row in df.iterrows():
        if has_err_col and str(row["error"]).strip():
            continue
        try:
            rid = int(str(row["row_id"]).strip())
        except ValueError:
            continue
        labels: dict = {}
        pre_violations: list[RuleViolation] = []
        for name in cat_names:
            raw = str(row[name]).strip()
            if raw == "":
                continue
            try:
                labels[name] = float(raw)
            except ValueError:
                pre_violations.append(RuleViolation(
                    rule="values",
                    message=f"{name}={raw!r} is not numeric",
                    categories=[name],
                ))
        vs = pre_violations + check_rules(cb, labels)
        if vs:
            findings.append((rid, vs))
    return findings


def render_constraints(cb: Codebook) -> str:
    """Render codebook overlap and inter-category rules as prompt Constraints text."""
    lines: list[str] = []
    if cb.overlap == "single_label":
        lines.append("- Choose exactly ONE category per message (single-label).")
    for r in cb.rules:
        if r.type == "requires":
            lines.append(f"- If `{r.child}` is non-zero, `{r.parent}` must also be non-zero.")
        elif r.type == "exclusive":
            lines.append(f"- At most one of {{{', '.join(r.categories)}}} may be non-zero.")
        elif r.type == "one_of":
            if r.when is None:
                lines.append(f"- Exactly one of {{{', '.join(r.categories)}}} must be non-zero.")
            else:
                lines.append(
                    f"- If `{r.when}` is non-zero, exactly one of {{{', '.join(r.categories)}}} "
                    f"must be non-zero; if `{r.when}` is 0, all of them must be 0."
                )
    return "\n".join(lines) if lines else "No inter-category constraints."


def render_classification_task(cb: Codebook) -> str:
    """Render category definitions, rules of thumb, and examples for `classificationTask.txt`."""
    blocks: list[str] = []
    for c in cb.categories:
        vals = ", ".join(str(v) for v in c.values)
        lines = [f"- `{c.name}` (allowed values: {vals}): {c.definition}"]
        if c.use_when:
            lines.append(f"  Use when: {c.use_when}")
        if c.do_not_use_when:
            lines.append(f"  Do not use when: {c.do_not_use_when}")
        for ex in c.examples:
            tag = f" [row {ex.row_id}]" if ex.row_id is not None else ""
            lines.append(f"  Example{tag}: {ex.text}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def render_format(cb: Codebook) -> str:
    """Render expected Python dictionary output format for `format.txt`."""
    items = [f"'{c.name}': 0" for c in cb.categories]
    val_summary = "; ".join(f"{c.name}: {', '.join(str(v) for v in c.values)}" for c in cb.categories)
    return (
        "Return only a Python dictionary with every key below:\n"
        "{" + ", ".join(items) + "}\n"
        f"Allowed values: {val_summary}"
    )


def export_categories_csv(cb: Codebook, path: Path) -> Path:
    """Write `Category,Description` CSV (matching v1.0.1 `categories_temp<T>.csv`) atomically."""
    validate_codebook(cb)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df = pd.DataFrame([{"Category": c.name, "Description": c.definition} for c in cb.categories])
    df.to_csv(tmp, index=False, encoding="utf-8")
    replace_with_retry(tmp, path, f"The file {path} is locked. Close it in other programs and try again.")
    return path
