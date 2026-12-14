"""Prompt versions (spec §5.11, §5.13): `prompts/` is the current version; every edit first copies it to
`prompts_history/v{n}/`, so the files a run was set up with can always be run again.

The run id depends on the prompt text only (never on the version number): running version 1 again gives
the original run id, and an edit that changes the text gives a new one."""
from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path

from llmcoder.guidance import PromptSuggestion
from llmcoder.pii import describe_kinds
from llmcoder.project import load_project, record_prompts_codebook, save_project
from llmcoder.prompt import _OPTIONAL, _REQUIRED, PromptSections, load_prompt_dir

HISTORY_DIR = "prompts_history"
# PromptSections field -> file name: the only files an editor may write (never taken from a form)
SECTION_FILES: dict[str, str] = {**_REQUIRED, **_OPTIONAL}
_VERSION_DIR = re.compile(r"^v(\d+)$")


def prompts_path(project_dir: Path, cfg: dict | None = None) -> Path:
    cfg = cfg if cfg is not None else load_project(project_dir)
    return Path(project_dir) / (cfg.get("prompts_dir") or "prompts")


def history_versions(project_dir: Path) -> list[int]:
    hist = Path(project_dir) / HISTORY_DIR
    if not hist.is_dir():
        return []
    return sorted(int(m.group(1)) for d in hist.iterdir() if d.is_dir() and (m := _VERSION_DIR.match(d.name)))


def current_version(project_dir: Path, cfg: dict | None = None) -> int:
    cfg = cfg if cfg is not None else load_project(project_dir)
    return int(cfg.get("prompt_version") or 1)


def _billed_sections(project_dir: Path, version: int) -> list[tuple[str, PromptSections]]:
    """(created time, sections) of every run whose spec recorded prompt version `version`."""
    found = []
    for spec_path in (Path(project_dir) / "runs").glob("*/spec.json"):
        try:
            d = json.loads(spec_path.read_text(encoding="utf-8"))
            if not (isinstance(d, dict) and d.get("prompt_version") == version):
                continue
            sections = PromptSections(**d["sections"])  # old specs lack newer optional fields
        except (OSError, ValueError, TypeError, KeyError):
            continue
        created = ""
        try:
            created = json.loads((spec_path.parent / "manifest.json").read_text(encoding="utf-8"))["created_utc"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        found.append((created, sections))
    return found


def sync_prompt_version(project_dir: Path) -> str | None:
    """Catch hand edits to prompts/ (made outside the editor, so never snapshotted).

    If a run used the current version N and prompts/ no longer holds the text that run sent, N's text is
    rebuilt in prompts_history/vN/ from that run's spec.json and the edited files become version N+1, so
    `--prompt-version N` gives the billed text back. An edit nothing has run yet stays version N. Returns a
    notice when it bumped the version, else None."""
    project_dir = Path(project_dir)
    cfg = load_project(project_dir)
    pdir = prompts_path(project_dir, cfg)
    cur = current_version(project_dir, cfg)
    if not pdir.is_dir() or (project_dir / HISTORY_DIR / f"v{cur}").is_dir():
        return None
    # only a plain prompt-file project: when the task is built from codebook.yaml, the sections a run sent
    # also depend on the codebook, and a codebook edit is handled by its own run id and stale check
    if not any(p.name.lower() == "classificationtask.txt" for p in pdir.iterdir() if p.is_file()):
        return None
    try:
        live = load_prompt_dir(pdir)
    except FileNotFoundError:
        return None
    differing = [(t, sec) for t, sec in _billed_sections(project_dir, cur) if sec != live]
    if not differing:
        return None
    billed = asdict(max(differing, key=lambda item: item[0])[1])  # the latest run's text
    dest = project_dir / HISTORY_DIR / f"v{cur}"
    tmp = dest.with_name(f".tmp-v{cur}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for field, filename in SECTION_FILES.items():
        text = billed.get(field) or ""
        if field in _REQUIRED or text:
            (tmp / filename).write_bytes(text.encode("utf-8"))
    os.replace(tmp, dest)
    cfg["prompt_version_codebooks"] = {**(cfg.get("prompt_version_codebooks") or {}),
                                       str(cur): cfg.get("prompts_codebook_sha256")}
    cfg["prompt_version"] = cur + 1
    save_project(project_dir, cfg)
    return (f"{pdir.name}/ was edited outside the prompt editor after a run used prompt version {cur}. "
            f"That run's text is saved in {HISTORY_DIR}/v{cur}/ and the edited files are now version {cur + 1}.")


def snapshot_prompts(project_dir: Path) -> int:
    """Copy the current prompts/ into prompts_history/v{n}/ (n = 1 + the highest saved version) and make
    the next version current. Returns the new current version."""
    project_dir = Path(project_dir)
    sync_prompt_version(project_dir)
    cfg = load_project(project_dir)
    src = prompts_path(project_dir, cfg)
    if not src.is_dir():
        raise ValueError(f"There is no prompts folder ({src.name}/) to version: this project builds its "
                         "prompt from codebook.yaml.")
    n = max(history_versions(project_dir), default=0) + 1
    dest = project_dir / HISTORY_DIR / f"v{n}"
    tmp = dest.with_name(f".tmp-v{n}")  # never a partial vN/: copy aside, then rename
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    os.replace(tmp, dest)
    # the codebook these prompt files were last confirmed to match; kept in project.yaml so that
    # prompts_history/vN/ stays byte-equal to the original files
    cfg["prompt_version_codebooks"] = {**(cfg.get("prompt_version_codebooks") or {}),
                                       str(n): cfg.get("prompts_codebook_sha256")}
    cfg["prompt_version"] = n + 1
    save_project(project_dir, cfg)
    return n + 1


def prompt_dir_for_version(project_dir: Path, version: int | None) -> Path:
    """The folder holding a prompt version: None is the current prompts/; otherwise prompts_history/v{k}/."""
    project_dir = Path(project_dir)
    cfg = load_project(project_dir)
    if version is None:
        return prompts_path(project_dir, cfg)
    path = project_dir / HISTORY_DIR / f"v{int(version)}"
    if path.is_dir():
        return path
    cur = current_version(project_dir, cfg)
    if int(version) == cur and prompts_path(project_dir, cfg).is_dir():
        return prompts_path(project_dir, cfg)  # the current version has no history copy yet
    available = sorted(set(history_versions(project_dir)) | {cur})
    raise FileNotFoundError(f"Prompt version {version} does not exist. Available versions: "
                            f"{', '.join(str(v) for v in available)}.")


def _find_file(directory: Path, filename: str) -> Path | None:
    for p in directory.iterdir():
        if p.is_file() and p.name.lower() == filename.lower():
            return p
    return None


def _write_atomic(path: Path, text: str, newline: str) -> None:
    data = text.replace("\n", newline) if newline != "\n" else text
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data.encode("utf-8"))
    os.replace(tmp, path)


def _read_text(path: Path) -> tuple[str, str]:
    """(text with \\n newlines, the file's newline style): editing keeps CRLF files CRLF."""
    raw = path.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" if "\r\n" in raw else "\n"


def version_codebook_sha(project_dir: Path, cfg: dict, version: int) -> str | None:
    """The codebook sha prompt version `version` was last confirmed to match (None: unknown or no codebook).
    The current version has no snapshot yet, so it uses the live marker."""
    if int(version) == current_version(project_dir, cfg):
        return cfg.get("prompts_codebook_sha256")
    return (cfg.get("prompt_version_codebooks") or {}).get(str(int(version)))


def write_sections(project_dir: Path, texts: dict[str, str], *, matches_codebook: bool = False) -> int:
    """Save edited section texts (keys are PromptSections fields). Only changed files are written; if any
    changed, the current prompts/ is snapshotted first. Saving never clears the stale-prompt check by
    itself: only `matches_codebook=True` (the user's explicit statement) records the current codebook.
    Returns the current version."""
    project_dir = Path(project_dir)
    unknown = sorted(set(texts) - set(SECTION_FILES))
    if unknown:
        raise ValueError(f"Unknown prompt section(s): {', '.join(unknown)}.")
    cfg = load_project(project_dir)
    pdir = prompts_path(project_dir, cfg)
    if not pdir.is_dir():
        raise ValueError(f"There is no prompts folder ({pdir.name}/): this project builds its prompt from "
                         "codebook.yaml, so there are no prompt files to edit.")
    changes: list[tuple[str, Path | None, str, str]] = []
    for field, new in texts.items():
        filename = SECTION_FILES[field]
        existing = _find_file(pdir, filename)
        old, nl = _read_text(existing) if existing else ("", "\n")
        new = new.replace("\r\n", "\n")
        if new != old and not (existing is None and not new.strip()):
            if field in _REQUIRED and not new.strip():
                raise ValueError(f"{filename} is a required section and cannot be empty; nothing was saved.")
            changes.append((filename, existing, new, nl))
    for filename, _existing, new, _nl in changes:  # §5.9.2: text that is sent with every row gets the same scan
        if kinds := describe_kinds({0: new}):
            raise ValueError(f"{filename} contains what looks like {kinds}; it would be sent to the provider with "
                             "every row. Remove it; nothing was saved.")
    if not changes:
        if matches_codebook and (project_dir / "codebook.yaml").is_file():
            record_prompts_codebook(project_dir)
        return current_version(project_dir, cfg)
    version = snapshot_prompts(project_dir)
    for filename, existing, new, nl in changes:
        _write_atomic(existing or pdir / filename, new, nl)
    if matches_codebook and (project_dir / "codebook.yaml").is_file():
        record_prompts_codebook(project_dir)
    return version


def apply_suggestions(project_dir: Path, suggestions: list[PromptSuggestion], accepted: list[str]) -> int:
    """Apply the accepted suggestions' before -> after rewrites: snapshot first, then edit the section
    files. A rule id that is unknown or advice only raises ValueError before anything changes. Nothing
    accepted changes nothing. Returns the current version."""
    project_dir = Path(project_dir)
    if not accepted:
        return current_version(project_dir)
    by_id = {s.rule_id: s for s in suggestions}
    chosen: list[PromptSuggestion] = []
    for rule_id in dict.fromkeys(accepted):
        s = by_id.get(rule_id)
        if s is None:
            raise ValueError(f"Unknown suggestion {rule_id!r}; there is nothing to apply for it.")
        if s.before is None or s.after is None or s.section not in SECTION_FILES:
            raise ValueError(f"Suggestion {rule_id} is advice only (no automatic rewrite); "
                             "edit the prompt by hand.")
        chosen.append(s)
    cfg = load_project(project_dir)
    pdir = prompts_path(project_dir, cfg)
    if not pdir.is_dir():
        raise ValueError(f"There is no prompts folder ({pdir.name}/) to edit.")
    new_texts: dict[str, tuple[Path, str, str]] = {}
    for s in chosen:  # check every rewrite applies before the first file is touched
        filename = SECTION_FILES[s.section]
        existing = _find_file(pdir, filename)
        if existing is None:
            raise ValueError(f"Suggestion {s.rule_id} edits {filename}, which is missing from {pdir.name}/.")
        path, text, nl = new_texts.get(filename) or (existing, *_read_text(existing))
        if s.before == "":
            text = s.after
        elif s.before in text:
            text = text.replace(s.before, s.after, 1)
        else:
            raise ValueError(f"Suggestion {s.rule_id} no longer applies: its text is not in {filename} "
                             "(the file changed since the review). Review the prompt again.")
        new_texts[filename] = (path, text, nl)
    version = snapshot_prompts(project_dir)
    for path, text, nl in new_texts.values():
        _write_atomic(path, text, nl)
    # no stale-marker refresh here: a mechanical rewrite is not someone reconciling the task text with the codebook
    return version
