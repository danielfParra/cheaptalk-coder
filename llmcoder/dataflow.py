"""The "Where your data goes" panel and the project README setup summary (spec §5.9.6, §5.10).

The wording is honest on purpose: data goes to the providers the user chose, nothing is "local" or "offline",
and no provider retention period or price is stated here (see the provider's API data-usage terms).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from llmcoder.project import PROJECT_FILE, init_readme, load_project
from llmcoder.prompt_versions import prompts_path
from llmcoder.run import RunSpec, assembled_prompt

BLOCK_START = "<!-- llmcoder:setup -->"
BLOCK_END = "<!-- /llmcoder:setup -->"
_TERMS = "see the provider's API data-usage terms"
_SYNCED = {"dropbox": "Dropbox", "onedrive": "OneDrive", "google drive": "Google Drive"}


def kept_columns(project_dir: Path) -> list[str]:
    """Columns the project keeps for merging (copied into result files on this computer, never sent)."""
    if not (Path(project_dir) / PROJECT_FILE).is_file():
        return []
    return list(load_project(project_dir).get("keep_cols") or [])


def kept_columns_line(cols: list[str]) -> str | None:
    if not cols:
        return None
    return (f"Kept columns ({', '.join(cols)}) are copied into your result files on this computer; "
            "they are never sent.")


# folder-name prefixes: OneDrive business ("OneDrive - Org"), OneDrive on macOS ("OneDrive-Personal"),
# Google Drive for desktop on macOS ("GoogleDrive-account")
_SYNCED_PREFIXES = {"onedrive -": "OneDrive", "onedrive-": "OneDrive", "googledrive-": "Google Drive"}
_SYNCED["my drive"] = "Google Drive"  # Google Drive for desktop mounts the drive as "My Drive"


def synced_folder_name(project_dir: Path) -> str | None:
    """Name of the sync service when the project path sits in Dropbox, OneDrive or Google Drive."""
    for part in Path(project_dir).resolve().parts:
        low = part.lower()
        if low in _SYNCED:
            return _SYNCED[low]
        for prefix, name in _SYNCED_PREFIXES.items():
            if low.startswith(prefix):
                return name
    return None


def data_panel(project_dir: Path, specs: list[RunSpec], *, batch: bool,
               skill_mode: bool | None = None) -> list[str]:
    if skill_mode is None:
        skill_mode = "1" in (os.environ.get("CHEAPTALK_CODER_SKILL"), os.environ.get("LLMCODER_SKILL"))
    lines = ["Your data goes only to the model providers you choose. We never receive it."]
    seen: dict[tuple[str, bool], tuple[list[str], int]] = {}
    for s in specs:
        ds = s.dataset
        cols = [ds.message_col] + ([ds.game_col] if ds.game_col else [])
        key = (s.generation.spec.provider, bool(s.batch))
        prev = seen.get(key)
        seen[key] = (cols, max(len(ds.rows), prev[1] if prev else 0))
    for (provider, is_batch), (cols, rows) in seen.items():
        lines.append(f"{provider} ({'batch' if is_batch else 'online'}): columns sent: {', '.join(cols)}; "
                     f"{rows} row(s).")
    if batch:
        lines.append(f"Batch input files stay on the provider's side for some days; {_TERMS}.")
    lines.append(f"Each provider keeps API data under its own terms; {_TERMS}.")
    if skill_mode:
        lines.append("Your agent's own conversation logs on this computer (for example ~/.claude/projects) "
                     "are another copy.")
    if (name := synced_folder_name(project_dir)):
        lines.append(f"This project folder is synced by {name}; that is another copy.")
    if (kept := kept_columns_line(kept_columns(project_dir))):
        lines.append(kept)
    return lines


def _fmt_temp(t) -> str:
    return "default" if t is None else str(t)


def _q(arg: str) -> str:
    """Double-quote an argument that has whitespace, so the command pastes into bash, PowerShell and cmd."""
    return f'"{arg}"' if any(c.isspace() for c in arg) else arg


def _subset(spec: RunSpec, subset_args: list[str] | None) -> str:
    n = len(spec.dataset.rows)
    if spec.row_ids is None:
        return f"{n} (all rows)"
    if subset_args:
        return f"{n} (chosen with {' '.join(_q(a) for a in subset_args)})"
    if spec.excluded_run:
        return f"{n} (all rows not yet coded in run {spec.excluded_run})"
    return f"{n} (a frozen row list; its ids are in the run's spec.json)"


def _sha12(text: str | None) -> str:
    return text[:12] if text else "none"


def _reproduce(specs: list[RunSpec], cap: float | None, batch: bool, subset_args: list[str] | None,
               use_existing_prompts: bool = False) -> str:
    s = specs[0]
    g = s.generation
    parts = ["cheaptalk-coder", "run", ".", "--model", g.model, "--strategy", s.strategy]
    if g.effort:
        parts += ["--effort", g.effort]
    if g.thinking:
        parts += ["--thinking", g.thinking]
    parts += ["--max-tokens", str(g.max_tokens)]
    if s.prompt_version is not None and prompts_path(s.project_dir).is_dir():
        # always pin the version when the project has prompt files: with no history yet, version 1 is the
        # current prompts/, and the pin keeps the command on it after the first edit
        parts += ["--prompt-version", str(s.prompt_version)]
    if use_existing_prompts:
        parts.append("--use-existing-prompts")
    temps = [t for t in s.temperatures if t is not None]
    if temps:
        parts += ["--temp", *[str(t) for t in temps]]
    if len(specs) > 1:
        parts += ["--runs", str(len(specs))]
    if batch:
        parts.append("--batch")
    if s.structured:
        parts.append("--structured")
    if cap is not None:
        parts += ["--cap", str(cap)]
    if subset_args is not None:
        parts += subset_args
    elif s.excluded_run:
        parts += ["--exclude-run", s.excluded_run]
    return " ".join(_q(p) for p in parts)


def _block(project_dir: Path, specs: list[RunSpec], batch: bool, cap: float | None,
           subset_args: list[str] | None, use_existing_prompts: bool = False) -> str:
    out = [BLOCK_START, "", "## Setup summary", ""]
    for s in specs:
        g = s.generation
        prompt_sha = hashlib.sha256(assembled_prompt(s).encode("utf-8")).hexdigest()
        out += [
            f"### {s.run_label}", "",
            f"- model: {g.model}",
            f"- effort: {g.effort or 'default'}",
            f"- thinking: {g.thinking or 'default'}",
            f"- temperatures: {', '.join(_fmt_temp(t) for t in s.temperatures)}",
            f"- strategy: {s.strategy}",
            f"- runs: {len(specs)}",
            f"- batch: {'yes' if batch else 'no'}",
            f"- structured: {'yes' if s.structured else 'no'}",
            f"- max_tokens: {g.max_tokens}",
            f"- cap: {'$' + str(cap) if cap is not None else 'none'}",
            f"- row subset: {_subset(s, subset_args)}",
            f"- codebook sha: {_sha12(s.codebook_sha256)}",
            f"- prompt sha: {_sha12(prompt_sha)}",
            "",
        ]
    out += ["## Where your data goes", ""]
    out += [f"- {line}" for line in data_panel(project_dir, specs, batch=batch)]
    out += ["", "## How to reproduce", "", "Run this from the project folder:", "",
            "```", _reproduce(specs, cap, batch, subset_args, use_existing_prompts), "```",
            "", BLOCK_END]
    return "\n".join(out)


def write_setup_summary(project_dir: Path, specs: list[RunSpec], *, batch: bool, cap: float | None,
                        subset_args: list[str] | None = None, use_existing_prompts: bool = False) -> Path:
    """`subset_args`: the row-subset flags used (for example ["--sample", "50", "--seed", "7"]), so the
    reproduce command picks the same rows. None: all rows (or --exclude-run, which the spec carries)."""
    project_dir = Path(project_dir)
    path = init_readme(project_dir)
    text = path.read_text(encoding="utf-8")
    block = _block(project_dir.resolve(), specs, batch, cap, subset_args, use_existing_prompts)
    a, b = text.find(BLOCK_START), text.find(BLOCK_END)
    if a != -1 and b > a:
        text = text[:a] + block + text[b + len(BLOCK_END):]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path
