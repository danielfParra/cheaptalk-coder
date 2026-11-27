"""Project folder: project.yaml, prompt copy, sendable data, PII bookkeeping."""
import hashlib
import shutil
from pathlib import Path

import yaml

from llmcoder.dataset import Dataset, load_dataset, write_sendable
from llmcoder.pii import PiiHit, scan
from llmcoder.prompt import PromptSections, load_prompt_dir

PROJECT_FILE = "project.yaml"


def init_project(project_dir: Path, csv_path: Path, message_col: str, game_col: str | None,
                 keep_cols: list[str], prompt_dir: Path | None, label_keys: list[str],
                 label_aliases: dict[str, str] | None = None, section_order: str = "code") -> Path:
    project_dir, csv_path = Path(project_dir).resolve(), Path(csv_path).resolve()
    if csv_path.is_relative_to(project_dir):
        raise ValueError(f"The original CSV must stay outside the project folder ({project_dir}); "
                         "move it elsewhere and pass its new path.")
    ds = load_dataset(csv_path, message_col, game_col, keep_cols)  # validates the columns
    project_dir.mkdir(parents=True, exist_ok=True)
    if prompt_dir is not None:
        load_prompt_dir(Path(prompt_dir))  # fail early if required files are missing
        target = project_dir / "prompts"
        target.mkdir(exist_ok=True)
        for p in Path(prompt_dir).iterdir():
            if p.is_file():
                shutil.copy2(p, target / p.name)
    write_sendable(ds, project_dir)
    cfg = {
        "csv_path": str(csv_path),
        "csv_sha256": ds.source_sha256,
        "message_col": message_col,
        "game_col": game_col,
        "keep_cols": list(keep_cols),
        "label_keys": list(label_keys),
        "label_aliases": label_aliases,
        "section_order": section_order,
        "prompts_dir": "prompts",
        "pii": {"scanned": False, "hits": 0, "accepted": False},
    }
    save_project(project_dir, cfg)
    return project_dir / PROJECT_FILE


def load_project(project_dir: Path) -> dict:
    path = Path(project_dir) / PROJECT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `llmcoder init` first.")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_project(project_dir: Path, cfg: dict) -> None:
    (Path(project_dir) / PROJECT_FILE).write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def load_project_dataset(cfg: dict) -> Dataset:
    """Load the original CSV; refuse if it changed since `init`."""
    csv_path = Path(cfg["csv_path"])
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != cfg["csv_sha256"]:
        raise ValueError(f"The CSV {csv_path} changed since init (SHA-256 differs). "
                         "Run `llmcoder init` again for the new data.")
    return load_dataset(csv_path, cfg["message_col"], cfg["game_col"], cfg["keep_cols"])


def load_project_sections(project_dir: Path, cfg: dict) -> PromptSections:
    return load_prompt_dir(Path(project_dir) / cfg["prompts_dir"])


def scan_project(project_dir: Path) -> list[PiiHit]:
    """Scan the texts that would be sent (message and game), and record the outcome in project.yaml."""
    cfg = load_project(project_dir)
    ds = load_project_dataset(cfg)
    texts = {r.row_id: str(r.message) if r.game is None else f"{r.message}\n{r.game}" for r in ds.rows}
    hits = scan(texts)
    cfg["pii"] = {"scanned": True, "hits": len(hits), "accepted": False}
    save_project(project_dir, cfg)
    return hits
