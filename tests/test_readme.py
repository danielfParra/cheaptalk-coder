"""The README is also the PyPI page, where links relative to the repository do not work."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_FILE = re.compile(r"https://(?:github\.com/danielfParra/cheaptalk-coder/blob|"
                       r"raw\.githubusercontent\.com/danielfParra/cheaptalk-coder)/main/(.+)")


def test_readme_links_work_outside_the_repository():
    targets = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    relative = [t for t in targets if not re.match(r"https://|mailto:|#", t)]
    assert not relative
    files = [m.group(1) for t in targets if (m := REPO_FILE.match(t))]
    assert len(files) >= 5 and all((ROOT / f).is_file() for f in files)
