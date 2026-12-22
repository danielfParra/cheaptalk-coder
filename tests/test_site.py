"""The static site: no external hosts, no dangling local references, real CLI flags, honest copy."""
import html
import re
import shlex
from pathlib import Path

import pytest

from llmcoder.cli import build_parser

SITE = Path(__file__).resolve().parents[1] / "site"
INDEX = SITE / "index.html"
ALLOWED_HOSTS = {"www.w3.org", "127.0.0.1"}  # xmlns strings in inline SVG; the local workbench address in text

_ATTR = re.compile(r'''(?:src|href|poster)\s*=\s*["']([^"'#?]+)''')
_URL = re.compile(r'''url\(\s*["']?([^"')#?]+)''')
_IMPORT = re.compile(r'''(?:@import\s+|import\s*(?:[^'";]*?from\s*)?|import\(\s*)["']([^"']+)["']''')


def _local(ref: str) -> bool:
    return not re.match(r"^(?:[a-z][a-z0-9+.-]*:|//|\{\{|\$|#)", ref) and "{" not in ref and "$" not in ref


def _crawl() -> tuple[set[Path], list[str]]:
    """Files the loaded page reaches (HTML, CSS, JS), following src/href/url()/import; and dangling refs."""
    seen: set[Path] = set()
    dangling: list[str] = []
    todo = [INDEX]
    # fragments and moments the page asks for by name (system.js / moments.js load them at runtime)
    for name in re.findall(r'data-ui="([a-z-]+)"', INDEX.read_text(encoding="utf-8")):
        todo += [p for p in (SITE / "assets" / "ui" / name).iterdir()]
    for name in re.findall(r'data-moment="([a-z-]+)"', INDEX.read_text(encoding="utf-8")):
        todo += [p for p in (SITE / "assets" / "moments" / name).iterdir()]
    while todo:
        f = todo.pop().resolve()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        if f.suffix not in {".html", ".css", ".js", ".mjs"}:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        if f.suffix in {".css", ".js", ".mjs"}:
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)  # comments are not fetched
        pattern = [_ATTR, _URL] if f.suffix == ".html" else [_URL] if f.suffix == ".css" else [_IMPORT]
        for rx in pattern + ([_URL] if f.suffix == ".html" else []):
            for ref in rx.findall(text):
                if not _local(ref) or ref.endswith((".json", "/")) and f.suffix != ".html":
                    continue
                target = (SITE / ref.lstrip("/") if ref.startswith("/") else f.parent / ref).resolve()
                if not target.is_file() and ref.startswith("assets/"):  # runtime fragments name site-root paths
                    target = (SITE / ref).resolve()
                if target.is_file():
                    todo.append(target)
                elif f.suffix == ".html" and Path(ref).suffix:
                    dangling.append(f"{f.relative_to(SITE)} -> {ref}")
    return seen, dangling


def test_loaded_page_fetches_no_external_host():
    files, _ = _crawl()
    assert INDEX.resolve() in files and len(files) > 10
    for f in files:
        if f.suffix not in {".html", ".css", ".js", ".mjs", ".svg"}:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        if f.suffix in {".css", ".js", ".mjs"}:
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        allowed = ALLOWED_HOSTS | ({"github.com"} if f == INDEX.resolve() else set())  # repo/video links, never fetched
        for host in re.findall(r"https?://([A-Za-z0-9.-]+)", text):
            assert host in allowed, f"{f.relative_to(SITE)} mentions external host {host}"
    page = INDEX.read_text(encoding="utf-8")
    assert not re.search(r"""(?:src|poster)\s*=\s*["']https?://""", page)  # links only, nothing loaded from a host


def test_no_dangling_local_references_in_the_page():
    _, dangling = _crawl()
    assert dangling == []


def test_no_font_cdn_and_no_unused_kit_weight():
    text = INDEX.read_text(encoding="utf-8")
    assert "fonts.googleapis" not in text and "fonts.gstatic" not in text
    assert not (SITE / "media" / "llmcoder_demo_voiced_v2.mp4").exists()
    total = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file() and ".taste-skill" not in p.parts)
    assert total < 5_000_000


def test_placeholders_and_install_paths():
    text = INDEX.read_text(encoding="utf-8")
    assert "{{" not in text  # every placeholder is filled
    assert "/plugin marketplace add https://github.com/danielfParra/cheaptalk-coder.git" in text
    assert "/plugin install cheaptalk-coder@cheaptalk-coder" in text
    assert "pip install cheaptalk-coder\n" in text and "git+https" not in text  # on PyPI since 0.1.0
    assert "pip install -e ./cheaptalk-coder" not in text  # there is no local checkout on a fresh machine
    assert set(re.findall(r"https://github\.com/[^\s\"<)]+", text)) <= {
        "https://github.com/danielfParra/cheaptalk-coder.git", "https://github.com/danielfParra/cheaptalk-coder/releases/download/v0.1.0/cheaptalk-coder-walkthrough.mp4"}


def _code_blocks(text: str) -> list[str]:
    return [html.unescape(b) for b in re.findall(r"<pre><code[^>]*>(.*?)</code></pre>", text, re.S)]


def test_every_cli_command_on_the_page_parses_with_the_real_parser():
    parser = build_parser()
    seen = 0
    for block in _code_blocks(INDEX.read_text(encoding="utf-8")):
        for line in block.splitlines():
            line = line.strip()
            if not line.startswith("cheaptalk-coder "):
                continue
            argv = shlex.split(line)[1:]
            try:
                parser.parse_args(argv)
            except SystemExit:
                pytest.fail(f"does not parse: {line}")
            seen += 1
    assert seen >= 3


def test_beginner_prompt_is_complete_and_keeps_data_local():
    blocks = {m: b for m, b in zip(re.findall(r'<code id="([^"]+)"', INDEX.read_text(encoding="utf-8")),
                                   _code_blocks(INDEX.read_text(encoding="utf-8")))}
    prompt = blocks["cmd-beginner"]
    assert "https://github.com/danielfParra/cheaptalk-coder.git" in prompt and "virtual environment" in prompt
    assert 'pytest -m "not live"' in prompt and "cheaptalk-coder skill" in prompt
    assert "pilot" in prompt and "cost estimate" in prompt
    assert "stays on my computer, except the messages I choose to send to the AI provider I pick" in prompt
    assert "Do not upload my data anywhere else" in prompt
    assert set(re.findall(r"https?://[^\s)\"]+", prompt)) == {"https://github.com/danielfParra/cheaptalk-coder.git"}  # the repository only


def test_copy_is_accurate_about_where_data_goes():
    text = INDEX.read_text(encoding="utf-8")
    assert "Everything stays on disk locally" not in text
    assert "stays on your computer except the messages you choose to send" in text
    assert "285" not in text and "6 screens" not in text
