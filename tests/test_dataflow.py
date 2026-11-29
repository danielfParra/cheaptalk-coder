"""The data-flow panel and the README setup summary (spec 5.9.6, 5.10). No provider is called."""
import pytest

from llmcoder import cli
from llmcoder.catalog import GenerationConfig
from llmcoder.dataflow import (BLOCK_END, BLOCK_START, data_panel, kept_columns, kept_columns_line,
                               write_setup_summary)
from llmcoder.dataset import load_dataset
from llmcoder.project import init_project
from llmcoder.prompt import load_prompt_dir
from llmcoder.run import RunSpec
from tests.fakes import web_client, write_csv, write_prompts

FIRST = "Your data goes only to the model providers you choose. We never receive it."


def make_project(root, name="proj", keep=("subj",)):
    csv = write_csv(root / "data_src")
    prompts = write_prompts(root / "prompts_src")
    proj = root / name
    init_project(proj, csv, "msg", "game", list(keep), prompts, ["a", "b"])
    ds = load_dataset(csv, "msg", "game", list(keep))
    spec = RunSpec(proj, ds, load_prompt_dir(prompts), "few-shot", ["a", "b"],
                   GenerationConfig("claude-haiku-5-5", "low", "adaptive"), [None])
    return proj, spec


def test_panel_lines_online_and_batch(tmp_path):
    proj, spec = make_project(tmp_path)
    online = data_panel(proj, [spec], batch=False, skill_mode=False)
    assert online[0] == FIRST
    prov = [ln for ln in online if ln.startswith("claude")]
    assert prov == ["claude (online): columns sent: msg, game; 3 row(s)."]
    assert not any("Batch input files" in ln for ln in online)
    assert any(ln.startswith("Each provider keeps API data under its own terms") for ln in online)
    assert online[-1] == ("Kept columns (subj) are copied into your result files on this computer; "
                          "they are never sent.")
    spec.batch = True
    batch = data_panel(proj, [spec], batch=True, skill_mode=False)
    assert "claude (batch): columns sent: msg, game; 3 row(s)." in batch
    assert ("Batch input files stay on the provider's side for some days; see the provider's API "
            "data-usage terms.") in batch


def test_panel_without_game_or_kept_columns(tmp_path):
    proj, spec = make_project(tmp_path, keep=())
    spec.dataset.game_col = None
    lines = data_panel(proj, [spec], batch=False, skill_mode=False)
    assert "claude (online): columns sent: msg; 3 row(s)." in lines
    assert not any(ln.startswith("Kept columns") for ln in lines)
    assert kept_columns(proj) == [] and kept_columns_line([]) is None


@pytest.mark.parametrize("folder,name", [("Dropbox", "Dropbox"), ("onedrive", "OneDrive"),
                                         ("OneDrive - Javeriana", "OneDrive"), ("Google Drive", "Google Drive")])
def test_panel_mentions_synced_folder(tmp_path, folder, name):
    proj, spec = make_project(tmp_path / folder, name="proj")
    lines = data_panel(proj, [spec], batch=False, skill_mode=False)
    assert f"This project folder is synced by {name}; that is another copy." in lines


def test_panel_no_synced_line_for_plain_folder(tmp_path):
    proj, spec = make_project(tmp_path / "plain")
    assert not any("synced" in ln for ln in data_panel(proj, [spec], batch=False, skill_mode=False))


def test_panel_skill_mode_line(tmp_path, monkeypatch):
    proj, spec = make_project(tmp_path)
    line = ("Your agent's own conversation logs on this computer (for example ~/.claude/projects) "
            "are another copy.")
    assert line not in data_panel(proj, [spec], batch=False, skill_mode=False)
    assert line in data_panel(proj, [spec], batch=False, skill_mode=True)
    monkeypatch.setenv("LLMCODER_SKILL", "1")
    assert line in data_panel(proj, [spec], batch=False)
    monkeypatch.delenv("LLMCODER_SKILL")
    assert line not in data_panel(proj, [spec], batch=False)


def test_panel_never_says_offline(tmp_path):
    proj, spec = make_project(tmp_path / "Dropbox")
    for sk in (True, False):
        for line in data_panel(proj, [spec], batch=True, skill_mode=sk):
            assert "runs locally" not in line.lower() and "offline" not in line.lower()


def test_setup_summary_written_and_replaced(tmp_path):
    proj, spec = make_project(tmp_path)
    readme = proj / "README.md"
    assert readme.read_text(encoding="utf-8").startswith("# proj")  # created by init
    path = write_setup_summary(proj, [spec], batch=False, cap=None)
    text = path.read_text(encoding="utf-8")
    assert path == readme and text.count(BLOCK_START) == 1 and text.count(BLOCK_END) == 1
    assert "model: claude-haiku-5-5" in text and "cap: none" in text and "How to reproduce" in text
    assert "cheaptalk-coder run" in text and "--model claude-haiku-5-5 --strategy few-shot" in text
    assert "codebook sha: none" in text and FIRST in text
    spec.strategy, spec.structured = "zero-shot", True
    write_setup_summary(proj, [spec], batch=True, cap=2.5)
    text2 = readme.read_text(encoding="utf-8")
    assert text2.count(BLOCK_START) == 1 and text2.startswith("# proj")
    assert "strategy: zero-shot" in text2 and "strategy: few-shot" not in text2
    assert "cap: $2.5" in text2 and "--cap 2.5" in text2 and "batch: yes" in text2


def test_setup_summary_keeps_user_text_and_creates_missing_readme(tmp_path):
    proj, spec = make_project(tmp_path)
    (proj / "README.md").write_text("# Mine\n\nnotes\n", encoding="utf-8")
    write_setup_summary(proj, [spec], batch=False, cap=None)
    write_setup_summary(proj, [spec], batch=False, cap=None)
    text = (proj / "README.md").read_text(encoding="utf-8")
    assert text.startswith("# Mine\n\nnotes") and text.count(BLOCK_START) == 1
    (proj / "README.md").unlink()
    write_setup_summary(proj, [spec], batch=False, cap=None)
    assert BLOCK_START in (proj / "README.md").read_text(encoding="utf-8")


def test_cli_run_prints_panel_before_submit(tmp_path, monkeypatch, capsys):
    from tests.test_batch import FakeClaude
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    proj, _ = make_project(tmp_path)
    cli.main(["pii", str(proj)])
    client = FakeClaude()
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: client)
    capsys.readouterr()
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot", "--batch"]) == 0
    out = capsys.readouterr().out
    assert FIRST in out and "submitted" in out and out.index(FIRST) < out.index("submitted")
    assert "Batch input files stay on the provider's side" in out
    assert BLOCK_START in (proj / "README.md").read_text(encoding="utf-8")


def test_web_runs_page_shows_panel(tmp_path):
    proj, _ = make_project(tmp_path)
    r = web_client(proj).get("/runs")
    assert r.status_code == 200 and FIRST in r.text
    assert "Kept columns (subj)" in r.text


def test_web_estimate_fragment_shows_panel(tmp_path):
    proj, _ = make_project(tmp_path)
    r = web_client(proj).post("/runs/estimate", data={"model": "claude-haiku-5-5", "strategy": "few-shot",
                                                      "batch": "1"})
    assert r.status_code == 200 and FIRST in r.text
    assert "claude (batch): columns sent: msg, game; 3 row(s)." in r.text


def test_reproduce_command_round_trips_to_the_same_run_id(tmp_path, monkeypatch):
    import re
    import shlex

    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    monkeypatch.chdir(tmp_path)
    proj, _ = make_project(tmp_path / "with space")
    assert " " in str(proj)
    cli.main(["pii", str(proj)])
    seen: list[str] = []
    real = cli.guard_run

    def spy(project_dir, cfg, specs, **kw):
        seen.append(cli.run_id(specs[0]))
        return real(project_dir, cfg, specs, **kw)

    monkeypatch.setattr(cli, "guard_run", spy)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: __import__("tests.test_batch", fromlist=["x"]).FakeClaude())
    args = ["--model", "claude-haiku-5-5", "--strategy", "few-shot", "--batch", "--sample", "2", "--seed", "7"]
    assert cli.main(["run", str(proj), *args]) == 0
    text = (proj / "README.md").read_text(encoding="utf-8")
    cmd = re.search(r"```\n(cheaptalk-coder run .*)\n```", text).group(1)
    assert "--sample 2 --seed 7" in cmd
    tokens = shlex.split(cmd)[1:]
    assert tokens[:2] == ["run", "."]
    monkeypatch.chdir(proj)
    parsed = cli.build_parser().parse_args(tokens)
    assert parsed.seed == 7 and parsed.sample == 2 and parsed.batch
    # the reproduced command reaches the guards with the same run id (the first batch is pending, so it stops)
    first = seen[0]
    seen.clear()
    parsed.accept_pii = False
    with pytest.raises(Exception):
        cli.cmd_run(parsed)
    assert seen == [first]


def test_subset_args_quote_paths_with_spaces(tmp_path):
    proj, spec = make_project(tmp_path)
    spec.row_ids = [0, 1]
    write_setup_summary(proj, [spec], batch=False, cap=None, subset_args=["--rows", r"C:\a b\ids.txt"])
    text = (proj / "README.md").read_text(encoding="utf-8")
    assert '--rows "C:\\a b\\ids.txt"' in text


def test_web_start_writes_readme_summary(tmp_path, monkeypatch):
    from tests.test_batch import FakeClaude
    from llmcoder import web
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    proj, _ = make_project(tmp_path)
    cli.main(["pii", str(proj)])
    monkeypatch.setattr(web.app, "sdk_client", lambda provider, key: FakeClaude())
    r = web_client(proj).post("/runs/start", data={"model": "claude-haiku-5-5", "strategy": "few-shot",
                                                   "batch": "1", "sample_n": "2"})
    assert r.status_code == 200 and "Started:" in r.text and FIRST in r.text
    text = (proj / "README.md").read_text(encoding="utf-8")
    assert BLOCK_START in text and "--sample 2 --seed 42" in text
