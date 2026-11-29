"""Final-review fix wave: README reproduce round trips, --exclude-run vs prompt text, prompt editor PII scan,
synced-folder detection, and the cheap minors. No provider is called."""
import json
import re
import shlex
from pathlib import Path

import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.dataflow import data_panel
from llmcoder.project import load_project
from llmcoder.prompt_versions import write_sections
from tests.fakes import web_client
from tests.test_batch import FakeClaude
from tests.test_dataflow import make_project
from tests.test_subset import _fake_online, _init_project_with_strata

MODEL = "claude-haiku-5-5"
BASE = ["--model", MODEL, "--strategy", "few-shot", "--batch"]


class Stop(Exception):
    pass


@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")


def _readme_cmd(proj) -> str:
    text = (Path(proj) / "README.md").read_text(encoding="utf-8")
    return re.search(r"```\n(cheaptalk-coder run .*)\n```", text).group(1)


def _readme_tokens(proj) -> list[str]:
    return shlex.split(_readme_cmd(proj))[1:]


def _reproduced_id(proj, monkeypatch, tokens=None) -> str:
    """Parse the README command with the real CLI parser, build the specs, and return the run id the guards see."""
    tokens = tokens or _readme_tokens(proj)
    seen: list[str] = []

    def spy(project_dir, cfg, specs, **kw):
        seen.append(cli.run_id(specs[0]))
        raise Stop

    monkeypatch.chdir(proj)
    monkeypatch.setattr(cli, "guard_run", spy)
    parsed = cli.build_parser().parse_args(tokens)
    with pytest.raises(Stop):
        cli.cmd_run(parsed)
    return seen[0]


def _new_run(proj, before: set[str]) -> str:
    (new,) = {p.name for p in (proj / "runs").iterdir()} - before
    return new


def _edit_prompt(proj):
    assert write_sections(proj, {"role": "Edited role."}) == 2


# ------------------------------------------------------------------ Important 1: README round trips
WEB_MODES = {
    "none": {},
    "sample": {"subset_mode": "sample", "sample_n": "5", "seed": "7"},
    "sample-stratify": {"subset_mode": "sample", "sample_n": "6", "seed": "7", "stratify_col": "treat"},
    "sample-stratify-length": {"subset_mode": "sample", "sample_n": "6", "seed": "3", "stratify_length": "1"},
    "rows": {"subset_mode": "rows", "rows_text": "1\n3\n5\n9"},
    "exclude": {"subset_mode": "exclude"},
}


@pytest.mark.parametrize("mode", list(WEB_MODES))
def test_web_readme_command_round_trips_to_the_same_run_id(tmp_path, monkeypatch, keyed, mode):
    from llmcoder import web
    proj, _ = _init_project_with_strata(tmp_path, n=20)
    form = dict(WEB_MODES[mode])
    if mode == "exclude":
        rows = tmp_path / "pilot.txt"
        rows.write_text("\n".join(str(i) for i in range(8)), encoding="utf-8")
        _fake_online(monkeypatch, 8)
        assert cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                         "--rows", str(rows)]) == 0
        form["exclude_run"] = _new_run(proj, set())
    monkeypatch.setattr(web.app, "sdk_client", lambda provider, key: FakeClaude())
    before = {p.name for p in (proj / "runs").iterdir()} if (proj / "runs").exists() else set()
    r = web_client(proj).post("/runs/start", data={"model": MODEL, "strategy": "few-shot", "batch": "1", **form})
    assert r.status_code == 200 and "Started:" in r.text, r.text
    rid = _new_run(proj, before)
    assert _reproduced_id(proj, monkeypatch) == rid
    # a prompt edit after the run must not change what the README command reproduces
    _edit_prompt(proj)
    assert _reproduced_id(proj, monkeypatch) == rid


@pytest.mark.parametrize("extra", [[], ["--sample", "4", "--seed", "5"], ["--sample", "6", "--seed", "1", "--stratify", "treat"],
                                   ["--sample", "6", "--seed", "1", "--stratify-length"]])
def test_cli_readme_command_survives_a_prompt_edit(tmp_path, monkeypatch, keyed, extra):
    proj, _ = _init_project_with_strata(tmp_path, n=20)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: FakeClaude())
    assert cli.main(["run", str(proj), *BASE, *extra]) == 0
    rid = _new_run(proj, set())
    assert "--prompt-version 1" in (proj / "README.md").read_text(encoding="utf-8")
    assert _reproduced_id(proj, monkeypatch) == rid
    _edit_prompt(proj)
    assert _reproduced_id(proj, monkeypatch) == rid


def test_cli_prompt_version_run_round_trips(tmp_path, monkeypatch, keyed):
    proj, _ = _init_project_with_strata(tmp_path, n=10)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: FakeClaude())
    _edit_prompt(proj)  # current is v2, v1 is in prompts_history/
    assert cli.main(["run", str(proj), *BASE, "--prompt-version", "1"]) == 0
    old = _new_run(proj, set())
    assert "--prompt-version 1" in (proj / "README.md").read_text(encoding="utf-8")
    assert _reproduced_id(proj, monkeypatch) == old
    write_sections(proj, {"role": "Edited again."})
    assert _reproduced_id(proj, monkeypatch) == old


def test_prompt_dir_for_version_resolves_v1_without_history(tmp_path):
    from llmcoder.prompt_versions import prompt_dir_for_version
    proj, _ = _init_project_with_strata(tmp_path, n=4)
    assert not (proj / "prompts_history").exists()
    assert prompt_dir_for_version(proj, 1) == proj / "prompts"


# ------------------------------------------------------------------ Important 2: --exclude-run vs prompt text
def _pilot_and_edit(tmp_path, monkeypatch):
    proj, _ = _init_project_with_strata(tmp_path, n=12)
    rows = tmp_path / "pilot.txt"
    rows.write_text("\n".join(str(i) for i in range(5)), encoding="utf-8")
    _fake_online(monkeypatch, 5)
    assert cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                     "--rows", str(rows)]) == 0
    return proj, _new_run(proj, set())


def test_cli_exclude_run_refuses_after_a_prompt_edit(tmp_path, monkeypatch):
    proj, pilot = _pilot_and_edit(tmp_path, monkeypatch)
    _edit_prompt(proj)
    _fake_online(monkeypatch, 7)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                  "--exclude-run", pilot])
    msg = str(e.value)
    assert pilot in msg and "prompt" in msg and "version 1" in msg and "version 2" in msg
    assert len(list((proj / "runs").iterdir())) == 1  # nothing was created


def test_cli_exclude_run_still_works_with_the_same_prompt(tmp_path, monkeypatch):
    proj, pilot = _pilot_and_edit(tmp_path, monkeypatch)
    _fake_online(monkeypatch, 7)
    assert cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                     "--exclude-run", pilot]) == 0


def test_web_exclude_run_refuses_after_a_prompt_edit(tmp_path, monkeypatch, keyed):
    proj, pilot = _pilot_and_edit(tmp_path, monkeypatch)
    _edit_prompt(proj)
    r = web_client(proj).post("/runs/estimate", data={"model": MODEL, "strategy": "few-shot",
                                                      "subset_mode": "exclude", "exclude_run": pilot})
    assert r.status_code == 400 and "prompt" in r.text and "version 1" in r.text and "version 2" in r.text


def test_reusing_a_frozen_exclude_run_with_another_prompt_is_refused(tmp_path, monkeypatch):
    proj, pilot = _pilot_and_edit(tmp_path, monkeypatch)
    _fake_online(monkeypatch, 7)
    assert cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                     "--exclude-run", pilot]) == 0
    rest = _new_run(proj, {pilot})
    spec_path = proj / "runs" / rest / "spec.json"
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    data["sections"]["role"] = "A different role."  # the frozen run was made with other prompt text
    spec_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot", "--foreground",
                  "--exclude-run", pilot])
    assert rest in str(e.value) and "prompt" in str(e.value)


# ------------------------------------------------------------------ Important 3: prompt editor PII scan
def _prompt_proj(tmp_path):
    proj, _ = _init_project_with_strata(tmp_path, n=4)
    return proj


def _tree(proj):
    return {p.relative_to(proj).as_posix(): p.read_bytes() for p in proj.rglob("*") if p.is_file()}


def test_prompt_editor_refuses_pii_and_writes_nothing(tmp_path):
    proj = _prompt_proj(tmp_path)
    before = _tree(proj)
    r = web_client(proj).post("/prompts/save", data={"section_few_shot": "Example: write to ana@example.org",
                                                     "section_role": "New role."})
    assert r.status_code == 400
    assert "email address" in r.text and "fewShot.txt" in r.text and "ana@example.org" not in r.text
    assert _tree(proj) == before and not (proj / "prompts_history").exists()
    assert load_project(proj).get("prompt_version", 1) == 1


def test_prompt_editor_clean_save_still_works(tmp_path):
    proj = _prompt_proj(tmp_path)
    r = web_client(proj).post("/prompts/save", data={"section_few_shot": "Example: be kind."})
    assert r.status_code == 200
    assert (proj / "prompts" / "fewShot.txt").read_text(encoding="utf-8") == "Example: be kind."


def test_write_sections_scan_names_kinds_only(tmp_path):
    proj = _prompt_proj(tmp_path)
    with pytest.raises(ValueError) as e:
        write_sections(proj, {"few_shot": "call 12345678 or +57 300 123 4567"})
    assert "12345678" not in str(e.value) and "ID-like" in str(e.value) and "phone" in str(e.value)


# ------------------------------------------------------------------ Important 4: synced folders
@pytest.mark.parametrize("parts,name", [
    (("My Drive",), "Google Drive"),
    (("GoogleDrive-someone@gmail.com", "My Drive"), "Google Drive"),
    (("OneDrive-Personal",), "OneDrive"),
    (("OneDrive-Javeriana",), "OneDrive"),
    (("Dropbox",), "Dropbox"),
    (("OneDrive - Javeriana",), "OneDrive"),
])
def test_synced_folder_variants(tmp_path, parts, name):
    root = tmp_path.joinpath(*parts)
    proj, spec = make_project(root, name="proj")
    assert f"This project folder is synced by {name}; that is another copy." in data_panel(
        proj, [spec], batch=False, skill_mode=False)


def test_plain_folder_is_not_synced(tmp_path):
    proj, spec = make_project(tmp_path / "work", name="proj")
    assert not any("synced by" in ln for ln in data_panel(proj, [spec], batch=False, skill_mode=False))


def test_cli_exclude_run_refuses_a_different_strategy(tmp_path, monkeypatch):
    proj, pilot = _pilot_and_edit(tmp_path, monkeypatch)
    _fake_online(monkeypatch, 7)
    with pytest.raises(SystemExit, match="prompt"):
        cli.main(["run", str(proj), "--model", MODEL, "--strategy", "zero-shot", "--foreground",
                  "--exclude-run", pilot])
