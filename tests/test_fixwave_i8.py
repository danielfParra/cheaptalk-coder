"""I8: a codebook edit starts a new run; prompt files that no longer match the codebook are refused."""
import json

import pytest
import yaml

from llmcoder import cli
from llmcoder.catalog import run_fingerprint
from llmcoder.codebook import Category, Codebook, to_dict
from llmcoder.dataset import load_dataset
from llmcoder.project import load_project, load_project_sections
from llmcoder.prompt import CODE_ORDER, assemble_prompt
from tests.fakes import write_csv, write_prompts

RUN = ["--model", "claude-haiku-5-5", "--strategy", "few-shot"]
ZERO = ["--model", "claude-haiku-5-5", "--strategy", "zero-shot"]


def _codebook_file(path, definition="Offers to cooperate."):
    cb = Codebook(categories=[Category(name="a", definition=definition), Category(name="b", definition="Other.")])
    path.write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def started(monkeypatch):
    seen = []
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    monkeypatch.setattr(cli, "start_background", lambda spec_path, env: seen.append(spec_path) or 1)
    return seen


def _project(tmp_path, with_prompts):
    csv = write_csv(tmp_path / "src")
    proj = tmp_path / "proj"
    argv = ["init", str(proj), "--csv", str(csv), "--message-col", "msg",
            "--from-codebook", str(_codebook_file(tmp_path / "cb.yaml"))]
    if with_prompts:
        argv += ["--prompts", str(write_prompts(tmp_path / "pr"))]
    assert cli.main(argv) == 0
    assert cli.main(["pii", str(proj)]) == 0
    return proj


def _edit_codebook(tmp_path, proj):
    _codebook_file(tmp_path / "cb2.yaml", definition="Offers to cooperate, or to split evenly.")
    assert cli.main(["codebook", "write", str(proj), "--from", str(tmp_path / "cb2.yaml")]) == 0


def test_fresh_prompts_run_and_edit_is_refused_until_overridden(tmp_path, started):
    proj = _project(tmp_path, with_prompts=True)
    assert cli.main(["run", str(proj), *RUN]) == 0  # prompts were supplied with this codebook: fresh
    first = started[-1].parent.name

    _edit_codebook(tmp_path, proj)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN])
    msg = str(e.value)
    assert "prompt is stale" in msg and "--use-existing-prompts" in msg and "new run id" in msg
    assert len(started) == 1  # nothing was launched

    assert cli.main(["run", str(proj), *RUN, "--use-existing-prompts"]) == 0
    second = started[-1].parent.name
    assert second != first  # the codebook version is in the id: the old run is not resumed
    assert cli.main(["run", str(proj), *RUN]) == 0  # the override was recorded for this codebook
    assert started[-1].parent.name == second


def test_codebook_only_project_gets_a_new_run_id_after_an_edit(tmp_path, started):
    proj = _project(tmp_path, with_prompts=False)
    assert cli.main(["run", str(proj), *ZERO]) == 0
    first = started[-1].parent.name
    _edit_codebook(tmp_path, proj)
    assert cli.main(["run", str(proj), *ZERO]) == 0
    assert started[-1].parent.name != first


def test_spec_records_codebook_hash(tmp_path, started):
    proj = _project(tmp_path, with_prompts=False)
    cli.main(["run", str(proj), *ZERO])
    spec = json.loads(started[-1].read_text(encoding="utf-8"))
    assert len(spec["codebook_sha256"]) == 64


def test_paper_prompt_project_without_codebook_keeps_its_run_id(tmp_path, started):
    """`init --prompts` (paper folders) has no codebook: the id is the unchanged fingerprint formula."""
    csv = write_csv(tmp_path / "src")
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg",
                     "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"]) == 0
    cli.main(["pii", str(proj)])
    assert cli.main(["run", str(proj), *RUN]) == 0
    got = started[-1].parent.name

    cfg = load_project(proj)
    ds = load_dataset(csv, "msg", None, [])
    sections = load_project_sections(proj, cfg)
    legacy = run_fingerprint(cli.resolve_generation("claude-haiku-5-5", None, None, []),
                             assemble_prompt(sections, "few-shot", order=CODE_ORDER), ds.source_sha256, "msg",
                             None, [], "run-1|few-shot|structured=False|order=code")
    assert got == legacy
    spec = json.loads(started[-1].read_text(encoding="utf-8"))
    assert spec["codebook_sha256"] is None and "sendable" not in spec["dataset"]
    assert "codebook_sha256" not in json.loads((started[-1].parent / "manifest.json").read_text()) \
        if (started[-1].parent / "manifest.json").exists() else True


def test_cli_run_ids_are_validated(tmp_path, started):
    proj = _project(tmp_path, with_prompts=False)
    for argv in (["export", str(proj), "--run", "../x", "--paper-layout", str(tmp_path / "o"), "--project-name", "p"],
                 ["agree", str(proj), "--runs", "../../x"],
                 ["run", str(proj), *ZERO, "--exclude-run", "../x"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert "Invalid run id" in str(e.value)
