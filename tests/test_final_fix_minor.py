"""Final-review fix wave, minor items: README rows path and --use-existing-prompts, textarea newline, README after
the lock, web create-plan budget, empty required section, agree computes disagreements once. No provider is called."""
import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.project import load_project  # noqa: F401
from llmcoder.prompt_versions import write_sections
from tests.fakes import web_client
from tests.test_batch import FakeClaude
from tests.test_final_fix import BASE, MODEL, _prompt_proj, _readme_cmd, _readme_tokens, _tree, keyed  # noqa: F401
from tests.test_subset import _init_project_with_strata

import re
from pathlib import Path


# ------------------------------------------------------------------ Minor
def test_rows_path_in_readme_is_relative_to_the_project(tmp_path, monkeypatch, keyed):
    proj, _ = _init_project_with_strata(tmp_path, n=6)
    inside = proj / "subsets" / "ids.txt"
    inside.parent.mkdir()
    inside.write_text("1\n2\n", encoding="utf-8")
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: FakeClaude())
    monkeypatch.chdir(tmp_path)  # run from somewhere else
    assert cli.main(["run", str(proj), *BASE, "--rows", str(inside)]) == 0
    assert _readme_cmd(proj).endswith("--batch --rows subsets/ids.txt")
    outside = tmp_path / "out_ids.txt"
    outside.write_text("3\n4\n", encoding="utf-8")
    assert cli.main(["run", str(proj), *BASE, "--rows", str(outside)]) == 0
    assert _readme_cmd(proj).endswith(f"--batch --rows {outside.resolve()}")


def test_reproduce_includes_use_existing_prompts(tmp_path, monkeypatch, keyed):
    proj, _ = _init_project_with_strata(tmp_path, n=6)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: FakeClaude())
    assert cli.main(["run", str(proj), *BASE, "--use-existing-prompts"]) == 0
    assert "--use-existing-prompts" in _readme_tokens(proj)
    assert cli.main(["run", str(proj), *BASE, "--sample", "2"]) == 0
    assert "--use-existing-prompts" not in _readme_tokens(proj)


def test_textarea_keeps_a_leading_newline(tmp_path):
    proj = _prompt_proj(tmp_path)
    (proj / "prompts" / "role.txt").write_bytes(b"\nRole with a leading newline.")
    page = web_client(proj).get("/codebook").text
    m = re.search(r'<textarea id="sec-role"[^>]*>(.*?)</textarea>', page, re.S)
    # the HTML parser drops exactly one newline right after the tag, so one extra must be emitted
    assert m.group(1) == "\n\nRole with a leading newline."
    r = web_client(proj).post("/prompts/save", data={"section_role": "\nRole with a leading newline."})
    assert r.status_code == 200 and not (proj / "prompts_history").exists()


def test_readme_not_written_when_the_run_is_locked(tmp_path, monkeypatch, keyed):
    from llmcoder.run import RunLockedError
    proj, _ = _init_project_with_strata(tmp_path, n=6)
    monkeypatch.setattr(cli, "start_background", lambda *a, **k: 1)

    def locked(directory):
        raise RunLockedError(Path(directory) / "run.lock")

    monkeypatch.setattr(cli, "acquire_lock", locked)
    monkeypatch.setattr(cli, "guard_run", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="already in progress"):
        cli.main(["run", str(proj), "--model", MODEL, "--strategy", "few-shot"])
    readme = proj / "README.md"
    assert not readme.exists() or "llmcoder:setup" not in readme.read_text(encoding="utf-8")


def test_web_create_plan_uses_the_model_budget(tmp_path):
    from llmcoder.create import input_budget
    csv = tmp_path / "c.csv"
    pd.DataFrame({"msg": [f"mensaje {i}" for i in range(4)]}).to_csv(csv, index=False)
    proj = tmp_path / "p"
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--labels", "a,b"]) == 0
    c = web_client(proj)
    r = c.post("/codebook/create-plan", data={"model": MODEL, "max_input_tokens": ""})
    assert r.status_code == 200
    from llmcoder.catalog import MODELS
    from llmcoder.cli import resolve_generation
    g = resolve_generation(MODEL, None, None, [], None)
    assert f"budget {input_budget(g.model, g.max_tokens)}" in r.text
    r2 = c.post("/codebook/create-plan", data={"model": MODEL, "max_input_tokens": "1000"})
    assert "budget 1000" in r2.text
    assert MODELS[MODEL]


def test_empty_required_section_is_refused(tmp_path):
    proj = _prompt_proj(tmp_path)
    before = _tree(proj)
    r = web_client(proj).post("/prompts/save", data={"section_classification": "  \n"})
    assert r.status_code == 400 and "classificationTask.txt" in r.text
    assert _tree(proj) == before
    with pytest.raises(ValueError):
        write_sections(proj, {"classification": ""})
    # emptying an optional section is fine
    assert web_client(proj).post("/prompts/save", data={"section_few_shot": ""}).status_code == 200


def test_cmd_agree_computes_disagreements_once(tmp_path, monkeypatch, capsys):
    from llmcoder import agreement
    proj, _ = _init_project_with_strata(tmp_path, n=4)
    for rid in ("r1", "r2"):
        d = proj / "runs" / rid
        d.mkdir(parents=True)
        pd.DataFrame({"row_id": [0, 1], "a": [1, 0], "b": [0, 1]}).to_csv(
            d / "results_line_tempdefault_modeuser.csv", index=False)
    calls = []
    real = agreement.disagreements
    monkeypatch.setattr(agreement, "disagreements", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(cli, "disagreements", agreement.disagreements, raising=False)
    assert cli.main(["agree", str(proj), "--runs", "r1", "r2"]) == 0
    assert len(calls) == 1
