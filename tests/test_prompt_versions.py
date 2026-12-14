"""Task 6: prompt versions, before/after suggestions, prompt and examples editors (spec §5.11, §5.13)."""
import hashlib
import json

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from llmcoder import cli
from llmcoder.codebook import Category, Codebook, Example, load_codebook, to_dict
from llmcoder.guidance import review_prompt
from llmcoder.project import load_project, load_project_sections, save_project
from llmcoder.prompt import CODE_ORDER, assemble_prompt
from llmcoder.prompt_versions import apply_suggestions, prompt_dir_for_version, snapshot_prompts
from llmcoder.run import assembled_prompt, load_spec, write_manifest
from tests.fakes import web_client, write_csv

MODEL = "claude-haiku-5-5"
FILES = {"role.txt": "Role.", "context.txt": "Ctx.", "classificationTask.txt": "Task.",
         "constraints.txt": "You MUST answer.\nNEVER guess.\nBe kind.", "format.txt": "Format.\n",
         "fewShot.txt": "Shots."}
RUN = ["--model", MODEL, "--strategy", "zero-shot"]


def _prompts(path):
    path.mkdir(parents=True, exist_ok=True)
    for name, text in FILES.items():
        (path / name).write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def started(monkeypatch):
    seen = []
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    monkeypatch.setattr(cli, "start_background", lambda spec_path, env: seen.append(spec_path) or 1)
    return seen


@pytest.fixture
def proj(tmp_path):
    csv = write_csv(tmp_path / "src")
    p = tmp_path / "proj"
    assert cli.main(["init", str(p), "--csv", str(csv), "--message-col", "msg",
                     "--prompts", str(_prompts(tmp_path / "pr")), "--labels", "a,b"]) == 0
    assert cli.main(["pii", str(p)]) == 0
    return p


def _suggestions(proj, model=MODEL):
    cfg = load_project(proj)
    sections = load_project_sections(proj, cfg)
    return review_prompt(assemble_prompt(sections, "zero-shot", order=CODE_ORDER), model=model,
                         strategy="zero-shot", sections=sections)


def _by_id(sugs):
    return {s.rule_id: s for s in sugs}


def test_snapshot_and_versions(proj):
    assert snapshot_prompts(proj) == 2
    assert load_project(proj)["prompt_version"] == 2
    for name, text in FILES.items():
        assert (proj / "prompts_history" / "v1" / name).read_bytes() == text.encode("utf-8")
    (proj / "prompts" / "role.txt").write_text("Changed.", encoding="utf-8")
    assert snapshot_prompts(proj) == 3
    assert (proj / "prompts_history" / "v2" / "role.txt").read_text(encoding="utf-8") == "Changed."
    assert (proj / "prompts_history" / "v1" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert prompt_dir_for_version(proj, None) == proj / "prompts"
    assert prompt_dir_for_version(proj, 1) == proj / "prompts_history" / "v1"
    with pytest.raises(FileNotFoundError, match=r"Available versions: 1, 2"):
        prompt_dir_for_version(proj, 9)


def test_suggestions_carry_before_after_only_for_mechanical_rules(proj):
    by = _by_id(_suggestions(proj))
    over = by["claude_overemphasis"]
    assert over.section == "constraints"
    assert over.before == "You MUST answer.\nNEVER guess." and over.after == "You must answer.\nnever guess."
    assert by["data_not_instructions"].before is None and by["data_not_instructions"].after is None
    gpt = _by_id(_suggestions(proj, model="gpt-6.2-sol"))["gpt_explicit_no_questions"]
    assert gpt.section == "format" and gpt.after.startswith(gpt.before) and "do not ask" in gpt.after.lower()


def test_apply_only_accepted(proj):
    sugs = _suggestions(proj)
    assert apply_suggestions(proj, sugs, []) == 1  # nothing accepted: nothing changes
    assert not (proj / "prompts_history").exists() and "prompt_version" not in load_project(proj)
    assert apply_suggestions(proj, sugs, ["claude_overemphasis"]) == 2
    assert (proj / "prompts" / "constraints.txt").read_text(encoding="utf-8") == \
        "You must answer.\nnever guess.\nBe kind."
    assert (proj / "prompts" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert (proj / "prompts_history" / "v1" / "constraints.txt").read_bytes() == FILES["constraints.txt"].encode()


def test_apply_rejects_advice_only_rule(proj):
    sugs = _suggestions(proj)
    with pytest.raises(ValueError, match="data_not_instructions"):
        apply_suggestions(proj, sugs, ["claude_overemphasis", "data_not_instructions"])
    with pytest.raises(ValueError, match="nope"):
        apply_suggestions(proj, sugs, ["nope"])
    assert not (proj / "prompts_history").exists()  # validated before anything was snapshotted
    assert (proj / "prompts" / "constraints.txt").read_bytes() == FILES["constraints.txt"].encode()


def test_paper_project_original_preserved(proj, started, capsys):
    originals = {n: (proj / "prompts" / n).read_bytes() for n in FILES}
    assert cli.main(["run", str(proj), *RUN]) == 0
    original_id = started[-1].parent.name

    assert cli.main(["prompt", "review", str(proj), "--model", MODEL]) == 0
    out = capsys.readouterr().out
    assert "claude_overemphasis" in out and "You MUST answer." in out and "You must answer." in out
    assert cli.main(["prompt", "review", str(proj), "--model", MODEL, "--apply", "claude_overemphasis"]) == 0
    assert "Prompt version 2 saved; the original is in prompts_history/v1/" in capsys.readouterr().out
    for n, data in originals.items():
        assert (proj / "prompts_history" / "v1" / n).read_bytes() == data  # byte for byte

    assert cli.main(["run", str(proj), *RUN]) == 0
    assert started[-1].parent.name != original_id
    assert cli.main(["run", str(proj), *RUN, "--prompt-version", "1"]) == 0
    assert started[-1].parent.name == original_id  # the id depends on the prompt text, not the version number
    assert json.loads(started[-1].read_text(encoding="utf-8"))["prompt_version"] == 1
    with pytest.raises(SystemExit, match="Available versions"):
        cli.main(["run", str(proj), *RUN, "--prompt-version", "7"])


def test_manifest_records_prompt_version(proj, started):
    assert cli.main(["run", str(proj), *RUN]) == 0
    spec = load_spec(started[-1])
    assert spec.prompt_version == 1
    manifest = json.loads(write_manifest(spec, started[-1].parent).read_text(encoding="utf-8"))
    assert manifest["prompt_version"] == 1 and len(manifest["prompt_sha256"]) == 64
    cli.main(["prompt", "review", str(proj), "--model", MODEL, "--apply", "claude_overemphasis"])
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert json.loads(started[-1].read_text(encoding="utf-8"))["prompt_version"] == 2


def test_old_run_keeps_its_prompt(proj, started):
    assert cli.main(["run", str(proj), *RUN]) == 0
    old = started[-1]
    before = assembled_prompt(load_spec(old))
    cli.main(["prompt", "review", str(proj), "--model", MODEL, "--apply", "claude_overemphasis"])
    assert "MUST" not in (proj / "prompts" / "constraints.txt").read_text(encoding="utf-8")
    assert assembled_prompt(load_spec(old)) == before and "You MUST answer." in before


def test_readme_command_pins_a_historical_version(proj, started):
    cli.main(["prompt", "review", str(proj), "--model", MODEL, "--apply", "claude_overemphasis"])
    assert cli.main(["run", str(proj), *RUN, "--prompt-version", "1"]) == 0
    readme = (proj / "README.md").read_text(encoding="utf-8")
    assert "--prompt-version 1" in readme
    sha = hashlib.sha256(assembled_prompt(load_spec(started[-1])).encode()).hexdigest()[:12]
    assert sha in readme


def test_saving_the_task_file_counts_as_regenerating_for_a_codebook_project(tmp_path, started):
    csv = write_csv(tmp_path / "src")
    cb = Codebook(categories=[Category(name="a", definition="A."), Category(name="b", definition="B.")])
    (tmp_path / "cb.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    p = tmp_path / "proj"
    assert cli.main(["init", str(p), "--csv", str(csv), "--message-col", "msg", "--from-codebook",
                     str(tmp_path / "cb.yaml"), "--prompts", str(_prompts(tmp_path / "pr"))]) == 0
    cli.main(["pii", str(p)])
    cb.categories[0].definition = "A, changed."
    (tmp_path / "cb2.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    assert cli.main(["codebook", "write", str(p), "--from", str(tmp_path / "cb2.yaml")]) == 0
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN])
    c = web_client(p)  # an unrelated edit does not clear the stale check
    assert c.post("/prompts/save", data={"section_role": "Other role."}).status_code == 200
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN])
    r = c.post("/prompts/save", data={"section_classification": "Task, tweaked."})  # saving alone never clears it
    assert r.status_code == 200
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN])
    r = c.post("/prompts/save", data={"section_classification": "Task, matching the new codebook.",
                                      "matches_codebook": "1"})
    assert r.status_code == 200 and "matching the current codebook" in r.text
    assert cli.main(["run", str(p), *RUN]) == 0
    # the old version's own marker still says it was written for the old codebook
    with pytest.raises(SystemExit, match="Prompt version 1 is stale"):
        cli.main(["run", str(p), *RUN, "--prompt-version", "1"])


# ------------------------------------------------------------------ web
def test_web_prompt_save_requires_csrf(proj):
    from llmcoder.web import create_app
    app = create_app(proj, port=8765)
    bare = TestClient(app, base_url="http://127.0.0.1:8765")
    assert bare.post("/prompts/save", data={"section_role": "Hacked."}).status_code == 403
    assert (proj / "prompts" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert not (proj / "prompts_history").exists()
    r = bare.post("/prompts/save", data={"csrf_token": app.state.csrf_token, "section_role": "New role."})
    assert r.status_code == 200
    assert (proj / "prompts" / "role.txt").read_text(encoding="utf-8") == "New role."
    assert (proj / "prompts_history" / "v1" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert load_project(proj)["prompt_version"] == 2


def test_web_prompt_save_without_changes_makes_no_version(proj):
    c = web_client(proj)
    data = {"section_role": "Role.", "section_constraints": FILES["constraints.txt"]}
    assert c.post("/prompts/save", data=data).status_code == 200
    assert not (proj / "prompts_history").exists()


def test_web_prompt_editor_rejects_unknown_file(proj, tmp_path):
    c = web_client(proj)
    for field in ("section_../../evil", "section_secrets", "filename", "path"):
        assert c.post("/prompts/save", data={field: "x"}).status_code == 400, field
    assert not (proj / "prompts_history").exists()
    assert not (tmp_path / "evil.txt").exists()
    page = c.get("/codebook").text
    assert 'name="section_role"' in page and 'name="section_few_shot_cot"' in page


def test_web_apply_accepted_suggestions(proj):
    c = web_client(proj)
    r = c.post("/codebook/review-prompt", data={"model": MODEL, "strategy": "zero-shot"})
    assert r.status_code == 200 and 'name="accept"' in r.text and "You must answer." in r.text
    r = c.post("/prompts/apply", data={"model": MODEL, "strategy": "zero-shot", "accept": ["claude_overemphasis"]})
    assert r.status_code == 200
    assert "must answer" in (proj / "prompts" / "constraints.txt").read_text(encoding="utf-8")
    r = c.post("/prompts/apply", data={"model": MODEL, "strategy": "zero-shot", "accept": ["data_not_instructions"]})
    assert r.status_code == 400


@pytest.fixture
def cb_proj(tmp_path):
    csv = write_csv(tmp_path / "src", ["alpha beta gamma", "second one", "third"])
    cb = Codebook(categories=[Category(name="a", definition="A."), Category(name="b", definition="B.")])
    (tmp_path / "cb.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    p = tmp_path / "proj"
    assert cli.main(["init", str(p), "--csv", str(csv), "--message-col", "msg",
                     "--from-codebook", str(tmp_path / "cb.yaml")]) == 0
    return p


def test_web_examples_editor_validates_excerpt(cb_proj):
    c = web_client(cb_proj)
    base = {"ex_category": ["a"], "ex_row_id": ["0"]}
    r = c.post("/codebook/examples", data={**base, "ex_text": ["not in the message"]})
    assert r.status_code == 400 and "not in the message" in r.text and "row 0" in r.text
    r = c.post("/codebook/examples", data={"ex_category": ["a"], "ex_row_id": ["99"], "ex_text": ["x"]})
    assert r.status_code == 400 and "99" in r.text
    r = c.post("/codebook/examples", data={"ex_category": ["zzz"], "ex_row_id": ["0"], "ex_text": ["alpha"]})
    assert r.status_code == 400
    assert load_codebook(cb_proj).version == 1 and not load_codebook(cb_proj).categories[0].examples

    r = c.post("/codebook/examples", data={**base, "ex_text": ["beta gam"]})
    assert r.status_code == 200
    cb = load_codebook(cb_proj)
    assert cb.version == 2 and cb.categories[0].examples == [Example(text="beta gam", row_id=0)]
    assert (cb_proj / "codebook_history" / "codebook_v1.yaml").exists()

    r = c.post("/codebook/examples", data={})  # every row removed
    assert r.status_code == 200 and not load_codebook(cb_proj).categories[0].examples
    assert load_codebook(cb_proj).version == 3


def test_web_examples_editor_checks_the_sendable_text(cb_proj):
    cfg = load_project(cb_proj)
    sendable = cb_proj / "data" / "sendable.csv"
    df = pd.read_csv(sendable)
    df.loc[0, "msg"] = "alpha [NAME] gamma"
    df.to_csv(sendable, index=False, encoding="utf-8")
    cfg["pii"] = {**cfg["pii"], "masked": True}
    save_project(cb_proj, cfg)
    c = web_client(cb_proj)
    ok = {"ex_category": ["a"], "ex_row_id": ["0"], "ex_text": ["alpha [NAME]"]}
    assert c.post("/codebook/examples", data=ok).status_code == 200
    assert c.post("/codebook/examples", data={**ok, "ex_text": ["alpha beta"]}).status_code == 400


def _stale_codebook_project(tmp_path):
    csv = write_csv(tmp_path / "src")
    cb = Codebook(categories=[Category(name="a", definition="A."), Category(name="b", definition="B.")])
    (tmp_path / "cb.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    pr = _prompts(tmp_path / "pr")
    (pr / "classificationTask.txt").write_text("Task. You MUST label.", encoding="utf-8")
    p = tmp_path / "proj"
    assert cli.main(["init", str(p), "--csv", str(csv), "--message-col", "msg", "--from-codebook",
                     str(tmp_path / "cb.yaml"), "--prompts", str(pr)]) == 0
    cli.main(["pii", str(p)])
    cb.categories[0].definition = "A, changed."
    (tmp_path / "cb2.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    assert cli.main(["codebook", "write", str(p), "--from", str(tmp_path / "cb2.yaml")]) == 0
    return p


def test_applying_a_suggestion_does_not_clear_the_stale_check(tmp_path, started):
    p = _stale_codebook_project(tmp_path)
    assert cli.main(["prompt", "review", str(p), "--model", MODEL, "--apply", "claude_overemphasis"]) == 0
    assert "You must label." in (p / "prompts" / "classificationTask.txt").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN])


def test_prompt_version_on_a_stale_codebook_project_needs_the_override(tmp_path, started):
    p = _stale_codebook_project(tmp_path)
    snapshot_prompts(p)
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN, "--prompt-version", "1"])
    marker = load_project(p)["prompts_codebook_sha256"]
    assert cli.main(["run", str(p), *RUN, "--prompt-version", "1", "--use-existing-prompts"]) == 0
    assert load_project(p)["prompts_codebook_sha256"] == marker  # the current prompts/ were not marked fresh
    with pytest.raises(SystemExit, match="stale"):
        cli.main(["run", str(p), *RUN])


def test_snapshot_is_atomic_and_leaves_no_temp_folder(proj):
    snapshot_prompts(proj)
    assert sorted(d.name for d in (proj / "prompts_history").iterdir()) == ["v1"]
    (proj / "prompts_history" / ".tmp-v2").mkdir()  # a leftover from a crash is ignored and replaced
    (proj / "prompts_history" / ".tmp-v2" / "junk.txt").write_text("x")
    assert snapshot_prompts(proj) == 3
    assert sorted(d.name for d in (proj / "prompts_history").iterdir()) == ["v1", "v2"]
    assert not (proj / "prompts_history" / "v2" / "junk.txt").exists()


def test_rewrite_never_touches_example_text(proj):
    (proj / "prompts" / "constraints.txt").write_text("Be kind.", encoding="utf-8")
    (proj / "prompts" / "fewShot.txt").write_text('Example: "You MUST NEVER"', encoding="utf-8")
    sug = _by_id(review_prompt(assemble_prompt(load_project_sections(proj, load_project(proj)), "few-shot",
                                               order=CODE_ORDER), model=MODEL, strategy="few-shot",
                               sections=load_project_sections(proj, load_project(proj))))
    assert sug["claude_overemphasis"].before is None  # flagged as advice, nothing to rewrite mechanically


def test_web_apply_and_examples_require_csrf(proj, cb_proj):
    from llmcoder.web import create_app
    for project, route, data in ((proj, "/prompts/apply", {"model": MODEL, "accept": ["claude_overemphasis"]}),
                                 (cb_proj, "/codebook/examples", {})):
        before = (project / "prompts" / "constraints.txt").read_bytes() if project is proj else None
        bare = TestClient(create_app(project, port=8765), base_url="http://127.0.0.1:8765")
        assert bare.post(route, data=data).status_code == 403
        if project is proj:
            assert (project / "prompts" / "constraints.txt").read_bytes() == before
            assert not (project / "prompts_history").exists()


def test_web_apply_reports_os_errors_without_a_traceback(proj, monkeypatch):
    import llmcoder.web.app as webapp

    def boom(*a, **k):
        raise PermissionError("locked by sync key=sk-abcdef123456")
    monkeypatch.setattr(webapp, "apply_suggestions", boom)
    r = web_client(proj).post("/prompts/apply", data={"model": MODEL, "accept": ["claude_overemphasis"]})
    assert r.status_code == 400 and "locked by sync" in r.text and "sk-abcdef" not in r.text


def test_web_examples_editor_keeps_text_only_examples(cb_proj):
    cb = load_codebook(cb_proj)
    cb.categories[0].examples = [Example(text="free text, no row")]
    from llmcoder.codebook import write_codebook
    write_codebook(cb_proj, cb)
    c = web_client(cb_proj)
    assert "free text, no row" in c.get("/codebook").text
    r = c.post("/codebook/examples", data={"ex_category": ["a"], "ex_row_id": [""], "ex_text": ["free text, no row"]})
    assert r.status_code == 200
    assert load_codebook(cb_proj).categories[0].examples == [Example(text="free text, no row")]


def test_web_examples_text_only_pii_refused(cb_proj):
    c = web_client(cb_proj)
    r = c.post("/codebook/examples", data={"ex_category": ["a"], "ex_row_id": [""],
                                           "ex_text": ["write to jane.doe@example.org now"]})
    assert r.status_code == 400 and "an email address" in r.text and "jane.doe" not in r.text
    r = c.post("/codebook/examples", data={"ex_category": ["a"], "ex_row_id": [""],
                                           "ex_text": ["call 300 123 4567"]})
    assert r.status_code == 400 and "a phone number" in r.text and "4567" not in r.text
    assert load_codebook(cb_proj).version == 1 and not load_codebook(cb_proj).categories[0].examples
    r = c.post("/codebook/examples", data={"ex_category": ["a"], "ex_row_id": [""], "ex_text": ["let us split evenly"]})
    assert r.status_code == 200
    assert load_codebook(cb_proj).categories[0].examples == [Example(text="let us split evenly")]


def _spec_text(spec_path):
    return load_spec(spec_path).sections


def test_hand_edit_after_a_run_freezes_the_billed_text(proj, started, capsys):
    assert cli.main(["run", str(proj), *RUN]) == 0
    first = _spec_text(started[-1])
    (proj / "prompts" / "role.txt").write_text("Hand edited.", encoding="utf-8")
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 2
    assert _spec_text(started[-1]).role == "Hand edited."
    assert (proj / "prompts_history" / "v1" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert "edited outside" in capsys.readouterr().err
    assert cli.main(["run", str(proj), *RUN, "--prompt-version", "1"]) == 0
    assert _spec_text(started[-1]) == first


def test_pinning_the_current_version_after_a_hand_edit_gives_the_billed_text(proj, started):
    assert cli.main(["run", str(proj), *RUN]) == 0
    first = _spec_text(started[-1])
    (proj / "prompts" / "role.txt").write_text("Hand edited.", encoding="utf-8")
    assert cli.main(["run", str(proj), *RUN, "--prompt-version", "1"]) == 0
    assert _spec_text(started[-1]) == first


def test_hand_edit_without_runs_keeps_the_version(proj, started):
    (proj / "prompts" / "role.txt").write_text("Hand edited.", encoding="utf-8")
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 1
    assert not (proj / "prompts_history").exists()


def test_editor_save_then_run_does_not_bump_again(proj, started):
    from llmcoder.prompt_versions import write_sections
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert write_sections(proj, {"role": "Saved in editor."}) == 2
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 2
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 2


def test_editor_save_after_a_hand_edit_bump_keeps_numbers_aligned(proj, started):
    from llmcoder.prompt_versions import write_sections
    assert cli.main(["run", str(proj), *RUN]) == 0
    (proj / "prompts" / "role.txt").write_text("Hand edited.", encoding="utf-8")
    assert write_sections(proj, {"context": "New ctx."}) == 3
    assert (proj / "prompts_history" / "v1" / "role.txt").read_text(encoding="utf-8") == "Role."
    assert (proj / "prompts_history" / "v2" / "role.txt").read_text(encoding="utf-8") == "Hand edited."
    assert (proj / "prompts_history" / "v2" / "context.txt").read_text(encoding="utf-8") == "Ctx."


def test_repeated_runs_without_edits_never_bump(proj, started):
    for strategy in ("zero-shot", "few-shot", "zero-shot"):
        assert cli.main(["run", str(proj), "--model", MODEL, "--strategy", strategy]) == 0
    assert load_spec(started[-1]).prompt_version == 1
    assert not (proj / "prompts_history").exists()


def test_old_spec_missing_newer_section_keys_does_not_bump(proj, started):
    assert cli.main(["run", str(proj), *RUN]) == 0
    data = json.loads(started[-1].read_text(encoding="utf-8"))
    for key in ("zero_shot_cot", "few_shot_cot"):
        data["sections"].pop(key, None)
    started[-1].write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["run", str(proj), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 1


def test_codebook_built_task_never_bumps(tmp_path, started):
    csv = write_csv(tmp_path / "src")
    cb = Codebook(categories=[Category(name="a", definition="A."), Category(name="b", definition="B.")])
    (tmp_path / "cb.yaml").write_text(yaml.safe_dump(to_dict(cb), sort_keys=False), encoding="utf-8")
    p = tmp_path / "proj"
    assert cli.main(["init", str(p), "--csv", str(csv), "--message-col", "msg", "--from-codebook",
                     str(tmp_path / "cb.yaml")]) == 0
    cli.main(["pii", str(p)])
    (p / "prompts").mkdir(exist_ok=True)
    for strategy in ("zero-shot", "zero-shot"):
        assert cli.main(["run", str(p), "--model", MODEL, "--strategy", strategy]) == 0
    (p / "prompts" / "role.txt").write_text("Role from a file.", encoding="utf-8")
    assert cli.main(["run", str(p), *RUN]) == 0
    assert load_spec(started[-1]).prompt_version == 1
