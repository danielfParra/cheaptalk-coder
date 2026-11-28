"""Minor review findings: M1 online estimate, M2 --exclude-run gaps, M3 measured tokens, M4 PII acceptance,
M5 web counts sendable rows, M8 zip without local paths, M9 gate before group values."""
import io
import json
import zipfile

import pytest

from llmcoder import cli
from llmcoder.batch import estimate_batch, measured_output_tokens
from llmcoder.catalog import GenerationConfig
from llmcoder.dataset import load_dataset
from llmcoder.pii import PiiHit
from llmcoder.project import apply_pii_actions, init_project, load_project, save_project, scan_project
from llmcoder.prompt import load_prompt_dir
from llmcoder.results import ResultFile, make_row, result_filename
from llmcoder.review import export_replication_package
from llmcoder.run import RunSpec, acquire_lock, run_dir, save_spec
from llmcoder.subset import coded_row_ids_for_exclude
from tests.fakes import web_client, write_csv, write_prompts
from tests.test_batch_estimate import _add_prior_run, _init_ready
from tests.test_web import web_project  # noqa: F401


# ---------------------------------------------------------------- M1
def test_online_estimate_subtracts_rows_done_in_the_online_file(tmp_path):
    csv = write_csv(tmp_path / "src", ["uno", "dos", "tres"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", None, ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    ds = load_dataset(csv, "msg", None, ["subj"])
    spec = RunSpec(proj, ds, load_prompt_dir(proj / "prompts"), "few-shot", ["a", "b"],
                   GenerationConfig("claude-haiku-5-5", "low", "adaptive", 8192), [None], batch=False)
    full = estimate_batch(spec, batch=False)
    assert full.rows == 3
    rf = ResultFile(run_dir(spec) / result_filename(None, batch=False), ["a", "b"], ["subj"])
    rf.append([make_row({"a": 1, "b": 0}, ds.rows[i], ["subj"]) for i in (0, 1)])
    resumed = estimate_batch(spec, batch=False)
    assert resumed.rows == 1 and resumed.estimated_usd == pytest.approx(full.estimated_usd / 3, rel=0.2)
    assert estimate_batch(spec, batch=True).rows == 3  # the batch file is separate
    assert estimate_batch(spec, batch=True).estimated_usd == pytest.approx(full.estimated_usd / 2)  # 50% rate


# ---------------------------------------------------------------- M2
def _two_temperature_run(tmp_path):
    csv = write_csv(tmp_path / "src", ["uno", "dos", "tres"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", None, ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    ds = load_dataset(csv, "msg", None, ["subj"])
    gen = cli.resolve_generation("claude-sonnet-4-6", None, None, [0, 1])
    spec = RunSpec(proj, ds, load_prompt_dir(proj / "prompts"), "few-shot", ["a", "b"], gen, [0, 1])
    d = run_dir(spec)
    save_spec(spec, d / "spec.json")
    for t, ids in ((0, (0, 1, 2)), (1, (0,))):
        rf = ResultFile(d / result_filename(t, batch=False), ["a", "b"], ["subj"])
        rf.append([make_row({"a": 1, "b": 0}, ds.rows[i], ["subj"]) for i in ids])
    return d


def test_exclude_run_needs_every_temperature_done(tmp_path):
    d = _two_temperature_run(tmp_path)
    assert coded_row_ids_for_exclude(d) == {0}  # rows 1, 2 failed or are missing at T=1: they stay in the rest-run


def test_exclude_run_refuses_a_run_that_is_still_running(tmp_path):
    d = _two_temperature_run(tmp_path)
    with acquire_lock(d):
        with pytest.raises(ValueError, match="still running"):
            coded_row_ids_for_exclude(d)
    assert coded_row_ids_for_exclude(d) == {0}


# ---------------------------------------------------------------- M3
def test_measured_output_tokens_match_strategy_structured_and_max_tokens(tmp_path):
    proj = _init_ready(tmp_path)
    _add_prior_run(proj, "pilot", coded_rows=25, output_tokens=1000)  # few-shot, structured False, 8192
    gen = GenerationConfig("claude-haiku-5-5", "medium", "adaptive", 8192)
    assert measured_output_tokens(proj, gen)[0] == 40
    assert measured_output_tokens(proj, gen, "few-shot", False)[0] == 40
    assert measured_output_tokens(proj, gen, "zero-shot-cot", False) is None
    assert measured_output_tokens(proj, gen, "few-shot", True) is None
    assert measured_output_tokens(proj, GenerationConfig("claude-haiku-5-5", "medium", "adaptive", 4096)) is None


# ---------------------------------------------------------------- M4
def test_acceptance_is_dropped_when_the_hits_change_even_with_the_same_count(tmp_path, monkeypatch):
    csv = write_csv(tmp_path / "src", ["a@b.com", "b", "c"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", None, [], write_prompts(tmp_path / "pr"), ["a", "b"])
    monkeypatch.setattr("llmcoder.project.scan", lambda texts: [PiiHit(0, "email", "a@b.com")])
    scan_project(proj)
    cfg = load_project(proj)
    cfg["pii"]["accepted"] = True
    save_project(proj, cfg)
    scan_project(proj)
    assert load_project(proj)["pii"]["accepted"] is True  # same hits: acceptance stays
    monkeypatch.setattr("llmcoder.project.scan", lambda texts: [PiiHit(1, "email", "x@y.org")])
    scan_project(proj)
    pii = load_project(proj)["pii"]
    assert pii["hits"] == 1 and pii["accepted"] is False  # one hit before, one now, but a different one


# ---------------------------------------------------------------- M5
def test_web_run_screen_counts_sendable_rows(web_project):
    apply_pii_actions(web_project, mask=True, exclude_rows=[1])
    html = web_client(web_project).get("/runs").text
    assert "Which rows to code (of 2)" in html  # the run form counts sendable rows (was a placeholder)


# ---------------------------------------------------------------- M8
def test_replication_zip_has_no_absolute_local_paths(web_project, tmp_path):
    out = export_replication_package(web_project, ["run_a"], ["manifests"], tmp_path / "rep.zip")
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "runs/run_a/spec.json" in names and "runs/run_a/manifest.json" in names
        blob = "".join(zf.read(n).decode("utf-8") for n in names)
        spec = json.loads(zf.read("runs/run_a/spec.json"))
        manifest = json.loads(zf.read("runs/run_a/manifest.json"))
    assert str(tmp_path) not in blob and "\\\\Users" not in blob and ":\\\\" not in blob
    assert spec["project_dir"] == "." and spec["dataset"]["source_path"] == "<redacted>"
    assert manifest["source_path"] == "<redacted>"
    assert spec["strategy"] == "few-shot"  # everything else is intact


# ---------------------------------------------------------------- M9
def test_create_run_checks_the_pii_gate_before_reading_group_values(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    csv = write_csv(tmp_path / "src", ["mail a@b.com", "b", "c"])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg",
              "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"])
    cli.main(["pii", str(proj)])
    with pytest.raises(SystemExit) as e:
        cli.main(["create", "run", str(proj), "--model", "claude-haiku-5-5", "--group-col", "no_such_column"])
    assert "personal-data" in str(e.value) and "not found" not in str(e.value)
