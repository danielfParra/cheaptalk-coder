"""Offline FastAPI + security + design-system tests for `llmcoder.web`."""
import io
import json
import re
import zipfile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from llmcoder.catalog import GenerationConfig
from llmcoder.codebook import Category, Codebook, load_codebook, write_codebook
from llmcoder.dataset import load_dataset
from llmcoder.project import init_project, load_project
from llmcoder.prompt import load_prompt_dir
from llmcoder.results import ResultFile, make_row, result_filename
from llmcoder.review import load_reviews
from llmcoder.run import RunSpec, save_spec, write_manifest
from llmcoder.web import create_app, serve
from tests.fakes import web_client, write_csv, write_prompts


@pytest.fixture
def web_project(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret-never-leak")
    csv = write_csv(tmp_path / "data_src", ["hola a@b.com", "propuesta 50/50", "tercer mensaje"])
    prompts = write_prompts(tmp_path / "prompts_src")
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], prompts, ["a", "b"])
    ds = load_dataset(csv, "msg", "game", ["subj"])
    sections = load_prompt_dir(prompts)
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive")

    # Seed two runs with a disagreement on row 1
    for rid, label_rows in [
        ("run_a", [(0, {"a": 1, "b": 0}), (1, {"a": 1, "b": 0}), (2, {"a": 0, "b": 1})]),
        ("run_b", [(0, {"a": 1, "b": 0}), (1, {"a": 0, "b": 1}), (2, {"a": 0, "b": 1})]),
    ]:
        rdir = proj / "runs" / rid
        rdir.mkdir(parents=True)
        sp = RunSpec(proj, ds, sections, "few-shot", ["a", "b"], gen, [None], run_label=rid)
        save_spec(sp, rdir / "spec.json")
        write_manifest(sp, rdir)
        rf = ResultFile(rdir / result_filename(None, batch=False), ["a", "b"], ["subj"])
        rf.append([make_row(lbl, ds.rows[i], ["subj"]) for i, lbl in label_rows])
        (rdir / "progress.json").write_text(json.dumps({"done": 3, "total": 3, "failed": 0}), encoding="utf-8")
        (rdir / "usage.json").write_text(json.dumps({"est_cost_usd": 0.0012}), encoding="utf-8")

    return proj


def test_serve_refuses_non_loopback_host(web_project):
    with pytest.raises(ValueError, match="non-loopback"):
        serve(web_project, host="0.0.0.0", open_browser=False)


def test_all_screens_serve_locally_without_external_requests_and_navigate(web_project):
    client = web_client(web_project)

    # Static assets are served by the app itself
    css_resp = client.get("/static/app.css")
    js_resp = client.get("/static/app.js")
    htmx_resp = client.get("/static/htmx.min.js")
    assert css_resp.status_code == 200 and js_resp.status_code == 200 and htmx_resp.status_code == 200
    assert len(htmx_resp.text) > 10_000

    assert css_resp.headers["content-type"].startswith("text/css") and len(css_resp.text) > 500
    assert "javascript" in js_resp.headers["content-type"]

    routes = [
        ("/", "Data"),
        ("/codebook", "Codebook"),
        ("/runs", "Runs"),
        ("/agreement", "Agreement"),
        ("/review", "Review"),
        ("/export", "Export"),
    ]
    for path, expected_nav in routes:
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed"
        html = resp.text
        # Strict zero-external-requests invariant (§5.9.4)
        assert not re.search(r"https?://", html), f"External URL found in {path}"
        # Never leak API key
        assert "sk-test-secret-never-leak" not in html
        # Navbar, skip link & current page indicator
        assert 'class="skip-link"' in html
        assert 'aria-label="Primary"' in html
        assert f'aria-current="page">{expected_nav}<' in html
        nav = re.search(r'<nav class="site-nav".*?</nav>', html, re.S).group(0)
        hrefs = re.findall(r'href="(/[^"]*)"', nav)
        assert len(hrefs) == 6
        for href in hrefs:
            assert client.get(href).status_code == 200, href


def test_screen_data_pii_and_instructions_flow(web_project):
    client = web_client(web_project)
    assert "hola a@b.com" in client.get("/").text

    # Scan detects the email hit
    scan_resp = client.post("/data/pii-scan")
    assert scan_resp.status_code == 200
    assert "a@b.com" in scan_resp.text
    assert load_project(web_project)["pii"]["hits"] == 1
    assert load_project(web_project)["pii"]["accepted"] is False

    # Acknowledge unlocks runs
    acc_resp = client.post("/data/pii-accept")
    assert acc_resp.status_code == 200
    assert load_project(web_project)["pii"]["accepted"] is True

    # Add instruction file
    inst_resp = client.post(
        "/data/instructions",
        data={"filename": "notes.md", "content": "Participants discuss coordination."},
    )
    assert inst_resp.status_code == 200
    assert (web_project / "instructions" / "notes.md").exists()


def test_screen_codebook_versioning_and_create_plan(web_project):
    client = web_client(web_project)
    r1 = client.post(
        "/codebook/save",
        data={
            "overlap": "multi_label",
            "created_by": "manual",
            "cat_name": ["a", "b"],
            "cat_def": ["Alpha def", "Beta def"],
            "cat_values": ["0, 1", "0, 1"],
            "rules_yaml": "",
        },
    )
    assert r1.status_code == 200
    assert load_codebook(web_project).version == 1

    # Saving v2 archives v1
    r2 = client.post(
        "/codebook/save",
        data={
            "overlap": "single_label",
            "created_by": "manual",
            "cat_name": ["a", "b"],
            "cat_def": ["Alpha v2", "Beta v2"],
            "cat_values": ["0, 1", "0, 1"],
            "rules_yaml": "",
        },
    )
    assert r2.status_code == 200
    assert load_codebook(web_project).version == 2
    assert (web_project / "codebook_history" / "codebook_v1.yaml").exists()

    # Invalid category name returns 400 with error banner
    bad = client.post(
        "/codebook/save",
        data={"overlap": "multi_label", "created_by": "manual", "cat_name": ["Bad Name"], "cat_def": ["x"], "cat_values": ["0,1"]},
    )
    assert bad.status_code == 400

    # Offline category creation plan works without API calls
    plan_resp = client.post("/codebook/create-plan", data={"max_input_tokens": "50000", "group_col": ""})
    assert plan_resp.status_code == 200
    assert "Single-pass" in plan_resp.text and "3 rows" in plan_resp.text


def test_screen_runs_estimate_data_panel_and_fragment(web_project):
    client = web_client(web_project)
    page = client.get("/runs")
    assert page.status_code == 200
    assert "Where your data goes" in page.text
    assert "Kept strictly on this machine" in page.text

    est = client.post(
        "/runs/estimate",
        data={"model": "claude-haiku-5-5", "strategy": "few-shot", "runs_count": "2", "batch": "1"},
    )
    assert est.status_code == 200
    assert "Estimated cost:" in est.text and "batch 50% rate" in est.text

    frag = client.get("/runs/fragment")
    assert frag.status_code == 200
    assert "run_a" in frag.text and "run_b" in frag.text


def test_screen_agreement_review_and_export(web_project):
    client = web_client(web_project)

    # Agreement screen & CSV save
    ag = client.get("/agreement")
    assert ag.status_code == 200
    assert "Krippendorff alpha" in ag.text
    ag_save = client.post("/agreement/save", data={"runs": ["run_a", "run_b"]})
    assert ag_save.status_code == 200
    assert (web_project / "agreement" / "agreement.csv").exists()

    # Flagged review shows row 1 disagreement and saves decision
    rev = client.get("/review")
    assert rev.status_code == 200
    assert "Row 1" in rev.text and "disagreement" in rev.text
    dec = client.post(
        "/review/decide",
        data={
            "row_id": "1",
            "action": "override",
            "label_a": "1",
            "label_b": "1",
            "note": "Both themes present",
            "runs": ["run_a", "run_b"],
        },
    )
    assert dec.status_code == 200
    assert "Reviewed (override)" in dec.text
    assert load_reviews(web_project)[1].labels == {"a": 1, "b": 1}

    # Export screen: replication checkboxes MUST start unchecked (§5.11.6)
    exp_page = client.get("/export").text
    rep_inputs = re.findall(r'<input[^>]*name="items"[^>]*>', exp_page)
    assert len(rep_inputs) == 9
    assert all("checked" not in inp for inp in rep_inputs)

    # Coded CSV download reflects review override
    csv_dl = client.post("/export/coded-csv", data={"runs": ["run_a", "run_b"], "apply_reviews": "1"})
    assert csv_dl.status_code == 200
    df = pd.read_csv(io.StringIO(csv_dl.text)).set_index("row_id")
    assert int(df.loc[1, "a"]) == 1 and int(df.loc[1, "b"]) == 1
    assert df.loc[1, "review_source"] == "review"

    # Empty replication checklist fails with 400
    empty_rep = client.post("/export/replication", data={"runs": ["run_a", "run_b"]})
    assert empty_rep.status_code == 400

    # Valid selective replication ZIP download
    zip_dl = client.post(
        "/export/replication",
        data={"items": ["labels", "reviews"], "runs": ["run_a", "run_b"]},
    )
    assert zip_dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_dl.content)) as zf:
        names = set(zf.namelist())
        assert "review.jsonl" in names
        assert "runs/run_a/results_line_tempdefault_modeuser.csv" in names
        assert "data/sendable.csv" not in names


# ---- Task 7: run form completeness (max tokens, expected output, subsets) and the IPv6 URL
def _capture_specs(monkeypatch):
    from llmcoder.web import app as webapp
    seen = {}
    real = webapp.estimate_specs

    def spy(specs, **kw):
        seen["specs"], seen["kw"] = specs, kw
        return real(specs, **kw)

    monkeypatch.setattr(webapp, "estimate_specs", spy)
    return seen


def test_web_run_max_tokens_reaches_spec(web_project, monkeypatch):
    seen = _capture_specs(monkeypatch)
    client = web_client(web_project)
    base = {"model": "claude-haiku-5-5", "strategy": "few-shot"}
    r = client.post("/runs/estimate", data={**base, "max_tokens": "4000", "expected_output_tokens": "120"})
    assert r.status_code == 200
    assert seen["specs"][0].generation.max_tokens == 4000
    assert seen["kw"]["expected_output_tokens"] == 120
    bad = client.post("/runs/estimate", data={**base, "max_tokens": "10"})
    assert bad.status_code == 400 and "256" in bad.text
    assert client.post("/runs/estimate", data={**base, "expected_output_tokens": "0"}).status_code == 400


def test_web_run_sample_matches_cli_ids(tmp_path, monkeypatch):
    from argparse import Namespace
    from llmcoder import cli
    from tests.test_subset import _init_project_with_strata
    proj, _ = _init_project_with_strata(tmp_path, n=40)
    cfg = load_project(proj)
    from llmcoder.project import load_sendable_dataset
    ds = load_sendable_dataset(proj, cfg)
    seen = _capture_specs(monkeypatch)
    client = web_client(proj)
    base = {"model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "sample", "sample_n": "9",
            "seed": "7", "stratify_col": "treat", "stratify_length": "1"}
    assert client.post("/runs/estimate", data=base).status_code == 200
    args = Namespace(rows=None, sample=9, seed=7, stratify="treat", stratify_length=True, exclude_run=None)
    cli_ids, _ = cli._select_subset(args, proj, cfg, ds)
    assert seen["specs"][0].row_ids == cli_ids and len(cli_ids) == 9
    # seed defaults to 42, as on the CLI
    client.post("/runs/estimate", data={**base, "seed": "", "stratify_col": "", "stratify_length": ""})
    want = cli._select_subset(Namespace(rows=None, sample=9, seed=42, stratify=None, stratify_length=False,
                                        exclude_run=None), proj, cfg, ds)[0]
    assert seen["specs"][0].row_ids == want


def test_web_run_rows_text(web_project, monkeypatch):
    seen = _capture_specs(monkeypatch)
    client = web_client(web_project)
    base = {"model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "rows"}
    assert client.post("/runs/estimate", data={**base, "rows_text": "2\n0\n"}).status_code == 200
    assert seen["specs"][0].row_ids == [0, 2] and seen["specs"][0].base_row_ids == [0, 2]
    bad = client.post("/runs/estimate", data={**base, "rows_text": "0\nabc"})
    assert bad.status_code == 400 and "abc" in bad.text
    assert client.post("/runs/estimate", data={**base, "rows_text": "99"}).status_code == 400
    assert client.post("/runs/estimate", data={**base, "rows_text": ""}).status_code == 400


def test_web_run_exclude_run_guard(web_project):
    bdir = web_project / "runs" / "run_a" / "batches"
    bdir.mkdir()
    (bdir / "b1.json").write_text(json.dumps({"batch_id": "b1", "status": "pending"}), encoding="utf-8")
    client = web_client(web_project)
    data = {"model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "exclude", "exclude_run": "run_a"}
    for route in ("/runs/estimate", "/runs/start"):
        r = client.post(route, data=data)
        assert r.status_code == 400 and "uncollected" in r.text
    gone = client.post("/runs/estimate", data={**data, "exclude_run": "nope"})
    assert gone.status_code == 400


def test_web_start_readme_reproduces_the_web_subset(tmp_path, monkeypatch):
    from llmcoder.web import app as webapp
    from tests.test_subset import _init_project_with_strata
    proj, _ = _init_project_with_strata(tmp_path, n=40)
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test")
    monkeypatch.setattr(webapp, "get_key", lambda _p: "sk-test")
    monkeypatch.setattr(webapp, "start_background", lambda *a, **k: 1)
    client = web_client(proj)
    r = client.post("/runs/start", data={
        "model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "sample", "sample_n": "5",
        "seed": "3", "stratify_col": "treat", "stratify_length": "1"})
    assert r.status_code == 200, r.text
    readme = (proj / "README.md").read_text(encoding="utf-8")
    assert "--sample 5 --seed 3 --stratify treat --stratify-length" in readme
    assert "--seed 42" not in readme


def test_runs_screen_shows_kept_columns_read_only(web_project):
    page = web_client(web_project).get("/runs")
    assert "subj" in page.text and "never sent" in page.text and "new project" in page.text
    for name in ("max_tokens", "expected_output_tokens", "subset_mode", "sample_n", "seed", "stratify_col",
                 "stratify_length", "rows_text", "exclude_run"):
        assert f'name="{name}"' in page.text


def test_serve_ipv6_url(web_project, monkeypatch):
    import threading
    import uvicorn
    from llmcoder.web import app as webapp
    opened = []
    monkeypatch.setattr(webapp.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)

    class Now:  # run the timer callback at once
        def __init__(self, _t, fn): self.fn = fn
        def start(self): self.fn()

    monkeypatch.setattr(threading, "Timer", Now)
    serve(web_project, host="::1", port=8123)
    serve(web_project, host="127.0.0.1", port=8123)
    assert opened == ["http://[::1]:8123/", "http://127.0.0.1:8123/"]


def _start_ready(monkeypatch, project):
    from llmcoder.project import apply_pii_actions
    from llmcoder.web import app as webapp
    apply_pii_actions(project, mask=True, exclude_rows=[])  # passes the personal-data gate
    monkeypatch.setattr(webapp, "get_key", lambda _p: "sk-test")
    started = []
    monkeypatch.setattr(webapp, "start_background", lambda *a, **k: started.append(a) or 1)
    return started


def test_web_run_page_shows_label_and_prompt_version_notices(web_project, monkeypatch):
    from llmcoder.web import app as webapp
    _start_ready(monkeypatch, web_project)
    data = {"model": "claude-haiku-5-5", "strategy": "few-shot", "runs_count": "1"}
    for route in ("/runs/estimate", "/runs/start"):
        for extra, status in (({}, 200), ({"max_tokens": "10"}, 400)):  # an error after the sync keeps the notices
            monkeypatch.setattr(webapp, "sync_prompt_version", lambda _p: "PROMPT <v2>")
            monkeypatch.setattr(webapp, "sync_label_keys", lambda _p: "LABELS changed")
            r = web_client(web_project).post(route, data={**data, **extra})
            assert r.status_code == status, r.text
            assert "PROMPT &lt;v2&gt;" in r.text and "LABELS changed" in r.text and r.text.count("alert--warn") == 2
    monkeypatch.setattr(webapp, "sync_prompt_version", lambda _p: None)
    monkeypatch.setattr(webapp, "sync_label_keys", lambda _p: None)
    assert "alert--warn" not in web_client(web_project).post("/runs/estimate", data=data).text


def _pilot(web_project, rows):
    """A finished pilot run that coded only `rows` of the 3-row project."""
    from llmcoder.project import load_sendable_dataset
    cfg = load_project(web_project)
    ds = load_sendable_dataset(web_project, cfg)
    spec = RunSpec(web_project, ds, load_prompt_dir(web_project / "prompts"), "few-shot", ["a", "b"],
                   GenerationConfig("claude-haiku-5-5", "low", "adaptive"), [None], run_label="pilot")
    rdir = web_project / "runs" / "pilot"
    rdir.mkdir(parents=True)
    save_spec(spec, rdir / "spec.json")
    rf = ResultFile(rdir / result_filename(None, batch=False), ["a", "b"], ["subj"])

    def add(ids):
        rf.append([make_row({"a": 1, "b": 0}, ds.rows[i], ["subj"]) for i in ids])

    add(rows)
    return add


def test_web_exclude_run_reuse_or_refuse(web_project, monkeypatch):
    started = _start_ready(monkeypatch, web_project)
    add = _pilot(web_project, [0])
    client = web_client(web_project)
    data = {"model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "exclude", "exclude_run": "pilot"}
    before = {p.name for p in (web_project / "runs").iterdir()}
    first = client.post("/runs/start", data=data)
    assert first.status_code == 200, first.text
    made = {p.name for p in (web_project / "runs").iterdir()} - before
    assert len(made) == 1
    (rid,) = made
    spec = json.loads((web_project / "runs" / rid / "spec.json").read_text(encoding="utf-8"))
    assert spec["row_ids"] == [1, 2] and spec["excluded_run"] == "pilot"
    # same state again: the frozen run is reused, no second run folder
    again = client.post("/runs/start", data=data)
    assert again.status_code == 200 and rid in again.text
    assert {p.name for p in (web_project / "runs").iterdir()} == before | made
    # the excluded run coded more rows since: refuse, naming the existing run
    add([1])
    for route in ("/runs/estimate", "/runs/start"):
        bad = client.post(route, data=data)
        assert bad.status_code == 400 and rid in bad.text and "second run" in bad.text
    assert {p.name for p in (web_project / "runs").iterdir()} == before | made


def test_web_rows_mode_readme_and_mode_mismatch(web_project, monkeypatch):
    _start_ready(monkeypatch, web_project)
    client = web_client(web_project)
    data = {"model": "claude-haiku-5-5", "strategy": "few-shot", "subset_mode": "rows", "rows_text": "2\n0"}
    r0 = client.post("/runs/start", data=data); assert r0.status_code == 200, r0.text
    (f,) = (web_project / "subsets").glob("rows-*.txt")
    assert f.read_text(encoding="utf-8").split() == ["0", "2"]
    assert f"--rows subsets/{f.name}" in (web_project / "README.md").read_text(encoding="utf-8")
    assert not (web_project / "subset_rows.txt").exists()
    # a different list gets its own file
    client.post("/runs/start", data={**data, "rows_text": "1"})
    assert len(list((web_project / "subsets").glob("rows-*.txt"))) == 2
    # a filled field with the subset left on All rows is refused, not ignored
    for extra in ({"sample_n": "2"}, {"rows_text": "1"}):
        r = client.post("/runs/estimate", data={"model": "claude-haiku-5-5", "strategy": "few-shot",
                                                "subset_mode": "none", **extra})
        assert r.status_code == 400 and "subset" in r.text


def test_coded_csv_download_excel_safe_checkbox(web_project, monkeypatch):
    import llmcoder.review as review
    import llmcoder.web.app as appmod

    seen = {}

    def spy(*a, **kw):
        seen.update(kw)
        return review.export_coded_csv(*a, **kw)

    monkeypatch.setattr(appmod, "export_coded_csv", spy)
    client = web_client(web_project)
    page = client.get("/export").text
    assert re.search(r'<input[^>]*name="excel_safe"[^>]*checked', page)
    client.post("/export/coded-csv", data={"runs": ["run_a"], "excel_safe": "1"})
    assert seen["excel_safe"] is True
    client.post("/export/coded-csv", data={"runs": ["run_a"]})
    assert seen["excel_safe"] is False


def test_masking_also_refreshes_the_preview_table(web_project):
    client = web_client(web_project)
    page = client.get("/").text
    assert 'id="preview-table"' in page and "a@b.com" in page and "hx-swap-oob" not in page
    client.post("/data/pii-scan")
    masked = client.post("/data/pii-mask").text
    panel, _, preview = masked.partition('id="preview-table"')
    assert 'id="pii-panel"' in panel
    assert preview.split(">", 1)[0].count('hx-swap-oob="true"') == 1  # htmx replaces the table already on the page
    assert "[REDACTED_EMAIL]" in preview and "a@b.com" not in masked
    assert "propuesta 50/50" in preview


def test_narrow_tables_stack_the_caption_too(web_project):
    css = web_client(web_project).get("/static/app.css").text
    narrow = css.split("@container (width < 600px)", 1)[1]
    selectors = narrow.split("{", 2)[1]
    assert "display: block" in narrow.split("{", 2)[2].split("}", 1)[0]
    assert ".table-wrapper caption" in selectors  # otherwise the caption shrinks to the width of its longest word
