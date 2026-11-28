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
