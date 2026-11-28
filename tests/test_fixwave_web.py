"""C2 (host/origin/CSRF), C3 (shared run guards), I1 (path traversal), I4 (redaction) for the web workbench."""
import hashlib
import re

import pytest
from fastapi.testclient import TestClient

from llmcoder.batch import BatchEstimate
from llmcoder.project import load_project, save_project, scan_project
from llmcoder.web import app as webapp
from tests.fakes import web_client
from tests.test_web import web_project  # noqa: F401  (fixture: project with two seeded runs)

PORT = 8765
RUN_FORM = {"model": "claude-haiku-5-5", "strategy": "few-shot", "runs_count": "1"}


def _digest(path):
    return hashlib.sha256((path / "project.yaml").read_bytes()).hexdigest()


# ---------------------------------------------------------------- C2
def test_foreign_host_is_refused(web_project):
    client = web_client(web_project)
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example:8765"}).status_code == 403
    assert client.get("/", headers={"Host": "127.0.0.1:9999"}).status_code == 403  # wrong port
    for host in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765"):
        assert client.get("/", headers={"Host": host}).status_code == 200


def test_post_with_foreign_origin_or_referer_is_refused(web_project):
    client = web_client(web_project)
    assert client.post("/data/pii-scan", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/data/pii-scan", headers={"Origin": "null"}).status_code == 403
    assert client.post("/data/pii-scan", headers={"Referer": "https://evil.example/x"}).status_code == 403
    assert load_project(web_project)["pii"]["scanned"] is False


def test_post_without_token_is_refused_and_with_token_works(web_project):
    app = webapp.create_app(web_project, port=PORT)
    bare = TestClient(app, base_url=f"http://127.0.0.1:{PORT}")
    assert bare.post("/data/pii-scan").status_code == 403
    assert bare.post("/data/pii-scan", headers={"X-CSRF-Token": "wrong"}).status_code == 403
    assert load_project(web_project)["pii"]["scanned"] is False
    ok = bare.post("/data/pii-scan", headers={"X-CSRF-Token": app.state.csrf_token,
                                              "Origin": f"http://127.0.0.1:{PORT}"})
    assert ok.status_code == 200
    assert load_project(web_project)["pii"]["scanned"] is True


def test_token_is_embedded_in_pages_and_plain_forms_post_with_the_form_field(web_project):
    app = webapp.create_app(web_project, port=PORT)
    bare = TestClient(app, base_url=f"http://127.0.0.1:{PORT}")
    token = app.state.csrf_token
    page = bare.get("/export").text
    assert 'hx-headers=\'{"X-CSRF-Token": "' + token + '"}\'' in page
    assert page.count('name="csrf_token" value="' + token + '"') == 3  # the three plain forms
    r = bare.post("/export/paper-layout", data={"csrf_token": token, "run_id": "nope", "results_root": "x"})
    assert r.status_code == 400  # past the CSRF guard (the run does not exist)
    assert bare.post("/export/paper-layout", data={"run_id": "nope"}).status_code == 403


def test_two_apps_have_different_tokens(web_project):
    a, b = webapp.create_app(web_project), webapp.create_app(web_project)
    assert a.state.csrf_token != b.state.csrf_token


def test_get_routes_do_not_change_state(web_project):
    client = web_client(web_project)
    before = _digest(web_project)
    for path in ("/", "/codebook", "/runs", "/runs/fragment", "/agreement", "/review", "/export"):
        assert client.get(path).status_code == 200
    assert _digest(web_project) == before
    assert not (web_project / "exports").exists()


# ---------------------------------------------------------------- C3
@pytest.fixture
def run_env(web_project, monkeypatch):
    scan_project(web_project)
    cfg = load_project(web_project)
    cfg["pii"]["accepted"] = True
    save_project(web_project, cfg)
    calls = {"submit": [], "start": []}
    monkeypatch.setattr(webapp, "get_key", lambda provider: "sk-test-not-real")
    monkeypatch.setattr(webapp, "sdk_client", lambda provider, key: "client")
    monkeypatch.setattr(webapp, "submit_batch", lambda spec, t, client: calls["submit"].append(t) or "b1")
    monkeypatch.setattr(webapp, "start_background", lambda path, env: calls["start"].append(path) or 4242)
    return web_project, calls


def test_web_batch_with_cap_below_estimate_never_submits(run_env):
    proj, calls = run_env
    r = web_client(proj).post("/runs/start", data={**RUN_FORM, "batch": "1", "cap_usd": "0.0001"})
    assert r.status_code == 400
    assert "exceeds the cap" in r.text and "Nothing was submitted" in r.text
    assert calls["submit"] == [] and calls["start"] == []
    new_runs = [p for p in (proj / "runs").iterdir() if p.name not in ("run_a", "run_b")]
    assert new_runs == []  # nothing was written either


def test_web_batch_max_above_cap_needs_confirm_box(run_env, monkeypatch):
    proj, calls = run_env
    monkeypatch.setattr("llmcoder.preflight.estimate_batch", lambda spec, **kw: BatchEstimate(
        estimated_usd=1.0, max_usd=10.0, expected_output_tokens=10, output_source="measured",
        max_tokens=100, rows=3))
    client = web_client(proj)
    data = {**RUN_FORM, "batch": "1", "cap_usd": "5"}
    r = client.post("/runs/start", data=data)
    assert r.status_code == 400 and "confirm" in r.text and calls["submit"] == []
    shown = client.post("/runs/estimate", data=data)
    assert "maximum possible" in shown.text and "$10.0000" in shown.text and "confirm" in shown.text
    ok = client.post("/runs/start", data={**data, "confirm": "1"})
    assert ok.status_code == 200 and "Started" in ok.text
    assert calls["submit"] == [None]


def test_web_online_run_respects_the_pii_gate(web_project, monkeypatch):
    scan_project(web_project)  # one email hit, not accepted
    started = []
    monkeypatch.setattr(webapp, "get_key", lambda provider: "sk-test-not-real")
    monkeypatch.setattr(webapp, "start_background", lambda path, env: started.append(path) or 1)
    r = web_client(web_project).post("/runs/start", data=RUN_FORM)
    assert r.status_code == 400 and "personal-data" in r.text
    assert started == []


def test_web_online_run_starts_when_guards_pass(run_env):
    proj, calls = run_env
    r = web_client(proj).post("/runs/start", data=RUN_FORM)
    assert r.status_code == 200 and "PID 4242" in r.text
    assert len(calls["start"]) == 1 and calls["start"][0].name == "spec.json"


def test_web_refuses_second_start_while_run_is_locked(run_env):
    from llmcoder.run import acquire_lock
    proj, calls = run_env
    client = web_client(proj)
    client.post("/runs/start", data=RUN_FORM)
    spec_dir = calls["start"][0].parent
    with acquire_lock(spec_dir):
        r = client.post("/runs/start", data=RUN_FORM)
    assert r.status_code == 400 and "already in progress" in r.text
    assert len(calls["start"]) == 1


# ---------------------------------------------------------------- I1
def test_traversal_run_ids_are_refused(web_project, tmp_path):
    client = web_client(web_project)
    for bad in ("../../x", "..", "../Other", "a/b", "run_a/../run_b", "C:\\x", "nonexistent"):
        r = client.post("/export/paper-layout", data={"run_id": bad, "results_root": str(tmp_path / "out")})
        assert r.status_code == 400, bad
        r = client.post("/export/replication", data={"runs": bad, "items": "labels"})
        assert r.status_code == 400, bad
        r = client.post("/export/coded-csv", data={"runs": bad})
        assert r.status_code == 400, bad
    assert not (tmp_path / "out").exists()


def test_results_root_inside_runs_or_data_is_refused_and_overwrite_needs_checkbox(web_project, tmp_path):
    client = web_client(web_project)
    for inside in (web_project / "runs" / "run_a", web_project / "data", web_project / "runs"):
        r = client.post("/export/paper-layout", data={"run_id": "run_a", "results_root": str(inside)})
        assert r.status_code == 400 and "Refusing" in r.text
    r = client.post("/export/paper-layout", data={"run_id": "run_a", "results_root": "relative/dir"})
    assert r.status_code == 400

    root = tmp_path / "exp"
    form = {"run_id": "run_a", "results_root": str(root), "project_name": "p"}
    assert client.post("/export/paper-layout", data=form).status_code == 200
    # a destination file that does not come from this run is not replaced without the overwrite box
    dest = next(root.rglob("results_line*_modeuser.csv"))
    (dest.parent / ".llmcoder_export.json").unlink()
    dest.write_text("precious", encoding="utf-8")
    r = client.post("/export/paper-layout", data=form)
    assert r.status_code == 400 and "Nothing was exported" in r.text
    assert dest.read_text(encoding="utf-8") == "precious"
    assert client.post("/export/paper-layout", data={**form, "overwrite": "1"}).status_code == 200
    assert dest.read_text(encoding="utf-8") != "precious"


# ---------------------------------------------------------------- I4
def test_web_error_text_is_redacted_and_truncated(run_env, monkeypatch):
    proj, _ = run_env

    def boom(provider):
        raise RuntimeError("upstream said ?key=AIzaSECRETVALUE and sk-ant-abcdef123456 " + "x" * 800)

    monkeypatch.setattr(webapp, "get_key", boom)
    r = web_client(proj).post("/runs/start", data=RUN_FORM)
    assert r.status_code == 400
    assert "AIzaSECRETVALUE" not in r.text and "sk-ant-abcdef123456" not in r.text
    body = re.search(r'alert--danger">(.*?)</div>', r.text, re.S).group(1)
    assert len(body) <= 330
