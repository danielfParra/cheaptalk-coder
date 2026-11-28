import json
import zipfile
from dataclasses import replace

from llmcoder.codebook import Category, Codebook, Rule, write_codebook
from llmcoder.providers import FatalError
from llmcoder.rawlog import STATUSES, row_status, run_codebook
from llmcoder.results import ResultFile, make_row
from llmcoder.review import REPLICATION_ITEMS, export_replication_package
from llmcoder.run import run_dir, run_online, save_spec
from tests.fakes import FakeProvider, ok
from tests.test_batch import FakeClaude, HAIKU, claude_ok, collect_batch, submit_batch
from tests.test_run import GOOD, KEYS, csv_rows, make_spec


def make_codebook(rules):
    return Codebook(categories=[Category("a", "A"), Category("b", "B")], rules=rules)


REQUIRES = [Rule(type="requires", child="a", parent="b")]  # GOOD ({"a": 1, "b": 0}) breaks this


def raw_lines(spec):
    path = run_dir(spec) / "raw_responses.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_statuses():
    assert STATUSES == ("ok", "rule_violation", "parse_error", "api_error")


def test_status_ok_without_codebook():
    assert row_status({"a": 1}, None, None) == ("ok", [])


def test_status_ok_codebook_without_rules():
    assert row_status({"a": 1, "b": 0}, make_codebook([]), None) == ("ok", [])


def test_status_rule_violation():
    status, violations = row_status({"a": 1, "b": 0}, make_codebook(REQUIRES), None)
    assert status == "rule_violation" and violations
    assert row_status({"a": 1, "b": 1}, make_codebook(REQUIRES), None) == ("ok", [])


def test_status_parse_and_api():
    assert row_status(None, None, "parse") == ("parse_error", [])
    assert row_status(None, make_codebook(REQUIRES), "api") == ("api_error", [])


def test_run_codebook_none_without_frozen_copy(tmp_path):
    assert run_codebook(tmp_path) is None


def test_run_online_writes_raw_lines(tmp_path):
    spec = make_spec(tmp_path, n=3, temps=(0,), workers=1)
    comps = [ok(GOOD), ok("no dict here"), FatalError("boom")]
    run_online(spec, FakeProvider(comps))
    lines = raw_lines(spec)
    assert [(x["row_id"], x["status"]) for x in lines] == [(0, "ok"), (1, "parse_error"), (2, "api_error")]
    assert lines[0]["raw"] == GOOD and lines[0]["input_tokens"] == 10 and lines[0]["output_tokens"] == 5
    assert lines[1]["raw"] == "no dict here" and lines[1]["input_tokens"] == 10
    assert lines[2]["input_tokens"] == 0 and lines[2]["batch"] is False
    assert all(x["ts"] and x["violations"] == [] for x in lines)


def test_run_online_rule_violation_still_in_csv(tmp_path):
    spec = make_spec(tmp_path, n=1, temps=(0,), workers=1)
    write_codebook(spec.project_dir, make_codebook(REQUIRES))
    save_spec(spec, run_dir(spec) / "spec.json")
    run_online(spec, FakeProvider([ok(GOOD)]))
    (line,) = raw_lines(spec)
    assert line["status"] == "rule_violation" and line["violations"]
    assert len(csv_rows(spec, "results_line_tempdefault_modeuser.csv")) == 1


def test_collect_batch_writes_raw_lines(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(1,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, 1, c)
    c.status = "ended"
    c._results = [claude_ok("t1_r0"), claude_ok("t1_r2", "not a dict"),
                  claude_ok("t1_r3", stop="max_tokens")]
    collect_batch(spec, bid, c)
    by_id = {x["row_id"]: x for x in raw_lines(spec)}
    assert {i: x["status"] for i, x in by_id.items()} == {0: "ok", 1: "api_error", 2: "parse_error",
                                                          3: "api_error", 4: "api_error"}
    assert by_id[0]["batch"] is True and by_id[0]["input_tokens"] == 100 and by_id[0]["output_tokens"] == 50
    assert by_id[2]["raw"] == "not a dict"


def test_result_csv_unchanged(tmp_path):
    spec = make_spec(tmp_path, n=1, temps=(0,), workers=1)
    run_online(spec, FakeProvider([ok(GOOD)]))
    expected = tmp_path / "expected.csv"
    row = spec.dataset.rows[0]
    ResultFile(expected, KEYS, spec.dataset.keep_cols).append(
        [make_row({"a": 1, "b": 0}, row, spec.dataset.keep_cols)])
    actual = run_dir(spec) / "results_line_tempdefault_modeuser.csv"
    assert actual.read_bytes() == expected.read_bytes()


def test_replication_includes_raw_responses_when_ticked(tmp_path):
    assert "raw_responses" in REPLICATION_ITEMS
    proj = tmp_path / "proj"
    (proj / "runs" / "r1").mkdir(parents=True)
    (proj / "project.yaml").write_text("label_keys: [a, b]\ncsv_sha256: x\n", encoding="utf-8")
    (proj / "runs" / "r1" / "raw_responses.jsonl").write_text('{"row_id": 0}\n', encoding="utf-8")
    with_raw = export_replication_package(proj, ["r1"], ["raw_responses"], tmp_path / "a.zip")
    with zipfile.ZipFile(with_raw) as zf:
        assert "runs/r1/raw_responses.jsonl" in zf.namelist()
    without = export_replication_package(proj, ["r1"], ["decisions"], tmp_path / "b.zip")
    with zipfile.ZipFile(without) as zf:
        assert "runs/r1/raw_responses.jsonl" not in zf.namelist()


def test_status_uses_frozen_codebook(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(1,), batch=True)
    write_codebook(spec.project_dir, make_codebook(REQUIRES))
    save_spec(spec, run_dir(spec) / "spec.json")  # freezes rules A next to the spec
    c = FakeClaude()
    bid = submit_batch(spec, 1, c)
    write_codebook(spec.project_dir, make_codebook([]))  # edit the project's codebook: row now valid
    c.status = "ended"
    c._results = [claude_ok("t1_r0")]
    collect_batch(spec, bid, c)
    by_id = {x["row_id"]: x for x in raw_lines(spec)}
    assert by_id[0]["status"] == "rule_violation"
    assert run_codebook(run_dir(spec)).rules == make_codebook(REQUIRES).rules
