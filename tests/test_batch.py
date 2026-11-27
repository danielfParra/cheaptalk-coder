import json
import re
from types import SimpleNamespace as NS

import pytest

from llmcoder import batch as batch_mod
from llmcoder.batch import (BatchNotReadyError, BatchPendingError, batch_status, collect_batch, submit_batch,
                            temp_to_id_token)
from llmcoder.catalog import GenerationConfig
from llmcoder.run import run_dir
from tests.test_run import GOOD, HAIKU, csv_rows, make_spec

GEMINI = GenerationConfig("gemini-3.6-flash", "low", "", 4096)
GPT = GenerationConfig("gpt-6.2-sol", "low", "", 4096)
CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# ---- fake SDK clients (same method paths as the real SDKs, no network) ----
class FakeClaude:
    def __init__(self, results=(), status="in_progress"):
        self.created, self.status, self._results = [], status, list(results)
        self.messages = NS(batches=NS(create=self._create, retrieve=self._retrieve, results=self._res))

    def _create(self, **kw):
        self.created.append(kw)
        self.n = getattr(self, "n", 0) + 1
        return NS(id=f"msgbatch_{self.n}")

    def _retrieve(self, batch_id):
        return NS(id=batch_id, processing_status=self.status)

    def _res(self, batch_id):
        return iter(self._results)


def claude_ok(custom_id, text=GOOD, stop="end_turn"):
    usage = NS(input_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=50)
    msg = NS(stop_reason=stop, usage=usage, model="m", content=[NS(type="text", text=text)])
    return NS(custom_id=custom_id, result=NS(type="succeeded", message=msg))


class FakeOpenAI:
    def __init__(self, output="", error="", status="in_progress"):
        self.uploads, self.created, self.status = [], [], status
        self.files_text = {"out1": output, "err1": error}
        self.files = NS(create=self._upload, content=lambda fid: NS(text=self.files_text[fid]))
        self.batches = NS(create=self._create, retrieve=self._retrieve)

    def _upload(self, file, purpose):
        self.uploads.append((file.read().decode("utf-8"), purpose))
        return NS(id="file_in")

    def _create(self, **kw):
        self.created.append(kw)
        return NS(id="batch_o1")

    def _retrieve(self, batch_id):
        return NS(id=batch_id, status=self.status, output_file_id="out1" if self.files_text["out1"] else None,
                  error_file_id="err1" if self.files_text["err1"] else None)


def openai_line(custom_id, text=GOOD):
    body = {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 0}}}
    return json.dumps({"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None})


class FakeGemini:
    def __init__(self, inline=(), file_text="", state="JOB_STATE_RUNNING"):
        self.created, self.uploads, self.state = [], [], state
        self.inline, self.file_text = list(inline), file_text
        self.batches = NS(create=self._create, get=self._get)
        self.files = NS(upload=self._upload, download=lambda file: self.file_text.encode("utf-8"))

    def _create(self, **kw):
        self.created.append(kw)
        return NS(name="batches/abc/def")

    def _upload(self, file, config=None):
        with open(file, encoding="utf-8") as f:
            self.uploads.append((f.read(), config))
        return NS(name="files/in1")

    def _get(self, name):
        dest = NS(inlined_responses=self.inline, file_name="files/out1" if self.file_text else None)
        return NS(name=name, state=NS(name=self.state), dest=dest)


def gemini_resp(text=GOOD):
    usage = NS(prompt_token_count=100, cached_content_token_count=0, candidates_token_count=50,
               thoughts_token_count=0)
    r = NS(candidates=[NS(finish_reason="STOP")], usage_metadata=usage, text=text, model_version="g")
    return NS(response=r, error=None)


def batch_files(spec):
    return sorted((run_dir(spec) / "batches").glob("*.json"))


def read_meta(spec):
    return json.loads(batch_files(spec)[0].read_text(encoding="utf-8"))


# ---- tests ----
def test_custom_id_pattern():
    assert temp_to_id_token(None) == "default"
    assert temp_to_id_token(0.1) == "0p1" and temp_to_id_token(-1) == "m1" and temp_to_id_token(1) == "1"


def test_claude_batch_request_shape(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(0.5,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, 0.5, c)
    assert bid == "msgbatch_1"
    reqs = c.created[0]["requests"]
    assert len(reqs) == 5
    assert all(CUSTOM_ID.match(r["custom_id"]) for r in reqs)
    assert reqs[0]["custom_id"] == "t0p5_r0" and set(reqs[0]) == {"custom_id", "params"}
    p = reqs[0]["params"]
    assert p["temperature"] == 0.5 and p["model"] == HAIKU.model
    assert p["system"][0]["cache_control"]["ttl"] == "1h"
    assert "message 0" in p["messages"][0]["content"]
    meta = read_meta(spec)
    assert meta["provider"] == "claude" and meta["temperature"] == 0.5 and meta["status"] == "pending"
    assert meta["rowmap"]["t0p5_r3"] == 3 and meta["batch_id"] == "msgbatch_1" and meta["submitted_utc"]


def test_openai_jsonl_lines(tmp_path):
    spec = make_spec(tmp_path, generation=GPT, temps=(0,), batch=True)
    c = FakeOpenAI()
    assert submit_batch(spec, 0, c) == "batch_o1"
    text, purpose = c.uploads[0]
    assert purpose == "batch"
    lines = [json.loads(x) for x in text.splitlines()]
    assert len(lines) == 5
    assert lines[1]["custom_id"] == "tdefault_r1" and lines[1]["method"] == "POST"
    assert lines[1]["url"] == "/v1/chat/completions" and lines[1]["body"]["model"] == GPT.model
    assert "temperature" not in lines[1]["body"]  # this model does not allow it
    assert c.created[0] == {"input_file_id": "file_in", "endpoint": "/v1/chat/completions",
                            "completion_window": "24h"}


def test_gemini_inline_and_file_threshold(tmp_path, monkeypatch):
    spec = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True)
    c = FakeGemini()
    bid = submit_batch(spec, None, c)
    assert bid == "batches/abc/def"
    kw = c.created[0]
    assert kw["model"] == GEMINI.model and len(kw["src"]) == 5 and not c.uploads
    assert set(kw["src"][0]) == {"contents", "config", "metadata"} and "message 0" in kw["src"][0]["contents"]
    f = batch_files(spec)[0]
    assert "/" not in f.name and json.loads(f.read_text(encoding="utf-8"))["batch_id"] == "batches/abc/def"
    # over the threshold: JSONL upload and the uploaded file name as src
    monkeypatch.setattr(batch_mod, "GEMINI_INLINE_MAX_BYTES", 100)
    spec2 = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True, run_label="run-2")
    c2 = FakeGemini()
    submit_batch(spec2, None, c2)
    assert c2.created[0]["src"] == "files/in1"
    lines = [json.loads(x) for x in c2.uploads[0][0].splitlines()]
    assert len(lines) == 5 and lines[0]["key"] == "tdefault_r0" and "request" in lines[0]


def test_refuse_duplicate_pending(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(0, 1), batch=True)
    c = FakeClaude()
    submit_batch(spec, 0, c)
    with pytest.raises(BatchPendingError):
        submit_batch(spec, 0, c)
    assert len(c.created) == 1
    c.created.clear()
    submit_batch(spec, 1, c)  # another temperature is fine
    assert len(c.created) == 1
    # `ended` (not yet collected) still blocks; failed/expired/collected may be resubmitted
    for status, blocked in [("pending", True), ("ended", True), ("failed", False), ("expired", False),
                            ("collected", False)]:
        for f in batch_files(spec):
            m = json.loads(f.read_text(encoding="utf-8"))
            if m["temperature"] == 0:
                m["status"] = status
                f.write_text(json.dumps(m), encoding="utf-8")
        c.created.clear()
        if blocked:
            with pytest.raises(BatchPendingError, match="collect"):
                submit_batch(spec, 0, c)
            assert not c.created
        else:
            submit_batch(spec, 0, c)
            assert len(c.created) == 1


def test_batch_status_mapping(tmp_path):
    spec = make_spec(tmp_path, generation=GPT, temps=(0,), batch=True)
    c = FakeOpenAI()
    bid = submit_batch(spec, 0, c)
    d = run_dir(spec)
    for sdk, want in [("validating", "pending"), ("in_progress", "pending"), ("completed", "ended"),
                      ("failed", "failed"), ("expired", "expired")]:
        c.status = sdk
        assert batch_status(d, bid, c) == want
        assert read_meta(spec)["status"] == want


def test_collect_maps_out_of_order_results(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(1,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, 1, c)
    c.status = "ended"
    c._results = [claude_ok("t1_r4", '{"a": 1, "b": 1}'), claude_ok("t1_r0"), claude_ok("t1_r2", "not a dict"),
                  NS(custom_id="t1_r1", result=NS(type="errored", error=NS(type="x"))),
                  claude_ok("t1_r3", stop="max_tokens")]
    s = collect_batch(spec, bid, c)
    assert s.done == 2 and set(s.failed) == {1, 2, 3}
    df = csv_rows(spec, "results_line_batch_temp1_modeuser.csv")
    assert list(df.columns) == ["a", "b", "original_message", "row_id", "k"]
    rows = {int(r.row_id): r for r in df.itertuples()}
    assert set(rows) == {0, 4} and rows[4].original_message == "message 4" and rows[4].b == "1"
    errs = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {e["row_id"] for e in errs} == {1, 2, 3}
    assert s.input_tokens == 300 and s.output_tokens == 150  # parse failures still cost tokens
    # batch discount: 0.5 x the standard price
    p_in, p_out = batch_mod.PRICES[HAIKU.model]
    assert s.est_cost_usd == pytest.approx(0.5 * (300 * p_in + 150 * p_out) / 1e6)
    assert read_meta(spec)["status"] == "collected"


def test_collect_idempotent(tmp_path):
    spec = make_spec(tmp_path, generation=GPT, temps=(0,), batch=True)
    c = FakeOpenAI()
    bid = submit_batch(spec, 0, c)
    c.status = "completed"
    c.files_text["out1"] = "\n".join(openai_line(f"tdefault_r{i}") for i in (3, 1, 0, 2, 4)) + "\n"
    s1 = collect_batch(spec, bid, c)
    assert s1.done == 5
    path = run_dir(spec) / "results_line_batch_tempdefault_modeuser.csv"
    first = path.read_text(encoding="utf-8")
    s2 = collect_batch(spec, bid, c)
    assert s2.done == 0 and s2.input_tokens == 0 and s2.est_cost_usd == 0
    assert path.read_text(encoding="utf-8") == first


def test_collect_not_ready_raises(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(1,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, 1, c)
    with pytest.raises(BatchNotReadyError):
        collect_batch(spec, bid, c)


def test_collect_gemini_inline_and_file(tmp_path, monkeypatch):
    spec = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True)
    c = FakeGemini(inline=[gemini_resp(), NS(response=None, error=NS(message="boom")), gemini_resp(),
                           gemini_resp(), gemini_resp()], state="JOB_STATE_SUCCEEDED")
    bid = submit_batch(spec, None, c)
    s = collect_batch(spec, bid, c)
    assert s.done == 4 and set(s.failed) == {1}
    # file mode: results keyed by custom_id, missing rows are reported
    monkeypatch.setattr(batch_mod, "GEMINI_INLINE_MAX_BYTES", 10)
    spec2 = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True, run_label="run-2")
    resp = {"candidates": [{"content": {"parts": [{"text": GOOD}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}}
    text = "\n".join(json.dumps({"key": f"tdefault_r{i}", "response": resp}) for i in (2, 0)) + "\n"
    c2 = FakeGemini(file_text=text, state="JOB_STATE_SUCCEEDED")
    bid2 = submit_batch(spec2, None, c2)
    s2 = collect_batch(spec2, bid2, c2)
    assert s2.done == 2 and s2.input_tokens == 14 and set(s2.failed) == {1, 3, 4}


def test_collect_twice_with_failures_adds_nothing(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU, temps=(1,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, 1, c)
    c.status = "ended"
    c._results = [claude_ok("t1_r0"), claude_ok("t1_r1", "not a dict")]
    s1 = collect_batch(spec, bid, c)
    assert s1.done == 1 and set(s1.failed) == {1, 2, 3, 4} and s1.input_tokens == 200
    err_path = run_dir(spec) / "errors.jsonl"
    lines = err_path.read_text(encoding="utf-8").splitlines()
    s2 = collect_batch(spec, bid, c)
    assert s2.done == 0 and not s2.failed and s2.input_tokens == 0 and s2.est_cost_usd == 0
    assert err_path.read_text(encoding="utf-8").splitlines() == lines
    assert batch_status(run_dir(spec), bid, c) == "ended" and read_meta(spec)["status"] == "collected"


def test_sdk_client_cached_and_unknown_provider():
    from llmcoder import providers
    assert providers.sdk_client("claude", "k") is providers._claude_client("k")
    with pytest.raises(ValueError):
        providers.sdk_client("nope", "k")


@pytest.mark.parametrize("status", ["failed", "expired"])
def test_collect_openai_partial_output_with_error_file(tmp_path, status):
    spec = make_spec(tmp_path, generation=GPT, temps=(0,), batch=True)
    c = FakeOpenAI()
    bid = submit_batch(spec, 0, c)
    c.status = status
    c.files_text["out1"] = openai_line("tdefault_r0") + "\n" + openai_line("tdefault_r2") + "\n"
    c.files_text["err1"] = json.dumps({"custom_id": "tdefault_r1", "response": {"status_code": 500, "body": {}},
                                       "error": {"code": "batch_expired"}}) + "\n"
    s = collect_batch(spec, bid, c)
    assert s.done == 2 and set(s.failed) == {1, 3, 4}
    df = csv_rows(spec, "results_line_batch_tempdefault_modeuser.csv")
    assert sorted(df.row_id.astype(int)) == [0, 2]
    errs = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {e["row_id"] for e in errs} == {1, 3, 4}
    assert "batch_expired" in next(e["error"] for e in errs if e["row_id"] == 1)


def test_gemini_inline_matched_by_key_not_position(tmp_path):
    spec = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True)
    items = [NS(response=gemini_resp('{"a": %d, "b": 0}' % i).response, error=None,
                metadata={"key": f"tdefault_r{i}"}) for i in (3, 0, 4, 1, 2)]
    c = FakeGemini(inline=items, state="JOB_STATE_SUCCEEDED")
    bid = submit_batch(spec, None, c)
    assert [r["metadata"]["key"] for r in c.created[0]["src"]] == [f"tdefault_r{i}" for i in range(5)]
    s = collect_batch(spec, bid, c)
    df = csv_rows(spec, "results_line_batch_tempdefault_modeuser.csv")
    assert s.done == 5 and {int(r.row_id): r.a for r in df.itertuples()} == {i: str(i) for i in range(5)}


def test_gemini_inline_length_mismatch_writes_nothing(tmp_path):
    spec = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True)
    c = FakeGemini(inline=[gemini_resp(), gemini_resp(), gemini_resp()], state="JOB_STATE_SUCCEEDED")
    bid = submit_batch(spec, None, c)
    with pytest.raises(batch_mod.BatchCollectError):
        collect_batch(spec, bid, c)
    d = run_dir(spec)
    assert not (d / "results_line_batch_tempdefault_modeuser.csv").exists()
    assert not (d / "errors.jsonl").exists()
    assert read_meta(spec)["status"] == "ended"  # not collected, can be retried


def test_meta_files_collision_free_and_not_overwritten(tmp_path):
    spec = make_spec(tmp_path, generation=GEMINI, temps=(0,), batch=True)
    d = run_dir(spec)
    a, b = "batches/a/b", "batches_a_b"
    assert batch_mod._meta_path(d, a) != batch_mod._meta_path(d, b)
    batch_mod._save_meta(d, {"batch_id": a, "status": "pending"})
    path = batch_mod._meta_path(d, a)
    path.write_text(json.dumps({"batch_id": "other", "status": "pending"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different batch id"):
        batch_mod._save_meta(d, {"batch_id": a, "status": "ended"})
