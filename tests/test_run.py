import json
import os
import subprocess
import sys
import threading
from dataclasses import replace

import pandas as pd
import pytest

from llmcoder.catalog import GenerationConfig
from llmcoder.dataset import load_dataset
from llmcoder.prompt import PromptSections
from llmcoder.providers import Completion, RetryableError
from llmcoder import run as run_mod
from llmcoder.run import (RunLockedError, RunSpec, acquire_lock, load_spec, run_dir, run_id, run_online,
                          save_spec, start_background, write_manifest)
from tests.fakes import FakeProvider, ok

KEYS = ["a", "b"]
GOOD = '{"a": 1, "b": 0}'
SECTIONS = PromptSections("R", "C", "T", "K", "F", few_shot="FS")
CLAUDE = GenerationConfig("claude-sonnet-5-5", "high", "adaptive", 4096)
HAIKU = GenerationConfig("claude-haiku-4-5-20251001", "", "disabled", 4096)  # allows temperature
GPT = GenerationConfig("gpt-6.2-sol", "low", "", 4096)  # no temperature


def make_spec(tmp_path, n=5, generation=CLAUDE, temps=(0, 1), game=False, **kw):
    csv = tmp_path / "data.csv"
    df = pd.DataFrame({"msg": [f"message {i}" for i in range(n)], "g": [1] * n, "k": list("abcdefghij"[:n])})
    df.to_csv(csv, index=False)
    ds = load_dataset(csv, "msg", "g" if game else None, ["k"])
    return RunSpec(project_dir=tmp_path / "proj", dataset=ds, sections=SECTIONS, strategy="zero-shot",
                   label_keys=KEYS, generation=generation, temperatures=list(temps), **kw)


def csv_rows(spec, name):
    return pd.read_csv(run_dir(spec) / name, dtype=str)


def test_online_writes_paper_files(tmp_path):
    spec = make_spec(tmp_path, generation=HAIKU)
    fake = FakeProvider([ok(GOOD)] * 10)
    s = run_online(spec, fake)
    assert s.done == 10 and not s.failed
    for t in ("0", "1"):
        df = csv_rows(spec, f"results_line_temp{t}_modeuser.csv")
        assert list(df.columns) == ["a", "b", "original_message", "row_id", "k"]
        assert sorted(df.row_id.astype(int)) == list(range(5))
    assert {c.get("temperature") for c in fake.calls} == {0, 1}


def test_resume_codes_only_missing(tmp_path):
    spec2 = make_spec(tmp_path, temps=(0,))
    rf = run_mod.ResultFile(run_dir(spec2) / "results_line_tempdefault_modeuser.csv", KEYS, ["k"])
    rf.append([run_mod.make_row({"a": 1, "b": 0}, r, ["k"]) for r in spec2.dataset.rows[:3]])
    fake = FakeProvider([ok(GOOD)] * 2)
    s = run_online(spec2, fake)
    assert len(fake.calls) == 2 and s.done == 2
    assert len(csv_rows(spec2, "results_line_tempdefault_modeuser.csv")) == 5


def test_parse_failure_not_marked_done(tmp_path):
    spec = make_spec(tmp_path, n=3, temps=(0,), workers=1)
    s = run_online(spec, FakeProvider([ok(GOOD), ok("no dict here"), ok(GOOD)]))
    df = csv_rows(spec, "results_line_tempdefault_modeuser.csv")
    assert sorted(df.row_id.astype(int)) == [0, 2]
    assert list(s.failed) == [1]
    lines = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text().splitlines()]
    assert lines == [{"row_id": 1, "temperature": 0, "error": "no dict here"}] or \
        lines[0]["row_id"] == 1
    fake = FakeProvider([ok(GOOD)])
    s2 = run_online(spec, fake)
    assert len(fake.calls) == 1 and not s2.failed
    assert len(csv_rows(spec, "results_line_tempdefault_modeuser.csv")) == 3


class StormProvider:
    """Odd rows fail with 429 twice before succeeding; thread-safe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.attempts = {}
        self.successes = 0

    def complete(self, params):
        msg = params["messages"][0]["content"]
        with self.lock:
            n = self.attempts.get(msg, 0)
            self.attempts[msg] = n + 1
            odd = int(msg.rsplit(" ", 1)[1]) % 2 == 1
            if odd and n < 2:
                raise RetryableError("429")
            self.successes += 1
        return Completion(GOOD, 10, 4, 5, "stop", "m")


def test_429_storm_no_loss(tmp_path):
    big = make_spec(tmp_path, n=10, temps=(0,), workers=6)
    rows = [replace(r, row_id=i, message=f"message {i}") for i, r in
            enumerate(big.dataset.rows * 4)]
    big.dataset.rows = rows
    sleeps = []
    prov = StormProvider()
    s = run_online(big, prov, sleep=sleeps.append, rand=lambda lo, hi: hi)
    df = csv_rows(big, "results_line_temp0_modeuser.csv") if False else \
        pd.read_csv(run_dir(big) / "results_line_tempdefault_modeuser.csv", dtype=str)
    assert len(df) == 40 and df.row_id.nunique() == 40
    assert s.done == 40 and not s.failed
    assert prov.successes == 40
    assert (s.input_tokens, s.cached_tokens, s.output_tokens) == (400, 160, 200)
    assert s.est_cost_usd == pytest.approx(40 * (10 * 2.0 + 5 * 10.0) / 1e6)
    assert len(sleeps) == 40  # 20 odd rows x 2 retries
    assert not (run_dir(big) / "errors.jsonl").exists()


def test_cost_cap_stops(tmp_path):
    # 70e-6 per call at sonnet-5-5 prices
    spec = make_spec(tmp_path, n=10, temps=(0,), workers=1, cost_cap_usd=1.5e-4)
    fake = FakeProvider([ok(GOOD)] * 10)
    s = run_online(spec, fake)
    assert len(fake.calls) == 3 and s.done == 3
    assert s.est_cost_usd >= 1.5e-4
    assert len(pd.read_csv(run_dir(spec) / "results_line_tempdefault_modeuser.csv")) == 3


def test_unknown_model_cost_zero_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "PRICES", {})
    spec = make_spec(tmp_path, n=2, temps=(0,), workers=1)
    s = run_online(spec, FakeProvider([ok(GOOD)] * 2))
    assert s.est_cost_usd == 0
    prog = json.loads((run_dir(spec) / "progress.json").read_text())
    assert prog["warnings"] and prog["done"] == 2 and prog["total"] == 2


def test_lock_refuses_second(tmp_path):
    with acquire_lock(tmp_path):
        with pytest.raises(RunLockedError) as e:
            with acquire_lock(tmp_path):
                pass
        assert "run.lock" in str(e.value)
    assert not (tmp_path / "run.lock").exists()
    with acquire_lock(tmp_path):
        pass


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_stale_lock_replaced(tmp_path):
    (tmp_path / "run.lock").write_text(str(_dead_pid()))
    with acquire_lock(tmp_path) as path:
        assert path.read_text() == str(os.getpid())


def test_spec_json_has_no_key(tmp_path, monkeypatch):
    spec = make_spec(tmp_path, game=True, structured=True, cost_cap_usd=2.5)
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-secret-123")
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    text = path.read_text()
    assert "sk-secret-123" not in text and "message 0" not in text  # dataset by reference
    back = load_spec(path)
    assert run_id(back) == run_id(spec)
    assert back.temperatures == spec.temperatures and back.cost_cap_usd == 2.5
    assert back.dataset.rows == spec.dataset.rows
    spec.dataset.source_path.write_text("msg,g,k\nchanged,1,a\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_spec(path)


def test_manifest_data_flow_columns(tmp_path):
    spec = make_spec(tmp_path, game=True, temps=(0, 1))
    path = write_manifest(spec, run_dir(spec))
    m = json.loads(path.read_text())
    assert m["data_flow"] == {"provider": "claude", "endpoint": "api.anthropic.com", "mode": "online",
                              "columns_sent": ["msg", "g"], "rows": 5}
    assert m["strategy"] == "zero-shot" and m["dataset_sha256"] == spec.dataset.source_sha256
    assert m["prompt"] == "R\nC\nT\nK\nF" and len(m["prompt_sha256"]) == 64
    assert len(m["generations"]) == 1  # sonnet 5.5 has no temperature
    (tmp_path / "n").mkdir()
    nogame = json.loads(write_manifest(make_spec(tmp_path / "n"), tmp_path / "n" / "m").read_text())
    assert nogame["data_flow"]["columns_sent"] == ["msg"]


def test_temperature_omitted_when_not_allowed(tmp_path):
    spec = make_spec(tmp_path, generation=GPT, temps=(0, 1), workers=1)
    fake = FakeProvider([ok(GOOD)] * 5)
    run_online(spec, fake)
    assert all("temperature" not in c for c in fake.calls) and len(fake.calls) == 5
    assert (run_dir(spec) / "results_line_tempdefault_modeuser.csv").exists()
    assert not (run_dir(spec) / "results_line_temp0_modeuser.csv").exists()


def test_structured_schema_sent(tmp_path):
    spec = make_spec(tmp_path, n=1, structured=True, temps=(0,))
    fake = FakeProvider([ok(GOOD)])
    run_online(spec, fake)
    fmt = fake.calls[0]["output_config"]["format"]["schema"]
    assert fmt == {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   "required": ["a", "b"], "additionalProperties": False}


def test_run_id_deterministic_and_sensitive(tmp_path):
    spec = make_spec(tmp_path)
    assert run_id(spec) == run_id(make_spec(tmp_path))
    assert run_id(replace(spec, strategy="few-shot")) != run_id(spec)
    assert run_id(replace(spec, structured=True)) != run_id(spec)
    assert run_id(replace(spec, run_label="run-2")) != run_id(spec)


def test_start_background_flags_and_key(tmp_path, monkeypatch):
    seen = {}

    class P:
        pid = 4242

    def fake_popen(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return P()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}")
    pid = start_background(spec_path, {"LLMCODER_KEY_CLAUDE": "sk-secret-123"})
    assert pid == 4242
    assert seen["argv"][1:3] == ["-m", "llmcoder.worker"] and seen["argv"][3] == str(spec_path)
    assert "sk-secret-123" not in " ".join(seen["argv"]) and "sk-secret-123" not in spec_path.read_text()
    assert seen["kw"]["env"]["LLMCODER_KEY_CLAUDE"] == "sk-secret-123"
    if sys.platform == "win32":
        assert seen["kw"]["creationflags"] == subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert seen["kw"]["start_new_session"] is True
