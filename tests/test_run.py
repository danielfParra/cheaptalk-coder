import json
import os
import subprocess
import sys
import threading
import time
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
    assert list(s.failed) == [(None, 1)]  # keyed by (temperature, row_id); this model has no temperature
    lines = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text().splitlines()]
    assert lines == [{"row_id": 1, "temperature": None, "batch": False, "error": "no dict here"}]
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
    df = pd.read_csv(run_dir(big) / "results_line_tempdefault_modeuser.csv", dtype=str)
    assert len(df) == 40 and df.row_id.nunique() == 40
    assert s.done == 40 and not s.failed
    assert prov.successes == 40
    assert (s.input_tokens, s.cached_tokens, s.output_tokens) == (400, 160, 200)
    assert s.est_cost_usd == pytest.approx(40 * (6 * 2.0 + 4 * 2.0 * 0.05 + 5 * 10.0) / 1e6)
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
        assert (tmp_path / "run.lock").read_text() == str(os.getpid())  # PID stays readable while held
    with acquire_lock(tmp_path):  # holder gone: free again
        pass


def test_lock_released_when_block_raises(tmp_path):
    with pytest.raises(KeyError):
        with acquire_lock(tmp_path):
            raise KeyError("boom")
    with acquire_lock(tmp_path):
        pass


def test_leftover_lock_file_does_not_block(tmp_path):
    (tmp_path / "run.lock").write_text("999999")  # a file with no holder, whatever it says
    with acquire_lock(tmp_path) as path:
        assert path.read_text() == str(os.getpid())
    (tmp_path / "run.lock").write_text("")  # empty leftover
    with acquire_lock(tmp_path):
        pass


def test_lock_held_by_another_process_dies_with_it(tmp_path):
    ready = tmp_path / "ready"
    code = ("import sys, time, pathlib\n"
            "from llmcoder.run import acquire_lock\n"
            "with acquire_lock(pathlib.Path(sys.argv[1])):\n"
            "    pathlib.Path(sys.argv[2]).write_text('x')\n"
            "    time.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(ready)])
    try:
        deadline = time.time() + 30
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        with pytest.raises(RunLockedError, match="run.lock"):
            with acquire_lock(tmp_path):
                pass
        proc.kill()  # a crash: no cleanup runs, yet the lock must go with the process
        proc.wait()
        for _ in range(100):  # Windows frees a dead process's locks a moment after it exits
            try:
                with acquire_lock(tmp_path):
                    break
            except RunLockedError:
                time.sleep(0.1)
        else:
            pytest.fail("lock still held after its process was killed")
    finally:
        proc.kill()
        proc.wait()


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
    assert fmt == {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                   "required": ["a", "b"], "additionalProperties": False}  # number: 0.5 is a valid label


COT = replace(SECTIONS, zero_shot_cot="{'a': 0, 'b': 0, 'reason': '<why>'}", few_shot_cot="Think step by step.")


def test_structured_reason_only_when_the_prompt_asks(tmp_path):
    spec = replace(make_spec(tmp_path, structured=True), sections=COT, strategy="zero-shot-cot")
    asked = run_mod._structured_schema(spec)
    assert list(asked["properties"]) == asked["required"] == ["a", "b", "reason"]
    assert asked["properties"]["reason"] == {"type": "string"}
    # the paper's own typo ('reason: ') still counts; a CoT prompt without the key does not
    typo = replace(COT, zero_shot_cot="{'a': 0, 'reason: '<why>'}")
    assert "reason" in run_mod._structured_schema(replace(spec, sections=typo))["properties"]
    assert "reason" not in run_mod._structured_schema(replace(spec, strategy="few-shot-cot"))["properties"]
    assert "reason" not in run_mod._structured_schema(replace(spec, strategy="zero-shot"))["properties"]


@pytest.mark.parametrize("labels,aliases", [(["a", "Reason"], None), (["a", "reason1"], None),
                                            (["a", "b"], {"reason": "b"})])
def test_structured_reason_never_overwrites_a_label(tmp_path, labels, aliases):
    spec = replace(make_spec(tmp_path, structured=True), sections=COT, strategy="zero-shot-cot",
                   label_keys=labels, label_aliases=aliases)
    assert list(run_mod._structured_schema(spec)["properties"]) == labels


def test_structured_half_and_reason_reach_the_csv(tmp_path):
    spec = replace(make_spec(tmp_path, n=1, structured=True, temps=(0,)), sections=COT, strategy="zero-shot-cot")
    run_online(spec, FakeProvider([ok('{"a": 0.5, "b": 1.0, "reason": "unclear"}')]))
    df = csv_rows(spec, "results_line_tempdefault_modeuser.csv")
    assert float(df.a[0]) == 0.5 and float(df.b[0]) == 1 and "reason" not in df.columns
    assert "unclear" in (run_dir(spec) / "raw_responses.jsonl").read_text(encoding="utf-8")


def test_schema_version_changes_only_structured_run_ids(tmp_path, monkeypatch):
    plain, structured = make_spec(tmp_path), make_spec(tmp_path, structured=True)
    before = run_id(plain), run_id(structured)
    monkeypatch.setattr(run_mod, "STRUCTURED_SCHEMA_VERSION", 99)
    assert run_id(plain) == before[0] and run_id(structured) != before[1]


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


# ---- cost cap ----
def test_cost_cap_reports_capped(tmp_path):
    spec = make_spec(tmp_path, n=10, temps=(0,), workers=1, cost_cap_usd=1.5e-4)
    s = run_online(spec, FakeProvider([ok(GOOD)] * 10))
    assert s.capped is True and s.done == 3
    assert json.loads((run_dir(spec) / "progress.json").read_text())["capped"] is True


def test_not_capped_when_cap_not_reached(tmp_path):
    spec = make_spec(tmp_path, n=3, temps=(0,), workers=1, cost_cap_usd=100)
    s = run_online(spec, FakeProvider([ok(GOOD)] * 3))
    assert s.capped is False and s.done == 3
    assert json.loads((run_dir(spec) / "progress.json").read_text())["capped"] is False


def test_cap_reached_by_last_row_is_not_capped(tmp_path):
    spec = make_spec(tmp_path, n=3, temps=(0,), workers=1, cost_cap_usd=1.5e-4)  # 3 rows cost 2.1e-4
    s = run_online(spec, FakeProvider([ok(GOOD)] * 3))
    assert s.done == 3 and s.capped is False


def test_cap_without_known_price_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "PRICES", {})
    spec = make_spec(tmp_path, n=2, temps=(0,), cost_cap_usd=1.0)
    fake = FakeProvider([ok(GOOD)] * 2)
    with pytest.raises(ValueError, match="no price"):
        run_online(spec, fake)
    assert not fake.calls


# ---- failures are keyed by (temperature, row_id) ----
def test_failed_counts_are_per_temperature(tmp_path):
    spec = make_spec(tmp_path, n=3, generation=HAIKU, temps=(0, 1), workers=1)
    answers = [ok(GOOD), ok("bad"), ok(GOOD), ok(GOOD), ok("bad"), ok("bad")]
    s = run_online(spec, FakeProvider(answers))
    assert set(s.failed) == {(0, 1), (1, 1), (1, 2)} and s.done == 3
    prog = json.loads((run_dir(spec) / "progress.json").read_text())
    assert prog["temperature"] == 1 and prog["failed"] == 2 and prog["done"] == 1  # this temperature only
    lines = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text().splitlines()]
    assert [(e["temperature"], e["row_id"]) for e in lines] == [(0, 1), (1, 1), (1, 2)]


# ---- run directory comes from where spec.json lives ----
def test_load_spec_takes_project_dir_from_location_and_resume_works_after_move(tmp_path):
    spec = make_spec(tmp_path, n=5, temps=(0,), workers=1)
    old_dir = run_dir(spec)
    save_spec(spec, old_dir / "spec.json")
    first = run_online(replace(spec, workers=1), FakeProvider([ok(GOOD)] * 3 + [ok("bad")] * 2))
    assert first.done == 3
    (tmp_path / "proj").rename(tmp_path / "moved")
    new_dir = tmp_path / "moved" / "runs" / old_dir.name
    loaded = load_spec(new_dir / "spec.json")
    assert loaded.project_dir == (tmp_path / "moved").resolve() and run_dir(loaded) == new_dir.resolve()
    fake = FakeProvider([ok(GOOD)] * 2)
    s = run_online(loaded, fake, directory=new_dir)
    assert s.done == 2 and len(fake.calls) == 2
    assert not (tmp_path / "proj").exists()  # nothing was recreated at the old location
    assert len(pd.read_csv(new_dir / "results_line_tempdefault_modeuser.csv")) == 5


def test_spec_outside_a_run_folder_keeps_stored_project_dir(tmp_path):
    spec = make_spec(tmp_path)
    save_spec(spec, tmp_path / "elsewhere.json")
    assert load_spec(tmp_path / "elsewhere.json").project_dir == spec.project_dir


def test_write_json_retries_when_file_locked(tmp_path, monkeypatch):
    from llmcoder import results
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked")
        real(a, b)

    monkeypatch.setattr(results.os, "replace", flaky)
    monkeypatch.setattr(results, "_sleep", lambda s: None)
    run_mod._write_json(tmp_path / "progress.json", {"done": 1})
    assert len(calls) == 3 and json.loads((tmp_path / "progress.json").read_text()) == {"done": 1}
    monkeypatch.setattr(results.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError, match="locked"):
        run_mod._write_json(tmp_path / "progress.json", {"done": 2})


def test_gemini_temperature_sent_inside_config_online(tmp_path, monkeypatch):
    from llmcoder import catalog
    monkeypatch.setitem(catalog.MODELS, "gemini-test-temp", catalog.ModelSpec("gemini", ("low",), "low", "always"))
    gen = GenerationConfig("gemini-test-temp", "low", "", 4096)
    spec = make_spec(tmp_path, n=2, generation=gen, temps=(0.5,), workers=1)
    fake = FakeProvider([ok(GOOD)] * 2)
    run_online(spec, fake)
    assert all(c["config"]["temperature"] == 0.5 and "temperature" not in c for c in fake.calls)


def test_parse_failure_keeps_snippet_in_errors_jsonl_not_in_exception_text(tmp_path):
    spec = make_spec(tmp_path, n=1, generation=HAIKU, temps=(0,))
    run_online(spec, FakeProvider([ok("SECRET-ANSWER {'a': ")]))
    (line,) = [json.loads(x) for x in (run_dir(spec) / "errors.jsonl").read_text().splitlines()]
    assert line["error"] == "SECRET-ANSWER {'a': "


# ---- POSIX path (fcntl.flock). Skipped on Windows, where the msvcrt path above is the one tested. ----
@pytest.mark.skipif(sys.platform == "win32", reason="fcntl.flock path: POSIX only")
def test_posix_flock_second_acquire_refuses(tmp_path):
    import fcntl
    with acquire_lock(tmp_path):
        # flock locks belong to the open file description, so a second open in this process conflicts too
        fd = os.open(tmp_path / "run.lock", os.O_RDWR)
        try:
            with pytest.raises(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        with pytest.raises(RunLockedError) as e:
            with acquire_lock(tmp_path):
                pass
        assert "run.lock" in str(e.value)
        assert (tmp_path / "run.lock").read_text() == str(os.getpid())


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl.flock path: POSIX only")
def test_posix_flock_released_on_exit_and_on_error(tmp_path):
    with acquire_lock(tmp_path):
        pass
    with acquire_lock(tmp_path):  # released on normal exit
        pass
    with pytest.raises(KeyError):
        with acquire_lock(tmp_path):
            raise KeyError("boom")
    with acquire_lock(tmp_path):  # released when the block raises
        pass
