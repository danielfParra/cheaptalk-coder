import os
from pathlib import Path

import pandas as pd
import pytest

from llmcoder import results
from llmcoder.dataset import Row
from llmcoder.results import ResultFile, error_row, make_row, result_filename

KEYS = ["a", "b"]


def _rf(tmp_path, keep=("grp",)):
    return ResultFile(tmp_path / "r.csv", KEYS, list(keep))


def _row(i, a=0, b=1, grp="g"):
    return {"a": a, "b": b, "original_message": f"m{i}", "row_id": i, "grp": grp}


def test_names():
    assert result_filename(0, False) == "results_line_temp0_modeuser.csv"
    assert result_filename(0.1, True) == "results_line_batch_temp0.1_modeuser.csv"
    assert result_filename(None, False) == "results_line_tempdefault_modeuser.csv"


def test_column_order(tmp_path):
    rf = _rf(tmp_path)
    rf.append([{"grp": "g", "row_id": 3, "original_message": "é", "b": 1, "a": 0}])
    cols = list(pd.read_csv(rf.path, encoding="utf-8").columns)
    assert cols == ["a", "b", "original_message", "row_id", "grp"]
    got = rf.rows()
    assert got[0]["row_id"] == 3 and isinstance(got[0]["row_id"], int)
    assert got[0]["original_message"] == "é"


def test_make_and_error_row():
    row = Row(7, "hola", None, {"grp": "x"})
    d = make_row({"a": 1, "b": 0}, row, ["grp"])
    assert list(d) == ["a", "b", "original_message", "row_id", "grp"]
    assert d["row_id"] == 7 and d["grp"] == "x"
    assert error_row("snip", row) == {"error": "snip", "original_message": "hola", "row_id": 7}


def test_resume_skips_done(tmp_path):
    rf = _rf(tmp_path)
    assert rf.done_ids() == set() and rf.rows() == []
    rf.append([_row(0), _row(1)])
    again = _rf(tmp_path)
    assert again.done_ids() == {0, 1}
    todo = [i for i in range(4) if i not in again.done_ids()]
    assert todo == [2, 3]
    again.append([_row(i) for i in todo])
    assert _rf(tmp_path).done_ids() == {0, 1, 2, 3}


def test_atomic_write_survives_kill(tmp_path, monkeypatch):
    rf = _rf(tmp_path)
    rf.append([_row(0), _row(1)])
    before = rf.path.read_bytes()

    def boom(*a, **k):
        raise KeyboardInterrupt("killed")

    monkeypatch.setattr(results.os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        rf.append([_row(2)])
    monkeypatch.undo()
    assert rf.path.read_bytes() == before
    assert rf.done_ids() == {0, 1}
    # resume codes only the missing row and overwrites the leftover tmp
    assert rf.path.with_suffix(".csv.tmp").exists()
    rf.append([_row(2)])
    assert rf.done_ids() == {0, 1, 2}


def test_duplicate_row_ids_keep_last(tmp_path):
    rf = _rf(tmp_path)
    rf.append([_row(0, a=0), _row(1)])
    rf.append([_row(0, a=1), _row(0, a=2)])
    got = {r["row_id"]: r for r in rf.rows()}
    assert len(got) == 2 and got[0]["a"] == "2"


def test_resume_preserves_text_cells(tmp_path):
    rf = _rf(tmp_path, keep=("pid",))
    rf.append([
        {"a": 0, "b": 1, "original_message": "007", "row_id": 0, "pid": "001"},
        {"a": 1, "b": 0, "original_message": "1e3", "row_id": 1, "pid": "001"},
    ])
    first = rf.path.read_text(encoding="utf-8").splitlines()
    rf.append([{"a": 0, "b": 0, "original_message": "x", "row_id": 2, "pid": "002"}])
    assert rf.path.read_text(encoding="utf-8").splitlines()[:3] == first
    got = rf.rows()
    assert got[0]["original_message"] == "007" and got[1]["original_message"] == "1e3"
    assert got[0]["pid"] == "001"


def test_replace_retries_then_succeeds(tmp_path, monkeypatch):
    rf = _rf(tmp_path)
    rf.append([_row(0)])
    real = os.replace
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("locked")
        return real(a, b)

    monkeypatch.setattr(results.os, "replace", flaky)
    monkeypatch.setattr(results, "_sleep", lambda s: None)
    rf.append([_row(1)])
    assert len(calls) == 3 and rf.done_ids() == {0, 1}


def test_replace_gives_up_with_clear_message(tmp_path, monkeypatch):
    rf = _rf(tmp_path)
    rf.append([_row(0)])
    before = rf.path.read_bytes()

    def locked(a, b):
        raise PermissionError("locked")

    monkeypatch.setattr(results.os, "replace", locked)
    monkeypatch.setattr(results, "_sleep", lambda s: None)
    with pytest.raises(PermissionError, match="locked.*resume"):
        rf.append([_row(1)])
    monkeypatch.undo()
    assert rf.path.read_bytes() == before
