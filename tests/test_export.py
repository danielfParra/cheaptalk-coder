import json

import pandas as pd

from llmcoder.export import paper_layout
from llmcoder.results import ResultFile, result_filename
from tests.fakes import make_spec_dir


def _setup(tmp_path):
    return make_spec_dir(tmp_path)


def test_export_paper_layout_names(tmp_path):
    run_dir, spec = _setup(tmp_path)
    root = tmp_path / "out"
    files = paper_layout(run_dir, root, "chatgpt", "proj", "fewshot", include_errors=False)
    dest = root / "gpt" / "proj" / "fewshot" / result_filename(None, batch=False)
    assert files == [dest] and dest.exists()
    assert pd.read_csv(dest).shape[0] == 2


def test_export_appends_error_rows(tmp_path):
    run_dir, spec = _setup(tmp_path)
    (run_dir / "errors.jsonl").write_text(
        json.dumps({"row_id": 0, "temperature": None, "error": "old"}) + "\n"
        + json.dumps({"row_id": 2, "temperature": None, "error": "bad1"}) + "\n"
        + json.dumps({"row_id": 2, "temperature": None, "error": "bad2"}) + "\n"
        + json.dumps({"row_id": 1, "temperature": None, "error": "fixed-later"}) + "\n", encoding="utf-8")
    root = tmp_path / "out"
    (dest,) = paper_layout(run_dir, root, "claude", "proj", "0shot")
    df = pd.read_csv(dest)
    assert list(df["row_id"]) == [0, 1, 2]  # row 0 and 1 succeeded: only row 2 is an error row
    assert df.loc[2, "error"] == "bad2" and df.loc[2, "original_message"] == "tercer mensaje"
    assert pd.isna(df.loc[0, "error"])


def test_export_temperature_with_only_errors(tmp_path):
    run_dir, spec = _setup(tmp_path)
    (run_dir / "errors.jsonl").write_text(
        "".join(json.dumps({"row_id": i, "temperature": 0.5, "error": f"e{i}"}) + "\n" for i in range(3)),
        encoding="utf-8")
    files = paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot")
    dest = next(f for f in files if f.name == result_filename(0.5, batch=False))
    df = pd.read_csv(dest)
    assert list(df.columns) == ["a", "b", "original_message", "row_id", "error"]
    assert list(df["row_id"]) == [0, 1, 2] and df["a"].isna().all()
    assert df.loc[1, "error"] == "e1" and df.loc[2, "original_message"] == "tercer mensaje"
