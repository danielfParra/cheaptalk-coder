import pandas as pd
import pytest

from llmcoder.dataset import load_dataset, write_sendable


def _csv(tmp_path, df, encoding="utf-8"):
    p = tmp_path / "in.csv"
    df.to_csv(p, index=False, encoding=encoding)
    return p


def test_row_id_follows_dropna(tmp_path):
    p = _csv(tmp_path, pd.DataFrame({"m": ["a", None, "c"]}))
    ds = load_dataset(p, "m")
    assert [r.row_id for r in ds.rows] == [0, 1]
    assert [r.message for r in ds.rows] == ["a", "c"]
    assert len(ds.source_sha256) == 64


def test_cp1252_spanish(tmp_path):
    text = "Sí, elegimos f3 c3 – ¿vale?"
    p = _csv(tmp_path, pd.DataFrame({"m": [text]}), encoding="cp1252")
    assert load_dataset(p, "m").rows[0].message == text


def test_nan_game_is_none(tmp_path):
    p = _csv(tmp_path, pd.DataFrame({"m": ["a", "b"], "g": [1.0, None]}))
    ds = load_dataset(p, "m", "g")
    assert ds.rows[0].game == 1.0
    assert ds.rows[1].game is None


def test_missing_column_named(tmp_path):
    p = _csv(tmp_path, pd.DataFrame({"m": ["a"]}))
    with pytest.raises(KeyError, match="nope"):
        load_dataset(p, "m", keep_cols=["nope"])


def test_sendable_has_no_keep_cols(tmp_path):
    p = _csv(tmp_path, pd.DataFrame({"m": ["a", "b"], "g": [1, 2], "secret": ["x", "y"]}))
    ds = load_dataset(p, "m", "g", ["secret"])
    out = write_sendable(ds, tmp_path / "proj")
    df = pd.read_csv(out)
    assert list(df.columns) == ["row_id", "m", "g"]
    assert ds.rows[0].keep == {"secret": "x"}
