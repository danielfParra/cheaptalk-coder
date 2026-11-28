import numpy as np
import pandas as pd

from llmcoder.agreement import agreement_table, binarize, write_agreement
from tests.parity import irr_reference

LABELS = ["a", "b"]


def _write(path, a, b, row_ids=None):
    n = len(a)
    df = pd.DataFrame({"a": a, "b": b, "original_message": ["m"] * n,
                       "row_id": list(range(n)) if row_ids is None else row_ids})
    df.to_csv(path, index=False)
    return path


def _fixtures(tmp_path):
    rng = np.random.default_rng(0)
    vals = [0.0, 0.3, 0.7, 1.0]
    files = {}
    for i, name in enumerate(["0", "0.5", "1"]):
        a = list(rng.choice(vals, 30))
        b = list(rng.choice(vals, 30))
        if i == 1:
            a[4] = np.nan
        files[name] = _write(tmp_path / f"r{i}.csv", a, b)
    return files


def test_binarize():
    out = binarize(pd.Series([0.3, 0.7, 0.5, np.nan]))
    assert out.iloc[:3].tolist() == [0.0, 1.0, 0.0] and np.isnan(out.iloc[3])


def test_matches_llm_irr(tmp_path):
    files = _fixtures(tmp_path)
    got = agreement_table(files, LABELS).set_index("label")
    dfs = {k: pd.read_csv(p).set_index("row_id") for k, p in files.items()}
    ref = irr_reference.compute_alpha_across_temps(dfs, LABELS).set_index("label")
    for lab in LABELS:
        assert round(got.loc[lab, "krippendorff_alpha"], 4) == round(ref.loc[lab, "krippendorff_alpha"], 4)
    assert set(got.columns) >= {"n_items", "percent_agreement", "cohen_kappa_mean", "note"}


def test_no_variation_note(tmp_path):
    f1 = _write(tmp_path / "x.csv", [1.0] * 10, [0.0, 1.0] * 5)
    f2 = _write(tmp_path / "y.csv", [0.9] * 10, [1.0, 0.0] * 5)
    t = agreement_table({"x": f1, "y": f2}, LABELS).set_index("label")
    assert t.loc["a", "note"] == "n/a (no variation)"
    assert np.isnan(t.loc["a", "krippendorff_alpha"])
    assert t.loc["a", "percent_agreement"] == 1.0
    assert np.isnan(t.loc["a", "cohen_kappa_mean"])
    assert t.loc["b", "note"] == ""
    assert t.loc["b", "percent_agreement"] == 0.0


def test_join_on_row_id_with_missing_rows(tmp_path):
    f1 = _write(tmp_path / "x.csv", [1, 0, 1, 0, 1], [1, 0, 1, 0, 1], row_ids=[0, 1, 2, 3, 4])
    f2 = _write(tmp_path / "y.csv", [1, 0, 1], [1, 0, 0], row_ids=[1, 2, 7])
    t = agreement_table({"x": f1, "y": f2}, LABELS).set_index("label")
    # only row_ids 1 and 2 are rated by both
    assert t.loc["a", "n_items"] == 2
    # a: row1 x=0,y=1 ; row2 x=1,y=0 -> 0 agreement
    assert t.loc["a", "percent_agreement"] == 0.0


def test_error_rows_become_nan(tmp_path):
    f1 = _write(tmp_path / "x.csv", ["error", 1, 0, 1], [1, 0, 1, 0])
    f2 = _write(tmp_path / "y.csv", [1, 1, 0, 0], [1, 0, 1, 0])
    t = agreement_table({"x": f1, "y": f2}, LABELS).set_index("label")
    assert t.loc["a", "n_items"] == 3  # row 0 has a single valid rating
    assert t.loc["a", "percent_agreement"] == 2 / 3


def test_write_agreement(tmp_path):
    df = pd.DataFrame({"label": ["a"]})
    p = write_agreement(df, tmp_path / "agreement" / "run1")
    assert p == tmp_path / "agreement" / "run1" / "agreement.csv" and p.exists()


def test_alpha_uses_common_ids_like_reference(tmp_path):
    rng = np.random.default_rng(1)
    vals = [0.0, 0.3, 0.7, 1.0]
    files = {}
    for i, name in enumerate(["0", "0.5", "1"]):
        ids = [r for r in range(20) if not (i == 2 and r == 5)]
        a = list(rng.choice(vals, len(ids)))
        files[name] = _write(tmp_path / f"r{i}.csv", a, a, row_ids=ids)
    got = agreement_table(files, LABELS).set_index("label")
    dfs = {k: pd.read_csv(p).set_index("row_id") for k, p in files.items()}
    ref = irr_reference.compute_alpha_across_temps(dfs, LABELS).set_index("label")
    assert round(got.loc["a", "krippendorff_alpha"], 4) == round(ref.loc["a", "krippendorff_alpha"], 4)


def test_constant_on_common_ids_but_varies_on_partial_item(tmp_path):
    f1 = _write(tmp_path / "x.csv", [1, 1, 1, 1], [1, 0, 1, 0], row_ids=[0, 1, 2, 3])
    f2 = _write(tmp_path / "y.csv", [1, 1, 1, 1], [1, 0, 1, 0], row_ids=[0, 1, 2, 3])
    f3 = _write(tmp_path / "z.csv", [1, 1, 1], [1, 0, 1], row_ids=[0, 1, 9])
    # row 9 only rated by z with value 0 in label a -> varies only on a partial item
    pd.DataFrame({"a": [1, 1, 0], "b": [1, 0, 1], "original_message": "m",
                  "row_id": [0, 1, 9]}).to_csv(f3, index=False)
    files = {"0": f1, "0.5": f2, "1": f3}
    got = agreement_table(files, LABELS).set_index("label")
    assert got.loc["a", "note"] == "n/a (no variation)"
    assert np.isnan(got.loc["a", "krippendorff_alpha"])
    dfs = {k: pd.read_csv(p).set_index("row_id") for k, p in files.items()}
    ref = irr_reference.compute_alpha_across_temps(dfs, LABELS).set_index("label")
    assert np.isnan(ref.loc["a", "krippendorff_alpha"])


def test_missing_row_id_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    import pytest
    with pytest.raises(ValueError, match="bad.csv"):
        agreement_table({"x": p, "y": p}, ["a"])


def test_disagreements_lists_only_split_rows(tmp_path):
    from llmcoder.agreement import disagreements
    f1 = _write(tmp_path / "x.csv", [1, 0, 1, 0], [0, 0, 1, 1])
    f2 = _write(tmp_path / "y.csv", [1, 1, 0, 0], [0, 0, 1, 0])
    out = disagreements({"x": f1, "y": f2}, LABELS, {i: f"msg{i}" for i in range(4)})
    assert list(out.columns) == ["row_id", "category", "x", "y", "message"]
    assert out[["category", "row_id"]].values.tolist() == [["a", 1], ["a", 2], ["b", 3]]
    assert out.iloc[0].to_dict() == {"row_id": 1, "category": "a", "x": 0.0, "y": 1.0, "message": "msg1"}


def test_disagreements_ignores_nan_only_differences(tmp_path):
    from llmcoder.agreement import disagreements
    f1 = _write(tmp_path / "x.csv", [1, np.nan, 1], [0, 0, 0])
    f2 = _write(tmp_path / "y.csv", [1, 0, np.nan], [0, 0, 0])
    out = disagreements({"x": f1, "y": f2}, LABELS, {})
    assert out.empty and list(out.columns) == ["row_id", "category", "x", "y", "message"]


def test_alpha_unchanged_after_adding_disagreements(tmp_path):
    from llmcoder.agreement import disagreements
    files = _fixtures(tmp_path)
    before = agreement_table(files, LABELS)
    disagreements(files, LABELS, {})
    write_agreement(before, tmp_path / "out")
    pd.testing.assert_frame_equal(before, agreement_table(files, LABELS))
    assert (tmp_path / "out" / "agreement.csv").exists()


def test_write_agreement_writes_disagreements_csv(tmp_path):
    f1 = _write(tmp_path / "x.csv", [1, 0], [0, 0])
    f2 = _write(tmp_path / "y.csv", [0, 0], [0, 0])
    p = write_agreement(agreement_table({"x": f1, "y": f2}, LABELS), tmp_path / "o",
                        files={"x": f1, "y": f2}, label_keys=LABELS, messages={0: "hi"})
    d = pd.read_csv(p.parent / "disagreements.csv")
    assert d["message"].tolist() == ["hi"] and d["category"].tolist() == ["a"]


def test_disagreements_file_is_masked(tmp_path, capsys):
    from llmcoder import cli
    from llmcoder.project import apply_pii_actions, init_project
    from tests.fakes import write_csv, write_prompts
    csv = write_csv(tmp_path / "src", ["mail bob@mit.edu now", "plain"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    apply_pii_actions(proj, mask=True, exclude_rows=[])
    for rid, a in (("r1", [1, 0]), ("r2", [0, 0])):
        d = proj / "runs" / rid
        d.mkdir(parents=True)
        pd.DataFrame({"a": a, "b": [0, 0], "row_id": [0, 1]}).to_csv(d / "results_line_temp0_modeuser.csv", index=False)
    assert cli.main(["agree", str(proj), "--runs", "r1", "r2"]) == 0
    assert "a: 1" in capsys.readouterr().out
    text = (proj / "agreement" / "disagreements.csv").read_text(encoding="utf-8")
    assert "[REDACTED_EMAIL]" in text and "bob@mit.edu" not in text
