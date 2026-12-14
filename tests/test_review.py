"""Offline tests for `llmcoder.review` (review.jsonl, aggregation, coded CSV, replication ZIP)."""
import io
import json
import zipfile

import pandas as pd
import pytest

from llmcoder.codebook import Category, Codebook, Rule, write_codebook
from llmcoder.project import init_project
from llmcoder.results import ResultFile, make_row, result_filename
from llmcoder.review import (
    ReviewDecision,
    aggregate_labels,
    collect_flagged_rows,
    export_coded_csv,
    export_replication_package,
    load_reviews,
    save_review,
)
from llmcoder.run import RunSpec, append_error, save_spec, write_manifest
from llmcoder.catalog import GenerationConfig
from llmcoder.dataset import load_dataset
from llmcoder.prompt import load_prompt_dir
from tests.fakes import write_csv, write_prompts


def _setup_two_runs(tmp_path):
    csv = write_csv(tmp_path / "data_src", ["msg zero", "msg one", "msg two"])
    prompts = write_prompts(tmp_path / "prompts_src")
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], prompts, ["a", "b"])
    ds = load_dataset(csv, "msg", "game", ["subj"])
    sections = load_prompt_dir(prompts)
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive")

    # Codebook requiring b -> a
    write_codebook(
        proj,
        Codebook(
            categories=[
                Category(name="a", definition="Cat A"),
                Category(name="b", definition="Cat B"),
            ],
            rules=[Rule(type="requires", child="b", parent="a")],
        ),
    )

    spec1 = RunSpec(proj, ds, sections, "few-shot", ["a", "b"], gen, [None], run_label="run-1")
    spec2 = RunSpec(proj, ds, sections, "few-shot", ["a", "b"], gen, [None], run_label="run-2")

    r1 = proj / "runs" / "r1"
    r2 = proj / "runs" / "r2"
    for rdir, sp, rows_vals in [
        # row 0 agrees (a=1,b=0); row 1 disagrees (r1: a=1,b=1 vs r2: a=0,b=1 violates rule!); row 2 uncoded+error in r2
        (r1, spec1, [(0, {"a": 1, "b": 0}), (1, {"a": 1, "b": 1})]),
        (r2, spec2, [(0, {"a": 1, "b": 0}), (1, {"a": 0, "b": 1})]),
    ]:
        rdir.mkdir(parents=True)
        save_spec(sp, rdir / "spec.json")
        write_manifest(sp, rdir)
        rf = ResultFile(rdir / result_filename(None, batch=False), ["a", "b"], ["subj"])
        rf.append([make_row(lbl, ds.rows[rid], ["subj"]) for rid, lbl in rows_vals])

    append_error(r2, 2, None, "parse failed")
    return proj


def test_aggregate_labels_binary_majority_and_ordinal_median():
    assert aggregate_labels([], ["a", "b"]) == {"a": None, "b": None}
    assert aggregate_labels([{"a": 1.0, "b": 0.0}], ["a", "b"]) == {"a": 1, "b": 0}
    # Binary majority vote across 3 raters
    assert aggregate_labels(
        [{"a": 1, "b": 0}, {"a": 1, "b": 1}, {"a": 0, "b": 0}],
        ["a", "b"],
    ) == {"a": 1, "b": 0}
    # Ordinal 0/0.5/1 median
    cb = Codebook(categories=[Category(name="tone", definition="Ordinal tone", values=[0, 0.5, 1])])
    assert aggregate_labels([{"tone": 0}, {"tone": 0.5}, {"tone": 1}], ["tone"], codebook=cb) == {"tone": 0.5}


def test_save_and_load_reviews_last_write_wins(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    save_review(proj, ReviewDecision(row_id=1, action="accept", labels={"a": 1, "b": 0}, note="first"))
    save_review(proj, ReviewDecision(row_id=1, action="override", labels={"a": 0, "b": 0}, note="corrected"))
    loaded = load_reviews(proj)
    assert loaded[1].action == "override"
    assert loaded[1].labels == {"a": 0, "b": 0}
    assert loaded[1].note == "corrected"

    with pytest.raises(ValueError, match="Invalid review action"):
        save_review(proj, ReviewDecision(row_id=0, action="invalid", labels={"a": 1}))
    with pytest.raises(ValueError, match="finite number"):
        save_review(proj, ReviewDecision(row_id=0, action="accept", labels={"a": True}))


def test_collect_flagged_rows_and_export_coded_csv(tmp_path):
    proj = _setup_two_runs(tmp_path)
    flagged = collect_flagged_rows(proj, ["r1", "r2"])
    by_id = {f.row_id: f for f in flagged}
    assert set(by_id) == {1, 2}
    assert "disagreement" in by_id[1].reasons and "rule_violation" in by_id[1].reasons
    assert "error" in by_id[2].reasons

    save_review(proj, ReviewDecision(row_id=1, action="override", labels={"a": 1, "b": 0}, note="fixed"))
    out_csv = export_coded_csv(proj, ["r1", "r2"], proj / "exports" / "final.csv", apply_reviews=True)
    df = pd.read_csv(out_csv)
    assert list(df["row_id"]) == [0, 1, 2]
    row1 = df.set_index("row_id").loc[1]
    assert int(row1["a"]) == 1 and int(row1["b"]) == 0
    assert row1["review_source"] == "review"
    assert int(row1["subj"]) == 1  # keep_col preserved locally

    # Without apply_reviews, row 1 stays model aggregate
    raw_csv = export_coded_csv(proj, ["r1", "r2"], proj / "exports" / "raw.csv", apply_reviews=False)
    df_raw = pd.read_csv(raw_csv)
    assert df_raw.set_index("row_id").loc[1, "review_source"] == "model"


def test_export_replication_package_selective_and_no_message_leak(tmp_path):
    proj = _setup_two_runs(tmp_path)
    save_review(proj, ReviewDecision(row_id=1, action="override", labels={"a": 1, "b": 0}))

    with pytest.raises(ValueError, match="Select at least one"):
        export_replication_package(proj, ["r1", "r2"], [], proj / "empty.zip")
    with pytest.raises(ValueError, match="Unknown replication item"):
        export_replication_package(proj, ["r1", "r2"], ["bogus"], proj / "bad.zip")

    # Select codebook + labels WITHOUT messages: original_message must be stripped
    z1 = export_replication_package(proj, ["r1", "r2"], ["codebook", "labels"], proj / "rep_nomess.zip")
    with zipfile.ZipFile(z1) as zf:
        names = set(zf.namelist())
        assert "REPLICATION_MANIFEST.json" in names
        assert "codebook.yaml" in names
        assert "runs/r1/results_line_tempdefault_modeuser.csv" in names
        assert "data/sendable.csv" not in names
        assert "review.jsonl" not in names
        csv_text = zf.read("runs/r1/results_line_tempdefault_modeuser.csv").decode("utf-8")
        assert "original_message" not in pd.read_csv(io.StringIO(csv_text)).columns
        assert "msg zero" not in csv_text

    # Select messages + agreement + reviews: sendable.csv and agreement.csv included
    z2 = export_replication_package(
        proj, ["r1", "r2"], ["labels", "messages", "agreement", "reviews"], proj / "rep_full.zip"
    )
    with zipfile.ZipFile(z2) as zf:
        names = set(zf.namelist())
        assert "data/sendable.csv" in names
        assert "agreement/agreement.csv" in names
        assert "review.jsonl" in names
        csv_text = zf.read("runs/r1/results_line_tempdefault_modeuser.csv").decode("utf-8")
        assert "original_message" in pd.read_csv(io.StringIO(csv_text)).columns


def test_flagged_row_context_previous_same_game(tmp_path):
    proj = _setup_two_runs(tmp_path)
    by_id = {f.row_id: f for f in collect_flagged_rows(proj, ["r1", "r2"])}
    ctx = by_id[2].context
    assert ctx["game"] == "A"
    assert ctx["previous"] == ["msg zero", "msg one"]
    assert by_id[1].context["previous"] == ["msg zero"]


def test_flagged_row_context_empty_without_game_column(tmp_path):
    from tests.fakes import write_csv as wc
    import pandas as pd
    csv = tmp_path / "nogame.csv"
    pd.DataFrame({"msg": ["a", "b", "c"], "subj": [0, 1, 2]}).to_csv(csv, index=False)
    proj = tmp_path / "p"
    init_project(proj, csv, "msg", None, ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    for rid, a in (("r1", [1, 1, 1]), ("r2", [0, 1, 1])):
        d = proj / "runs" / rid
        d.mkdir(parents=True)
        pd.DataFrame({"a": a, "b": [0, 0, 0], "row_id": [0, 1, 2]}).to_csv(d / "results_line_temp0_modeuser.csv", index=False)
    (f,) = collect_flagged_rows(proj, ["r1", "r2"])
    assert f.context == {"game": None, "previous": []}


def test_review_card_shows_context(tmp_path):
    from tests.fakes import web_client
    proj = _setup_two_runs(tmp_path)
    html = web_client(proj).get("/review").text
    assert "msg zero" in html and "Earlier in game" in html


def test_excel_safe_cell_escapes_formulas_only():
    from llmcoder.review import excel_safe_cell

    assert excel_safe_cell('=HYPERLINK("http://x","y")') == '\'=HYPERLINK("http://x","y")'
    for s in ("+1 deal", "-- hi", "@SUM(A1)", "\tx", "\rx"):
        assert excel_safe_cell(s) == "'" + s
    for v in ("-1", "-0.5", "+3", "1e-3", "hello", "", -1, -0.5, True, None):
        assert excel_safe_cell(v) == v


def test_export_coded_csv_excel_safe_option(tmp_path):
    csv = write_csv(tmp_path / "data_src", ['=HYPERLINK("http://evil","x")', "-1", "plain"])
    prompts = write_prompts(tmp_path / "prompts_src")
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], prompts, ["a", "b"])

    raw = pd.read_csv(export_coded_csv(proj, [], proj / "exports" / "raw.csv"), dtype=str)
    assert raw.loc[0, "original_message"].startswith("=")  # default: data untouched

    safe = pd.read_csv(export_coded_csv(proj, [], proj / "exports" / "safe.csv", excel_safe=True), dtype=str)
    assert safe.loc[0, "original_message"].startswith("'=")
    assert safe.loc[1, "original_message"] == "-1"
    assert safe.loc[2, "original_message"] == "plain"
