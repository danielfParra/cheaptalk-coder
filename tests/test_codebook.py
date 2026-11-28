from pathlib import Path

import pandas as pd
import pytest
import yaml

from llmcoder import cli
from llmcoder.codebook import (
    Category,
    Codebook,
    CodebookError,
    Example,
    Rule,
    check_result_file,
    check_rules,
    codebook_history,
    export_categories_csv,
    from_dict,
    load_codebook,
    load_codebook_file,
    render_classification_task,
    render_constraints,
    render_format,
    to_dict,
    write_codebook,
)


def _sample_codebook() -> Codebook:
    return Codebook(
        version=1,
        overlap="multi_label",
        created_by="skill",
        model="claude-sonnet-5-5",
        date="2026-11-27",
        categories=[
            Category("any_suggestion", "Proposes a play or strategy.", values=[0, 1]),
            Category(
                "suggest_safe",
                "Suggests the safe option.",
                use_when="Participant proposes choosing the safe action.",
                do_not_use_when="Only describes past round outcomes.",
                examples=[Example("Let's both pick safe this round", row_id=4)],
                values=[0, 1],
            ),
            Category("receive_report", "Explicitly mentions receiving a report.", values=[0, 1]),
            Category("neither_report", "Explicitly states neither report was received.", values=[0, 1]),
            Category("truthful", "Report is truthful.", values=[0, 1]),
            Category("falsehood", "Report is false.", values=[0, 1]),
            Category("contradict", "Statements contradict each other.", values=[0, 1]),
            Category("tone_score", "Ordinal friendliness score.", values=[0, 0.5, 1]),
        ],
        rules=[
            Rule(type="requires", child="suggest_safe", parent="any_suggestion"),
            Rule(type="exclusive", categories=["receive_report", "neither_report"]),
            Rule(type="one_of", categories=["truthful", "falsehood", "contradict"], when="receive_report"),
        ],
    )


def test_validation_accepts_valid_and_rejects_invalid():
    cb = _sample_codebook()
    roundtrip = from_dict(to_dict(cb))
    assert len(roundtrip.categories) == 8
    assert len(roundtrip.rules) == 3

    # Empty categories
    with pytest.raises(CodebookError):
        from_dict({"categories": []})

    # Duplicate / non-snake_case names / empty definition
    with pytest.raises(CodebookError, match="snake_case"):
        from_dict({"categories": [{"name": "BadName", "definition": "x"}]})
    with pytest.raises(CodebookError, match="Duplicate"):
        from_dict({"categories": [{"name": "a", "definition": "x"}, {"name": "a", "definition": "y"}]})
    with pytest.raises(CodebookError, match="definition"):
        from_dict({"categories": [{"name": "a", "definition": "  "}]})

    # Values validation: must contain 0, no booleans, no duplicates
    with pytest.raises(CodebookError, match="0"):
        from_dict({"categories": [{"name": "a", "definition": "x", "values": [1, 2]}]})
    with pytest.raises(CodebookError, match="bool"):
        from_dict({"categories": [{"name": "a", "definition": "x", "values": [False, True]}]})

    # Bad metadata
    with pytest.raises(CodebookError, match="overlap"):
        from_dict({"overlap": "bogus", "categories": [{"name": "a", "definition": "x"}]})
    with pytest.raises(CodebookError, match="created_by"):
        from_dict({"created_by": "other", "categories": [{"name": "a", "definition": "x"}]})

    # Rule checks
    base_cats = [{"name": "a", "definition": "A"}, {"name": "b", "definition": "B"}]
    with pytest.raises(CodebookError):
        from_dict({"categories": base_cats, "rules": [{"type": "requires", "child": "a", "parent": "missing"}]})
    with pytest.raises(CodebookError):
        from_dict({"categories": base_cats, "rules": [{"type": "requires", "child": "a", "parent": "a"}]})
    with pytest.raises(CodebookError):
        from_dict({"categories": base_cats, "rules": [{"type": "one_of", "categories": ["a", "b"], "when": "a"}]})
    with pytest.raises(CodebookError):
        from_dict({"categories": base_cats, "rules": [{"type": "unknown_rule", "categories": ["a", "b"]}]})


def test_versioning_and_atomic_writes(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    cb1 = _sample_codebook()
    p = write_codebook(proj, cb1)
    assert p == proj / "codebook.yaml"
    assert load_codebook(proj).version == 1
    assert codebook_history(proj) == []

    # Second write archives v1 and bumps to v2
    cb2 = _sample_codebook()
    cb2.categories.append(Category("extra_code", "Extra definition."))
    write_codebook(proj, cb2)
    assert load_codebook(proj).version == 2
    hist = codebook_history(proj)
    assert [h.name for h in hist] == ["codebook_v1.yaml"]
    assert len(load_codebook_file(hist[0]).categories) == 8

    # Third write archives v2 and bumps to v3
    cb3 = _sample_codebook()
    write_codebook(proj, cb3)
    assert load_codebook(proj).version == 3
    assert [h.name for h in codebook_history(proj)] == ["codebook_v1.yaml", "codebook_v2.yaml"]

    # Invalid codebook leaves existing v3 untouched
    bad = _sample_codebook()
    bad.categories = []
    with pytest.raises(CodebookError):
        write_codebook(proj, bad)
    assert load_codebook(proj).version == 3


def test_rule_checker_never_mutates_and_catches_all_rule_types():
    cb = _sample_codebook()

    # Valid row (includes ordinal 0.5 and conditional one_of satisfied)
    valid = {
        "any_suggestion": 1,
        "suggest_safe": 1,
        "receive_report": 1,
        "neither_report": 0,
        "truthful": 1,
        "falsehood": 0,
        "contradict": 0,
        "tone_score": 0.5,
    }
    snap = dict(valid)
    assert check_rules(cb, valid) == []
    assert valid == snap  # never mutated

    # Violates requires (suggest_safe=1 without any_suggestion=1), exclusive, conditional one_of, and values
    bad = {
        "any_suggestion": 0,
        "suggest_safe": 1,
        "receive_report": 1,
        "neither_report": 1,
        "truthful": 0,
        "falsehood": 0,
        "contradict": 0,
        "tone_score": 2,
    }
    bad_snap = dict(bad)
    violations = check_rules(cb, bad)
    rules_hit = {v.rule for v in violations}
    assert rules_hit == {"values", "requires", "exclusive", "one_of"}
    assert bad == bad_snap  # flag-only, never auto-repaired

    # Conditional one_of when receive_report=0 requires all three to be 0
    bad_when_off = {
        "any_suggestion": 0,
        "suggest_safe": 0,
        "receive_report": 0,
        "neither_report": 1,
        "truthful": 1,
        "falsehood": 0,
        "contradict": 0,
        "tone_score": 0,
    }
    v_off = check_rules(cb, bad_when_off)
    assert len(v_off) == 1 and v_off[0].rule == "one_of"

    # Unconditional one_of and single_label
    single = Codebook(
        overlap="single_label",
        categories=[Category("c1", "D1"), Category("c2", "D2")],
        rules=[Rule(type="one_of", categories=["c1", "c2"])],
    )
    assert check_rules(single, {"c1": 1, "c2": 0}) == []
    v_zero = check_rules(single, {"c1": 0, "c2": 0})
    assert {v.rule for v in v_zero} == {"one_of", "single_label"}
    v_two = check_rules(single, {"c1": 1, "c2": 1})
    assert {v.rule for v in v_two} == {"one_of", "single_label"}


def test_prompt_rendering_and_categories_csv(tmp_path):
    cb = _sample_codebook()
    constraints = render_constraints(cb)
    assert "suggest_safe" in constraints and "any_suggestion" in constraints
    assert "receive_report" in constraints and "truthful" in constraints

    task = render_classification_task(cb)
    assert "suggest_safe" in task and "Let's both pick safe this round" in task
    assert "0, 0.5, 1" in task

    fmt = render_format(cb)
    assert "'any_suggestion':" in fmt and "'tone_score':" in fmt

    csv_out = export_categories_csv(cb, tmp_path / "categories_temp0.csv")
    df = pd.read_csv(csv_out)
    assert list(df.columns) == ["Category", "Description"]
    assert len(df) == 8
    assert df.iloc[1]["Category"] == "suggest_safe"


def test_cli_codebook_write_validate_show_history_and_check(tmp_path, capsys):
    proj = tmp_path / "proj"
    proj.mkdir()
    src_yaml = tmp_path / "draft.yaml"
    cb_dict = to_dict(
        Codebook(
            overlap="multi_label",
            created_by="skill",
            categories=[Category("any_suggestion", "A"), Category("suggest_safe", "B")],
            rules=[Rule(type="requires", child="suggest_safe", parent="any_suggestion")],
        )
    )
    src_yaml.write_text(yaml.safe_dump(cb_dict, sort_keys=False), encoding="utf-8")

    # validate
    assert cli.main(["codebook", "validate", str(src_yaml)]) == 0
    assert "Valid codebook: v1, 2 categories, 1 rules" in capsys.readouterr().out

    # write + export-csv
    cat_csv = tmp_path / "cats.csv"
    assert cli.main(["codebook", "write", str(proj), "--from", str(src_yaml), "--export-csv", str(cat_csv)]) == 0
    assert (proj / "codebook.yaml").exists() and cat_csv.exists()
    assert "v1" in capsys.readouterr().out

    # second write -> v2 + history
    assert cli.main(["codebook", "write", str(proj), "--from", str(src_yaml)]) == 0
    assert cli.main(["codebook", "history", str(proj)]) == 0
    assert "codebook_v1.yaml" in capsys.readouterr().out

    assert cli.main(["codebook", "show", str(proj)]) == 0
    show_out = capsys.readouterr().out
    assert "v2" in show_out and "any_suggestion" in show_out and "suggest_safe" in show_out

    # check --run: clean vs violated CSV, leaving CSV byte-identical
    run_clean = proj / "runs" / "r_clean"
    run_clean.mkdir(parents=True)
    pd.DataFrame([
        {"any_suggestion": 1, "suggest_safe": 1, "original_message": "m0", "row_id": 0},
        {"any_suggestion": 0, "suggest_safe": 0, "original_message": "m1", "row_id": 1},
    ]).to_csv(run_clean / "results_line_temp0_modeuser.csv", index=False)
    assert cli.main(["codebook", "check", str(proj), "--run", "r_clean"]) == 0

    run_bad = proj / "runs" / "r_bad"
    run_bad.mkdir(parents=True)
    bad_csv = run_bad / "results_line_temp0_modeuser.csv"
    pd.DataFrame([
        {"any_suggestion": 0, "suggest_safe": 1, "original_message": "m0", "row_id": 0},
    ]).to_csv(bad_csv, index=False)
    before = bad_csv.read_bytes()
    assert cli.main(["codebook", "check", str(proj), "--run", "r_bad"]) == 1
    out_bad = capsys.readouterr().out
    assert "1 row(s) with rule violations" in out_bad and "requires" in out_bad
    assert bad_csv.read_bytes() == before
    assert check_result_file(load_codebook(proj), bad_csv)[0][0] == 0
