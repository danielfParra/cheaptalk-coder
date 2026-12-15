"""project.yaml label_keys follow codebook.yaml when the prompt's task is built from the codebook."""
import pytest
import yaml

from llmcoder import cli
from llmcoder.codebook import Category, Codebook, to_dict, write_codebook
from llmcoder.project import load_project, sync_label_keys
from llmcoder.run import load_spec
from tests.fakes import write_csv, write_prompts

MODEL = "claude-haiku-5-5"
RUN = ["--model", MODEL, "--strategy", "zero-shot"]


def _cb(*names):
    return Codebook(categories=[Category(name=n, definition=f"{n} def.") for n in names])


@pytest.fixture
def started(monkeypatch):
    seen = []
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    monkeypatch.setattr(cli, "start_background", lambda spec_path, env: seen.append(spec_path) or 1)
    return seen


def _labels_project(tmp_path, prompts=False):
    csv = write_csv(tmp_path / "src")
    p = tmp_path / "proj"
    argv = ["init", str(p), "--csv", str(csv), "--message-col", "msg", "--labels", "old_a,old_b"]
    if prompts:
        argv += ["--prompts", str(write_prompts(tmp_path / "pr"))]
    assert cli.main(argv) == 0
    assert cli.main(["pii", str(p)]) == 0
    return p


def test_codebook_write_updates_labels_for_a_codebook_built_task(tmp_path, capsys):
    p = _labels_project(tmp_path)
    (tmp_path / "cb.yaml").write_text(yaml.safe_dump(to_dict(_cb("coop", "threat"))), encoding="utf-8")
    assert cli.main(["codebook", "write", str(p), "--from", str(tmp_path / "cb.yaml")]) == 0
    assert load_project(p)["label_keys"] == ["coop", "threat"]
    assert "coop, threat" in capsys.readouterr().out


def test_create_categories_updates_labels(tmp_path):
    from llmcoder.create import create_categories
    from llmcoder.dataset import load_dataset
    from llmcoder.catalog import GenerationConfig
    from tests.fakes import FakeProvider, ok
    from llmcoder.project import load_project_dataset
    p = _labels_project(tmp_path)
    ds = load_project_dataset(load_project(p))
    prov = FakeProvider([ok("{'coordination': 'Coordinates strategy.', 'threat': 'Threatens.'}")])
    create_categories(p, ds, "Prompt.", GenerationConfig(MODEL, "low", "adaptive"), prov)
    assert load_project(p)["label_keys"] == ["coordination", "threat"]


def test_run_setup_repairs_a_project_whose_codebook_was_written_behind_its_back(tmp_path, started, capsys):
    p = _labels_project(tmp_path)
    write_codebook(p, _cb("coop", "threat"))  # as an older version of the tool left it
    assert load_project(p)["label_keys"] == ["old_a", "old_b"]
    assert cli.main(["run", str(p), *RUN]) == 0
    assert load_spec(started[-1]).label_keys == ["coop", "threat"]
    assert "label" in capsys.readouterr().err.lower()


def test_prompt_file_project_keeps_its_labels_and_warns(tmp_path):
    p = _labels_project(tmp_path, prompts=True)
    write_codebook(p, _cb("coop", "threat"))
    msg = sync_label_keys(p)
    assert load_project(p)["label_keys"] == ["old_a", "old_b"]
    assert msg and "format.txt" in msg


def test_no_codebook_or_matching_labels_is_a_no_op(tmp_path):
    p = _labels_project(tmp_path)
    assert sync_label_keys(p) is None
    write_codebook(p, _cb("old_a", "old_b"))
    assert sync_label_keys(p) is None


def _fake_run(p, rid, keys, values):
    """A finished run directory: spec.json recording `keys` and one result file."""
    import json
    from llmcoder.project import load_project_dataset
    from llmcoder.results import ResultFile, make_row, result_filename
    rdir = p / "runs" / rid
    rdir.mkdir(parents=True)
    (rdir / "spec.json").write_text(json.dumps({"label_keys": keys}), encoding="utf-8")
    ds = load_project_dataset(load_project(p))
    rf = ResultFile(rdir / result_filename(None, batch=False), keys, [])
    rf.append([make_row(dict(zip(keys, v)), ds.rows[i], []) for i, v in enumerate(values)])


def test_agreement_and_export_of_old_runs_use_the_runs_own_labels(tmp_path, capsys):
    import pandas as pd
    from llmcoder.review import export_coded_csv
    p = _labels_project(tmp_path)
    write_codebook(p, _cb("coop", "threat"))
    sync_label_keys(p)
    _fake_run(p, "r1", ["coop", "threat"], [(1, 0), (0, 1), (1, 1)])
    _fake_run(p, "r2", ["coop", "threat"], [(1, 0), (0, 1), (0, 1)])
    (tmp_path / "cb2.yaml").write_text(yaml.safe_dump(to_dict(_cb("cooperation", "threat"))), encoding="utf-8")
    assert cli.main(["codebook", "write", str(p), "--from", str(tmp_path / "cb2.yaml")]) == 0
    assert load_project(p)["label_keys"] == ["cooperation", "threat"]
    capsys.readouterr()
    assert cli.main(["agree", str(p), "--runs", "r1", "r2"]) == 0
    out = capsys.readouterr().out
    assert "coop " in out and "cooperation" not in out
    df = pd.read_csv(export_coded_csv(p, ["r1", "r2"], p / "exports" / "c.csv"))
    assert "coop" in df.columns and df["coop"].notna().all()


def test_runs_coded_with_different_labels_are_refused(tmp_path):
    p = _labels_project(tmp_path)
    _fake_run(p, "r1", ["coop", "threat"], [(1, 0), (0, 1), (1, 1)])
    _fake_run(p, "r2", ["cooperation", "threat"], [(1, 0), (0, 1), (0, 1)])
    with pytest.raises(SystemExit, match="different labels.*r1.*r2"):
        cli.main(["agree", str(p), "--runs", "r1", "r2"])


def test_init_labels_create_run_then_run_through_the_cli(tmp_path, started, monkeypatch):
    from tests.fakes import FakeProvider, ok
    p = _labels_project(tmp_path)
    prov = FakeProvider([ok("{'coordination': 'Coordinates strategy.', 'threat': 'Threatens.'}")])
    monkeypatch.setattr(cli, "make_provider", lambda name, key: prov)
    assert cli.main(["create", "run", str(p), "--model", MODEL, "--yes"]) == 0
    assert cli.main(["run", str(p), *RUN]) == 0
    assert load_spec(started[-1]).label_keys == ["coordination", "threat"]


def test_web_agreement_explains_mixed_labels(tmp_path):
    from tests.fakes import web_client
    p = _labels_project(tmp_path)
    _fake_run(p, "r1", ["coop", "threat"], [(1, 0), (0, 1), (1, 1)])
    _fake_run(p, "r2", ["cooperation", "threat"], [(1, 0), (0, 1), (0, 1)])
    c = web_client(p)
    page = c.get("/agreement", params={"runs": ["r1", "r2"]})
    assert page.status_code == 200 and "different labels" in page.text
    assert c.post("/agreement/save", data={"runs": ["r1", "r2"]}).status_code == 400
    assert not (p / "agreement").exists()


def _renamed_project_with_runs(tmp_path):
    """r1 coded under (coop, threat); the codebook then renamed coop; r2 and r3 coded under the new names."""
    from llmcoder.codebook import Rule
    p = _labels_project(tmp_path)
    write_codebook(p, Codebook(categories=[Category(name="coop", definition="c."), Category(name="threat", definition="t.")],
                               rules=[Rule(type="requires", child="threat", parent="coop")]))
    sync_label_keys(p)
    _fake_run(p, "r1", ["coop", "threat"], [(1, 0), (0, 1), (1, 1)])
    write_codebook(p, Codebook(categories=[Category(name="cooperation", definition="c."),
                                           Category(name="threat", definition="t.")],
                               rules=[Rule(type="requires", child="threat", parent="cooperation")]))
    sync_label_keys(p)
    _fake_run(p, "r2", ["cooperation", "threat"], [(1, 0), (0, 1), (1, 1)])
    _fake_run(p, "r3", ["cooperation", "threat"], [(1, 0), (1, 1), (1, 1)])
    return p


def test_workbench_defaults_to_runs_with_the_current_labels(tmp_path):
    from tests.fakes import web_client
    p = _renamed_project_with_runs(tmp_path)
    c = web_client(p)
    for url in ("/review", "/agreement"):
        r = c.get(url)
        assert r.status_code == 200, url
        assert "different labels" not in r.text
    assert 'value="r1" checked' not in c.get("/agreement").text


def test_old_runs_are_not_checked_against_a_renamed_codebook(tmp_path):
    from llmcoder.review import collect_flagged_rows
    p = _renamed_project_with_runs(tmp_path)
    _fake_run(p, "r4", ["coop", "threat"], [(1, 0), (0, 1), (1, 1)])
    flagged = collect_flagged_rows(p, ["r1", "r4"])
    assert not any("rule_violation" in f.reasons for f in flagged)  # the new codebook's rules name other labels


def test_review_saved_under_old_labels_is_not_reported_as_applied(tmp_path):
    import pandas as pd
    from llmcoder.review import ReviewDecision, export_coded_csv, save_review
    p = _renamed_project_with_runs(tmp_path)
    save_review(p, ReviewDecision(row_id=0, action="override", labels={"coop": 0, "threat": 1}))
    df = pd.read_csv(export_coded_csv(p, ["r2", "r3"], p / "exports" / "c.csv")).set_index("row_id")
    assert df.loc[0, "review_source"] == "review"  # threat still applies
    save_review(p, ReviewDecision(row_id=1, action="override", labels={"coop": 1}))
    df = pd.read_csv(export_coded_csv(p, ["r2", "r3"], p / "exports" / "c.csv")).set_index("row_id")
    assert df.loc[1, "review_source"] == "model"
