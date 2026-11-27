import json

import pandas as pd

from llmcoder.export import paper_layout
from llmcoder.results import ResultFile, make_row, result_filename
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


def test_export_error_rows_follow_the_mode_of_each_error_line(tmp_path):
    run_dir, spec = _setup(tmp_path)
    for batch in (False, True):  # a result file per mode, row 2 missing in both
        rf = ResultFile(run_dir / result_filename(None, batch=batch), spec.label_keys, [])
        rf.append([make_row({"a": 1, "b": 0}, spec.dataset.rows[i], []) for i in (0, 1)])
    (run_dir / "errors.jsonl").write_text(
        json.dumps({"row_id": 2, "temperature": None, "batch": False, "error": "online-err"}) + "\n"
        + json.dumps({"row_id": 2, "temperature": None, "batch": True, "error": "batch-err"}) + "\n",
        encoding="utf-8")
    files = {f.name: pd.read_csv(f) for f in paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot")}
    assert files[result_filename(None, batch=False)].loc[2, "error"] == "online-err"
    assert files[result_filename(None, batch=True)].loc[2, "error"] == "batch-err"


def test_export_all_failed_temperature_uses_error_line_mode(tmp_path):
    run_dir, spec = _setup(tmp_path)  # spec.batch is False, but the failures came from a batch
    (run_dir / "errors.jsonl").write_text(
        "".join(json.dumps({"row_id": i, "temperature": 0.5, "batch": True, "error": f"e{i}"}) + "\n"
                for i in range(3)), encoding="utf-8")
    files = paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot")
    assert result_filename(0.5, batch=True) in {f.name for f in files}
    assert result_filename(0.5, batch=False) not in {f.name for f in files}


# ---- export --paper, run tokens, provenance ----
import re

import pytest

from llmcoder.export import PROVENANCE_FILE, ExportConflictError

# the file-name pattern metrics_analysis matches (Code/metrics_analysis.py)
METRICS_NAME = re.compile(r"^results(?:_(?:line|group|line_batch))?_temp(?P<temp>[^_]+)_mode(?P<mode>[^.]+)\.csv$")


def _as_run(run_dir, spec, n, temps=(None,), batch_modes=(False,)):
    """Relabel the run dir as run-n and give it a result file per temperature and mode."""
    data = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    data["run_label"] = f"run-{n}"
    (run_dir / "spec.json").write_text(json.dumps(data), encoding="utf-8")
    for t in temps:
        for b in batch_modes:
            rf = ResultFile(run_dir / result_filename(t, batch=b), spec.label_keys, [])
            rf.append([make_row({"a": 1, "b": 0}, spec.dataset.rows[i], []) for i in (0, 1, 2)])


def test_exported_names_match_metrics_analysis_regex_for_every_run_mode_and_temperature(tmp_path):
    for n in (1, 2, 3):
        run_dir, spec = make_spec_dir(tmp_path / f"r{n}")
        _as_run(run_dir, spec, n, temps=(0, 0.5, None), batch_modes=(False, True))
        files = paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot", include_errors=False)
        assert len(files) == 6
        for f in files:
            m = METRICS_NAME.match(f.name)
            assert m, f.name
            assert m["mode"] == "user"
            base, _, run = m["temp"].partition("-r")
            assert base in ("0", "0.5", "default") and run == ("" if n == 1 else str(n))
        names = {f.name for f in files}
        if n == 1:  # run 1 keeps today's names byte for byte
            assert names == {"results_line_temp0_modeuser.csv", "results_line_temp0.5_modeuser.csv",
                             "results_line_tempdefault_modeuser.csv", "results_line_batch_temp0_modeuser.csv",
                             "results_line_batch_temp0.5_modeuser.csv", "results_line_batch_tempdefault_modeuser.csv"}
        else:
            assert f"results_line_temp0-r{n}_modeuser.csv" in names
            assert f"results_line_batch_tempdefault-r{n}_modeuser.csv" in names


def test_result_filename_run_token():
    assert result_filename(0, batch=False, run=1) == "results_line_temp0_modeuser.csv"
    assert result_filename(None, batch=True, run=2) == "results_line_batch_tempdefault-r2_modeuser.csv"


def test_exporting_run1_then_run2_keeps_both(tmp_path):
    r1, spec1 = make_spec_dir(tmp_path / "a")
    r2, spec2 = make_spec_dir(tmp_path / "b")
    _as_run(r2, spec2, 2)
    root = tmp_path / "out"
    paper_layout(r1, root, "claude", "proj", "0shot", include_errors=False)
    paper_layout(r2, root, "claude", "proj", "0shot", include_errors=False)
    folder = root / "claude" / "proj" / "0shot"
    assert sorted(p.name for p in folder.glob("*.csv")) == ["results_line_tempdefault-r2_modeuser.csv",
                                                           "results_line_tempdefault_modeuser.csv"]
    prov = json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert prov == {"results_line_tempdefault_modeuser.csv": r1.name,
                    "results_line_tempdefault-r2_modeuser.csv": r2.name}


def test_foreign_file_refuses_and_overwrite_replaces(tmp_path):
    run_dir, spec = make_spec_dir(tmp_path)
    folder = tmp_path / "out" / "claude" / "proj" / "0shot"
    folder.mkdir(parents=True)
    foreign = folder / "results_line_tempdefault_modeuser.csv"
    foreign.write_text("original paper file", encoding="utf-8")
    with pytest.raises(ExportConflictError) as e:
        paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot", include_errors=False)
    assert foreign.name in str(e.value) and "--overwrite" in str(e.value)
    assert foreign.read_text(encoding="utf-8") == "original paper file"
    paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot", include_errors=False, overwrite=True)
    assert pd.read_csv(foreign).shape[0] == 2


def test_file_from_another_run_refuses(tmp_path):
    r1, _ = make_spec_dir(tmp_path / "a")
    paper_layout(r1, tmp_path / "out", "claude", "proj", "0shot", include_errors=False)
    other, _ = make_spec_dir(tmp_path / "b")
    other = other.rename(other.parent / "someotherrun")  # same project, a different run id
    with pytest.raises(ExportConflictError):
        paper_layout(other, tmp_path / "out", "claude", "proj", "0shot", include_errors=False)


def test_reexporting_the_same_run_succeeds(tmp_path):
    run_dir, spec = make_spec_dir(tmp_path)
    for _ in range(2):
        files = paper_layout(run_dir, tmp_path / "out", "claude", "proj", "0shot", include_errors=False)
        assert len(files) == 1


def test_cli_export_paper_drops_keep_columns_and_overwrite_flag(tmp_path, monkeypatch):
    from llmcoder import cli
    from tests.fakes import FakeProvider, ok, write_csv, write_prompts
    csv = write_csv(tmp_path / "data")
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--game-col", "game",
                     "--keep-col", "subj", "--prompts", str(write_prompts(tmp_path / "pr")),
                     "--labels", "a,b"]) == 0
    cli.main(["pii", str(proj)])
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test")
    fake = FakeProvider([ok('{"a": 1, "b": 0}'), ok("not a dict"), ok('{"a": 1, "b": 0}')])
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: fake)
    cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot", "--foreground"])
    (run,) = [p.name for p in (proj / "runs").iterdir()]

    plain, paper = tmp_path / "plain", tmp_path / "paper"
    base = ["export", str(proj), "--run", run, "--project-name", "p"]
    assert cli.main([*base, "--paper-layout", str(plain)]) == 0
    assert cli.main([*base, "--paper-layout", str(paper), "--paper"]) == 0
    name = "results_line_tempdefault_modeuser.csv"
    assert list(pd.read_csv(plain / "claude/p/fewshot" / name).columns) == [
        "a", "b", "original_message", "row_id", "subj", "error"]  # default export unchanged
    out = pd.read_csv(paper / "claude/p/fewshot" / name)
    assert list(out.columns) == ["a", "b", "original_message", "row_id", "error"]  # exactly Code/ shape
    assert out["error"].notna().sum() == 1
    # without provenance the existing file is foreign: the CLI refuses and names --overwrite
    (paper / "claude/p/fewshot" / PROVENANCE_FILE).unlink()
    with pytest.raises(SystemExit) as e:
        cli.main([*base, "--paper-layout", str(paper), "--paper"])
    assert name in str(e.value) and "--overwrite" in str(e.value)
    assert cli.main([*base, "--paper-layout", str(paper), "--paper", "--overwrite"]) == 0
