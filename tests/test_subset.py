import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.run import run_id
from tests.fakes import FakeProvider, ok, write_prompts
from tests.test_batch import FakeClaude, claude_ok


def _init_project_with_strata(tmp_path, n=40):
    csv = tmp_path / "chat.csv"
    df = pd.DataFrame({
        "msg": [f"mensaje {i}" for i in range(n)],
        "treat": ["A"] * (n // 4) + ["B"] * (n - n // 4),
        "subj": list(range(n)),
    })
    df.to_csv(csv, index=False, encoding="utf-8")
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg",
              "--keep-col", "subj", "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"])
    cli.main(["pii", str(proj)])
    return proj, csv


def _fake_online(monkeypatch, n, answer='{"a": 1, "b": 0}'):
    monkeypatch.setattr(cli, "get_key", lambda _p: "sk-fake")
    prov = FakeProvider([ok(answer)] * n)
    monkeypatch.setattr(cli, "make_provider", lambda _p, _k: prov)
    return prov


def test_rows_file_txt_and_csv_preserves_row_ids_and_export(tmp_path, monkeypatch):
    proj, _ = _init_project_with_strata(tmp_path, n=12)
    txt_file = tmp_path / "ids.txt"
    txt_file.write_text("2\n7\n10\n", encoding="utf-8")
    _fake_online(monkeypatch, 3)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--rows", str(txt_file)]) == 0
    (rdir,) = list(proj.glob("runs/*"))
    df = pd.read_csv(rdir / "results_line_tempdefault_modeuser.csv")
    assert list(df["row_id"]) == [2, 7, 10]
    assert list(df["original_message"]) == ["mensaje 2", "mensaje 7", "mensaje 10"]

    # Export subset run -> only those 3 rows with original row_ids
    out_root = tmp_path / "Results"
    assert cli.main(["export", str(proj), "--run", rdir.name, "--paper-layout", str(out_root),
                     "--project-name", "p1", "--paper"]) == 0
    exp = pd.read_csv(out_root / "claude" / "p1" / "fewshot" / "results_line_tempdefault_modeuser.csv")
    assert list(exp["row_id"]) == [2, 7, 10]

    # CSV file with row_id column + subset run_id differs from full run
    csv_file = tmp_path / "ids.csv"
    pd.DataFrame({"row_id": [1, 5], "note": ["x", "y"]}).to_csv(csv_file, index=False)
    _fake_online(monkeypatch, 2)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--rows", str(csv_file)]) == 0
    _fake_online(monkeypatch, 12)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground"]) == 0
    assert len(list(proj.glob("runs/*"))) == 3  # 2 subset runs + 1 full run, distinct run ids


def test_unknown_row_id_raises_clear_error(tmp_path, monkeypatch):
    proj, _ = _init_project_with_strata(tmp_path, n=5)
    bad = tmp_path / "bad.txt"
    bad.write_text("0\n99\n", encoding="utf-8")
    monkeypatch.setattr(cli, "get_key", lambda _p: "sk-fake")
    with pytest.raises(SystemExit, match="99"):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--foreground", "--rows", str(bad)])


def test_sample_seed_reproducibility_and_stratification(tmp_path, monkeypatch):
    proj, csv = _init_project_with_strata(tmp_path, n=40)  # 10 A, 30 B -> 1:3
    raw_df = pd.read_csv(csv)

    _fake_online(monkeypatch, 8)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--sample", "8", "--seed", "7", "--stratify", "treat"]) == 0
    (d1,) = list(proj.glob("runs/*"))
    ids1 = list(pd.read_csv(d1 / "results_line_tempdefault_modeuser.csv")["row_id"])
    counts = Counter(raw_df.loc[ids1, "treat"])
    assert counts == {"A": 2, "B": 6}  # exact 1:3 proportional split

    # Same seed -> same run id (reuses existing)
    _fake_online(monkeypatch, 0)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--sample", "8", "--seed", "7", "--stratify", "treat"]) == 0
    assert len(list(proj.glob("runs/*"))) == 1

    # Different seed -> different sample & different run id
    _fake_online(monkeypatch, 8)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--sample", "8", "--seed", "99", "--stratify", "treat"]) == 0
    dirs = [d for d in proj.glob("runs/*") if d != d1]
    assert len(dirs) == 1
    ids2 = list(pd.read_csv(dirs[0] / "results_line_tempdefault_modeuser.csv")["row_id"])
    assert ids1 != ids2


def test_subset_flag_conflicts_refused(tmp_path, monkeypatch):
    proj, _ = _init_project_with_strata(tmp_path, n=10)
    f = tmp_path / "ids.txt"
    f.write_text("0\n1\n", encoding="utf-8")
    monkeypatch.setattr(cli, "get_key", lambda _p: "sk-fake")
    with pytest.raises(SystemExit):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--rows", str(f), "--sample", "3"])
    with pytest.raises(SystemExit):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--stratify", "treat"])
    with pytest.raises(SystemExit):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--sample", "3", "--exclude-run", "abc"])
    with pytest.raises(SystemExit, match="nope"):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--sample", "3", "--stratify", "nope"])


def test_exclude_run_complement_pending_guard_and_frozen_spec(tmp_path, monkeypatch, capsys):
    proj, _ = _init_project_with_strata(tmp_path, n=20)
    # 1. Pilot of 10 rows
    pilot_ids = tmp_path / "pilot10.txt"
    pilot_ids.write_text("\n".join(str(i) for i in range(10)), encoding="utf-8")
    _fake_online(monkeypatch, 10)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--rows", str(pilot_ids)]) == 0
    (pilot_dir,) = list(proj.glob("runs/*"))

    # 2. Run rest (--exclude-run) -> codes rows 10..19 and prints Excluding 10 rows
    _fake_online(monkeypatch, 10)
    capsys.readouterr()
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--exclude-run", pilot_dir.name]) == 0
    out = capsys.readouterr().out
    assert f"Excluding 10 rows already coded in {pilot_dir.name}" in out
    rest_dirs = [d for d in proj.glob("runs/*") if d != pilot_dir]
    assert len(rest_dirs) == 1
    rest_dir = rest_dirs[0]
    rest_df = pd.read_csv(rest_dir / "results_line_tempdefault_modeuser.csv")
    assert list(rest_df["row_id"]) == list(range(10, 20))

    # 3. Pilot gains 5 more rows (simulate adding rows 10..14 into pilot result CSV)
    pfile = pilot_dir / "results_line_tempdefault_modeuser.csv"
    pdf = pd.read_csv(pfile)
    extra = pdf.iloc[:5].copy()
    extra["row_id"] = [10, 11, 12, 13, 14]
    pd.concat([pdf, extra], ignore_index=True).to_csv(pfile, index=False)

    # Re-issuing --exclude-run must refuse and name existing rest_dir, creating NO third run
    _fake_online(monkeypatch, 5)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--foreground", "--exclude-run", pilot_dir.name])
    assert rest_dir.name in str(e.value)
    assert len(list(proj.glob("runs/*"))) == 2

    # 4. Pending or ended-but-uncollected batch in excluded run is refused
    b_root = tmp_path / "b"
    b_root.mkdir()
    b_proj, _ = _init_project_with_strata(b_root, n=6)
    client = FakeClaude()
    monkeypatch.setattr(cli, "sdk_client", lambda _p, _k: client)
    assert cli.main(["run", str(b_proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--batch", "--sample", "2", "--seed", "1"]) == 0
    (bpilot,) = list(b_proj.glob("runs/*"))
    with pytest.raises(SystemExit, match="pending|uncollected"):
        cli.main(["run", str(b_proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--exclude-run", bpilot.name])

    # Ended-but-uncollected batch is also refused
    (bmeta,) = list((bpilot / "batches").glob("*.json"))
    mdata = json.loads(bmeta.read_text(encoding="utf-8"))
    mdata["status"] = "ended"
    bmeta.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(SystemExit, match="uncollected"):
        cli.main(["run", str(b_proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--exclude-run", bpilot.name])

    # --exclude-run combined with --rows codes (rows_file - excluded)
    sub_ids = tmp_path / "sub_ids.txt"
    sub_ids.write_text("8\n9\n18\n19\n", encoding="utf-8")
    _fake_online(monkeypatch, 2)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--rows", str(sub_ids), "--exclude-run", pilot_dir.name]) == 0
    combo_dirs = [d for d in proj.glob("runs/*") if d not in (pilot_dir, rest_dir)]
    assert len(combo_dirs) == 1
    assert list(pd.read_csv(combo_dirs[0] / "results_line_tempdefault_modeuser.csv")["row_id"]) == [18, 19]


# ---- Task 4: stratify by message length ----

def _rows(lengths):
    from llmcoder.dataset import Row
    return [Row(row_id=i, message="x" * n, game=None) for i, n in enumerate(lengths)]


def test_length_strata_terciles():
    from llmcoder.subset import length_strata
    rows = _rows(list(range(1, 10)))  # lengths 1..9
    s = length_strata(rows)
    assert [s[i] for i in range(9)] == ["L1"] * 3 + ["L2"] * 3 + ["L3"] * 3
    # ties go to the lower bucket
    s2 = length_strata(_rows([1, 2, 3, 3, 3, 9]))
    assert s2[2] == s2[3] == s2[4] == "L2" or s2[2] == s2[3] == s2[4] == "L1"
    assert s2[0] == "L1" and s2[5] == "L3"


def test_length_strata_all_same_length():
    from llmcoder.subset import length_strata, sample_rows
    rows = _rows([5] * 10)
    assert set(length_strata(rows).values()) == {"L1"}
    assert len(sample_rows(rows, 4, 42, stratify_length=True)) == 4
    two = length_strata(_rows([1, 1, 9, 9, 9, 9]))
    assert set(two.values()) == {"L1", "L2"}


def test_sample_with_length_reproducible():
    from llmcoder.subset import sample_rows
    rows = _rows([i % 17 + 1 for i in range(60)])
    a = sample_rows(rows, 12, 42, stratify_length=True)
    assert a == sample_rows(rows, 12, 42, stratify_length=True)
    assert len(a) == 12
    assert a != sample_rows(rows, 12, 43, stratify_length=True)
    # fewer rows than strata: still exactly N
    assert len(sample_rows(rows, 2, 42, stratify_length=True)) == 2
    with pytest.raises(ValueError, match="between 1 and 60"):
        sample_rows(rows, 61, 42, stratify_length=True)


def test_sample_without_length_unchanged():
    from llmcoder.subset import sample_row_ids, sample_rows
    rows = _rows([i % 17 + 1 for i in range(60)])
    ids = [r.row_id for r in rows]
    assert sample_rows(rows, 10, 42) == sample_row_ids(ids, 10, 42)
    assert sample_rows(rows, 10, 42) == sorted(random_sample(ids, 10, 42))
    strata = {i: "AB"[i % 2] for i in ids}
    assert sample_rows(rows, 10, 42, strata) == sample_row_ids(ids, 10, 42, strata)


def random_sample(ids, n, seed):
    import random
    return random.Random(seed).sample(sorted(ids), n)


def test_sample_combined_strata_counts():
    from llmcoder.subset import length_strata, sample_rows
    rows = _rows([(i % 9) + 1 for i in range(90)])
    game = {r.row_id: "AB"[r.row_id % 2] for r in rows}
    chosen = sample_rows(rows, 6, 42, game, stratify_length=True)
    assert len(chosen) == 6
    lens = length_strata(rows)
    keys = {f"{game[i]}|{lens[i]}" for i in chosen}
    assert len(keys) == 6  # every game x bucket stratum appears
    only_len = sample_rows(rows, 3, 42, stratify_length=True)
    assert {lens[i] for i in only_len} == {"L1", "L2", "L3"}


def test_cli_stratify_length_parses(tmp_path, monkeypatch):
    proj, _ = _init_project_with_strata(tmp_path, n=30)
    _fake_online(monkeypatch, 6)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--foreground", "--sample", "6", "--seed", "3", "--stratify-length",
                     "--stratify", "treat"]) == 0
    (d,) = list(proj.glob("runs/*"))
    assert len(pd.read_csv(d / "results_line_tempdefault_modeuser.csv")) == 6
    with pytest.raises(SystemExit, match="--stratify-length requires --sample"):
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--stratify-length"])
