"""Parity with the paper pipeline (ANALYSIS/Code) and its analysis scripts. Nothing under ANALYSIS is written."""
import importlib
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.catalog import request_payload
from llmcoder.keys import set_key
from llmcoder.prompt import STRATEGY_FOLDERS
from tests.conftest import ANALYSIS
from tests.fakes import FakeProvider, ok
from tests.parity import code_reference as ref
from tests.parity import irr_reference

pytestmark = pytest.mark.skipif(not Path(ANALYSIS).exists(), reason="ANALYSIS tree not available")

PAPER = "trust_promises_Ederer_Schneider"


def _paths():
    a = Path(ANALYSIS)
    return a / "Data" / PAPER, a / "prompts" / PAPER


def _format_keys(prompt_dir):
    """Label keys as the prompt's format.txt lists them ("- 'key'" lines)."""
    return re.findall(r"^- '(\w+)'", (prompt_dir / "format.txt").read_text(encoding="utf-8"), re.M)


def _newest_mtime(*roots):
    return max((p.stat().st_mtime_ns for r in roots for p in Path(r).rglob("*")), default=0)


def test_end_to_end_trust_promises(tmp_path, monkeypatch):
    data, prompts = _paths()
    keys = _format_keys(prompts)
    assert keys == ["is_promise", "is_efficiency", "is_ethics", "uninformative"]
    df = pd.read_csv(data / "classify.csv").dropna(subset=["message"]).reset_index(drop=True)

    project = tmp_path / "proj"
    assert cli.main(["init", str(project), "--csv", str(data / "classify.csv"), "--message-col", "message",
                     "--prompts", str(prompts), "--labels", ",".join(keys)]) == 0
    assert cli.main(["pii", str(project)]) == 0
    set_key("chatgpt", "not-a-real-key")
    answer = str({k: 1 if k == "is_promise" else 0 for k in keys})
    fake = FakeProvider([ok(answer) for _ in range(2 * len(df))])
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: fake)
    assert cli.main(["run", str(project), "--model", "gpt-5.4-mini", "--strategy", "few-shot",
                     "--temp", "0", "1", "--foreground", "--accept-pii"]) == 0
    assert len(fake.calls) == 2 * len(df)

    (run,) = [p.name for p in (project / "runs").iterdir()]
    results = tmp_path / "Results"
    assert cli.main(["export", str(project), "--run", run, "--paper-layout", str(results),
                     "--project-name", PAPER]) == 0
    folder = results / "gpt" / PAPER / STRATEGY_FOLDERS["few-shot"]
    assert sorted(folder.glob("*.csv")) == [folder / "results_line_temp0_modeuser.csv",
                                        folder / "results_line_temp1_modeuser.csv"]
    for f in folder.glob("*.csv"):
        out = pd.read_csv(f)
        assert list(out["row_id"]) == list(range(len(df)))
        assert list(out.columns) == [*keys, "original_message", "row_id"]
        assert list(out["original_message"]) == list(df["message"])

    expected_prompt = ref.prompt_for(prompts, "few-shot")
    expected_users = sorted(ref.build_classification_user_message(m, None) for m in df["message"])
    assert {c["messages"][0]["content"] for c in fake.calls} == {expected_prompt}
    assert sorted(c["messages"][-1]["content"] for c in fake.calls) == sorted(expected_users * 2)
    assert sorted(c["temperature"] for c in fake.calls) == [0] * len(df) + [1] * len(df)

    temps = irr_reference.load_temp_files("gpt", PAPER, "fewshot", results)
    assert sorted(temps) == ["0", "1"]
    assert all(list(t.index) == list(range(len(df))) for t in temps.values())


def _import_metrics_analysis(monkeypatch, tmp_path):
    """Import Code/metrics_analysis with every output path inside tmp_path (its module-level main() would
    otherwise rewrite the tables and PNGs under ANALYSIS/Results). Returns (module, output root)."""
    code_dir = Path(ANALYSIS) / "Code"
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(code_dir)
    monkeypatch.syspath_prepend(str(code_dir))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in ("metrics_analysis", "utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # metrics_analysis ends with a module-level `main()` that evaluates every file under
    # utils.RESULTS_PATH and writes tables/PNGs there. Point the paths at an empty temp tree BEFORE
    # the import (it does `from utils import *`), so that call finds nothing and writes nothing.
    out_root = tmp_path / "metrics_out"
    import dotenv  # utils calls load_dotenv() at import: keep the paper's API keys out of os.environ
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    utils = importlib.import_module("utils")
    monkeypatch.setattr(utils, "RESULTS_PATH", str(out_root))
    monkeypatch.setattr(utils, "DATA_PATH", str(tmp_path / "no_data"))
    ma = importlib.import_module("metrics_analysis")
    assert ma.RESULTS_PATH == str(out_root) and ma.DATA_PATH == str(tmp_path / "no_data")
    assert not out_root.exists()  # import-time main() was a no-op
    return ma, out_root


PAPER1 = "managerial_leadership_Jordi_Cooper"


def test_end_to_end_paper1_matches_code(tmp_path, monkeypatch, capsys):
    analysis = Path(ANALYSIS)
    data = analysis / "Data" / PAPER1
    prompts = analysis / "prompts" / (PAPER1 + "_v2")
    guarded = [analysis / "Data", analysis / "prompts", analysis / "Code", analysis / "Results",
               analysis / "IRR_analysis"]
    before = _newest_mtime(*guarded)

    # First rows of the paper's classify.csv (a copy outside the project: init refuses CSVs inside it).
    raw = pd.read_csv(data / "classify.csv").head(25)
    src = tmp_path / "source" / "classify.csv"
    src.parent.mkdir()
    raw.to_csv(src, index=False, encoding="utf-8")
    df = pd.read_csv(src).dropna(subset=["message"]).reset_index(drop=True)  # Code/ line 700
    assert 15 <= len(df) and df["game"].notna().all()  # the paper data has no NaN game

    project = tmp_path / "proj"
    # No --game-col and no --keep-col: init defaults to the 'game' column, as Code/ line 703 does.
    assert cli.main(["init", str(project), "--csv", str(src), "--message-col", "message", "--prompts",
                     str(prompts), "--labels-from-paper", PAPER1]) == 0
    assert "'game'" in capsys.readouterr().out
    assert cli.main(["pii", str(project)]) == 0
    set_key("claude", "not-a-real-key")
    answer = str({**{k: 0 for k in ref.EXPECTED_LABEL_KEYS if k != "discuss_coordinate"},
                  "discuss_coordinte": 1})  # a legacy typo that parse_llm_dict normalizes
    fake = FakeProvider([ok(answer) for _ in range(len(df))])
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: fake)
    assert cli.main(["run", str(project), "--model", "claude-sonnet-4-6", "--strategy", "few-shot",
                     "--temp", "0", "--foreground", "--accept-pii"]) == 0
    assert len(fake.calls) == len(df)

    (run,) = [p.name for p in (project / "runs").iterdir()]
    results = tmp_path / "Results"
    assert cli.main(["export", str(project), "--run", run, "--paper-layout", str(results),
                     "--project-name", PAPER1, "--paper"]) == 0
    exported = results / "claude" / PAPER1 / "fewshot" / "results_line_temp0_modeuser.csv"
    out = pd.read_csv(exported)
    assert list(out.columns) == [*ref.EXPECTED_LABEL_KEYS, "original_message", "row_id"]
    assert list(out["row_id"]) == list(range(len(df))) and list(out["original_message"]) == list(df["message"])
    assert (out["discuss_coordinate"] == 1).all() and "discuss_coordinte" not in out.columns  # alias normalized
    assert (out["any_suggestion"] == 0).all()
    want = ref.parse_llm_dict(answer)  # Code/'s own parser, verbatim
    assert all(dict(row) == want for row in out[ref.EXPECTED_LABEL_KEYS].to_dict("records"))

    expected_prompt = ref.prompt_for(prompts, "few-shot")
    assert {c["system"][0]["text"] for c in fake.calls} == {expected_prompt}
    expected_users = sorted(ref.build_classification_user_message(r["message"], r["game"]) for _, r in df.iterrows())
    assert any("The actual game being played this period is: Game " in u for u in expected_users)
    assert sorted(c["messages"][0]["content"] for c in fake.calls) == expected_users
    assert {c["temperature"] for c in fake.calls} == {0}

    assert _newest_mtime(*guarded) == before  # nothing under ANALYSIS was written


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_paper1_export_feeds_paper_evaluation(tmp_path, monkeypatch):
    """fake run -> `export --paper` -> Code/metrics_analysis.paper_evaluation, every output inside tmp_path."""
    analysis = Path(ANALYSIS)
    data = analysis / "Data" / PAPER1
    prompts = analysis / "prompts" / (PAPER1 + "_v2")
    guarded = [analysis / "Results", analysis / "IRR_analysis", analysis / "Data", analysis / "Code"]
    before = _newest_mtime(*guarded)

    src = tmp_path / "source" / "classify.csv"
    src.parent.mkdir()
    pd.read_csv(data / "classify.csv").head(25).to_csv(src, index=False, encoding="utf-8")
    n = len(pd.read_csv(src).dropna(subset=["message"]))
    project = tmp_path / "proj"
    assert cli.main(["init", str(project), "--csv", str(src), "--message-col", "message", "--prompts",
                     str(prompts), "--labels-from-paper", PAPER1, "--keep-col", "session"]) == 0
    assert cli.main(["pii", str(project)]) == 0
    set_key("claude", "not-a-real-key")
    # Alternating 0/1 answers: every label has both values, which the paper's alpha code needs.
    answers = [ok(str({k: i % 2 for k in ref.EXPECTED_LABEL_KEYS})) for i in range(n)]
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: FakeProvider(answers))
    assert cli.main(["run", str(project), "--model", "claude-sonnet-4-6", "--strategy", "few-shot",
                     "--temp", "0", "--foreground", "--accept-pii"]) == 0
    (run,) = [p.name for p in (project / "runs").iterdir()]
    results = tmp_path / "Results"
    assert cli.main(["export", str(project), "--run", run, "--paper-layout", str(results),
                     "--project-name", PAPER1, "--paper"]) == 0
    exported = results / "claude" / PAPER1 / "fewshot" / "results_line_temp0_modeuser.csv"
    assert list(pd.read_csv(exported).columns) == [*ref.EXPECTED_LABEL_KEYS, "original_message", "row_id"]

    ma, out_root = _import_metrics_analysis(monkeypatch, tmp_path)
    table_dir = out_root / "claude" / ma.PAPERS[1]["path"] / "fewshot"
    table_dir.mkdir(parents=True)
    ma.paper_evaluation(1, str(data / "real_answers.csv"), str(exported), "fewshot", 0, "user", "claude")
    table = pd.read_csv(table_dir / "results_paper_1_temp0_modeuser_typefewshot.csv")
    assert list(table["tag"]) == ma.PAPERS[1]["labels"]
    assert table["accuracy"].between(0, 1).all()
    assert (table_dir / "results_paper_1_temp0_modeuser_typefewshot.png").exists()
    assert _newest_mtime(*guarded) == before  # nothing under ANALYSIS was written


PROMPT, USER = "SYSTEM PROMPT", "USER MESSAGE"


def _payload(model, temps):
    gen = cli.resolve_generation(model, None, None, temps)
    return request_payload(gen, PROMPT, USER, temps[0] if temps else None)


def test_paper_models_payloads():
    # Claude Sonnet 4.6: temperature needs thinking disabled; Code/ used max_tokens=4096, no thinking param.
    p = _payload("claude-sonnet-4-6", [0])
    assert p["temperature"] == 0
    assert p["system"][0]["text"] == PROMPT and p["messages"] == [{"role": "user", "content": USER}]
    assert p["thinking"] == {"type": "disabled"} and p["output_config"] == {"effort": "high"}
    assert p["max_tokens"] == 8192

    # GPT-5.4-mini: temperature needs reasoning effort none.
    p = _payload("gpt-5.4-mini", [0])
    assert p["temperature"] == 0 and p["reasoning_effort"] == "none" and p["max_completion_tokens"] == 8192
    assert p["messages"] == [{"role": "system", "content": PROMPT}, {"role": "user", "content": USER}]

    # Gemini 3 Flash preview: the catalog says no temperature (Code/ sent one; pending the live check).
    with pytest.raises(SystemExit):
        cli.resolve_generation("gemini-3-flash-preview", None, None, [0])
    p = _payload("gemini-3-flash-preview", [])
    assert "temperature" not in p
    assert p["contents"] == PROMPT + "\n\n" + USER
    assert p["config"] == {"max_output_tokens": 8192, "thinking_config": {"thinking_level": "high"}}


def test_gemini_request_matches_code():
    # Code/text_llms_new.py lines 511-515: contents=base_prompt + "\n\n" + user_prompt, no system_instruction.
    prompt = ref.prompt_for(_paths()[1], "few-shot")
    user = ref.build_classification_user_message("hola mundo", "A")
    for model in ("gemini-3-flash-preview", "gemini-4-neon"):
        gen = cli.resolve_generation(model, None, None, [])
        p = request_payload(gen, prompt, user)
        assert p["contents"] == prompt + "\n\n" + user
        assert "system_instruction" not in p["config"]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
def test_metrics_analysis_reads_export(tmp_path, monkeypatch):
    analysis = Path(ANALYSIS)
    code_dir = analysis / "Code"
    data, prompts = _paths()
    guarded = [analysis / "Results", analysis / "IRR_analysis", analysis / "Data", analysis / "Code"]
    before = _newest_mtime(*guarded)

    ma, out_root = _import_metrics_analysis(monkeypatch, tmp_path)
    (out_root / "gpt" / ma.PAPERS[3]["path"] / "fewshot").mkdir(parents=True)

    # exported file: one row per message of real_answers.csv, with the engine's columns
    keys = _format_keys(prompts)
    real = pd.read_csv(data / "real_answers.csv")
    msgs = real["message"].dropna().reset_index(drop=True)
    exported = tmp_path / "results_line_temp0_modeuser.csv"
    out = pd.DataFrame({k: 1 for k in keys}, index=range(len(msgs)))
    out["original_message"], out["row_id"] = msgs, range(len(msgs))
    out.to_csv(exported, index=False)

    # Code/'s paper ids: trust_promises is paper 3 (paper 2 is commented out in metrics_analysis.PAPERS).
    ma.paper_evaluation(3, str(data / "real_answers.csv"), str(exported), "fewshot", 0, "user", "gpt")

    table = pd.read_csv(out_root / "gpt" / ma.PAPERS[3]["path"] / "fewshot"
                        / "results_paper_3_temp0_modeuser_typefewshot.csv")
    assert list(table["tag"]) == ma.PAPERS[3]["labels"] == ["is_promise", "is_efficiency", "is_ethics"]
    assert _newest_mtime(*guarded) == before  # nothing under ANALYSIS was written
