import pytest

from conftest import ANALYSIS
from llmcoder.prompt import (CODE_ORDER, MANUSCRIPT_ORDER, STRATEGY_FOLDERS, assemble_prompt,
                             load_prompt_dir, user_message)
from parity import code_reference

FOLDERS = [ANALYSIS / "prompts" / "trust_promises_Ederer_Schneider",
           ANALYSIS / "prompts" / "managerial_leadership_Jordi_Cooper_v2"]
needs_analysis = pytest.mark.skipif(not ANALYSIS.exists(), reason="ANALYSIS path absent")


@needs_analysis
@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
@pytest.mark.parametrize("strategy", list(STRATEGY_FOLDERS))
def test_assemble_matches_code_pipeline(folder, strategy):
    assert assemble_prompt(load_prompt_dir(folder), strategy) == code_reference.prompt_for(folder, strategy)


@pytest.mark.parametrize("game", [None, 2, "2"])
def test_user_message_matches(game):
    assert user_message("hola", game) == code_reference.build_classification_user_message("hola", game)


REQ = ["role.txt", "context.txt", "classificationTask.txt", "constraints.txt", "format.txt"]


def _write(d, names):
    for n in names:
        (d / n).write_text(f"<{n}>", encoding="utf-8")


def test_manuscript_order(tmp_path):
    _write(tmp_path, REQ)
    s = load_prompt_dir(tmp_path)
    code = assemble_prompt(s, "zero-shot", CODE_ORDER)
    ms = assemble_prompt(s, "zero-shot", MANUSCRIPT_ORDER)
    assert code.index("<format.txt>") > code.index("<constraints.txt>")
    assert ms.index("<format.txt>") < ms.index("<constraints.txt>")
    assert sorted(code.split("\n")) == sorted(ms.split("\n"))


def test_missing_required_file_names_it(tmp_path):
    _write(tmp_path, [n for n in REQ if n != "constraints.txt"])
    with pytest.raises(FileNotFoundError, match="constraints.txt"):
        load_prompt_dir(tmp_path)


def test_case_insensitive_cot_file(tmp_path):
    _write(tmp_path, REQ + ["0ShotCoT.txt"])
    s = load_prompt_dir(tmp_path)
    assert s.zero_shot_cot == "<0ShotCoT.txt>"
    assert s.few_shot == ""


@pytest.mark.parametrize("strategy,filename,field", [("few-shot", "fewShot.txt", "few_shot"),
                                                     ("zero-shot-cot", "0shotCoT.txt", "zero_shot_cot"),
                                                     ("few-shot-cot", "few-shotCoT.txt", "few_shot_cot")])
def test_strategy_file_missing_or_empty_raises(tmp_path, strategy, filename, field):
    _write(tmp_path, REQ)
    missing = load_prompt_dir(tmp_path)  # strategy file absent
    with pytest.raises(ValueError, match=filename):
        assemble_prompt(missing, strategy)
    (tmp_path / filename).write_text("  \n", encoding="utf-8")  # present but blank
    with pytest.raises(ValueError, match="missing or empty"):
        assemble_prompt(load_prompt_dir(tmp_path), strategy)
    (tmp_path / filename).write_text("EXTRA", encoding="utf-8")
    assert assemble_prompt(load_prompt_dir(tmp_path), strategy).endswith("\nEXTRA")
    assemble_prompt(missing, "zero-shot")  # zero-shot needs no strategy file
