import json

import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.catalog import request_payload
from llmcoder.parse import PAPER_ALIASES, PAPER_LABEL_KEYS
from llmcoder.project import init_project, load_project
from tests.fakes import FakeProvider, ok, write_csv, write_prompts

PAPER = "managerial_leadership_Jordi_Cooper"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    proj = tmp_path / "proj"
    csv = write_csv(tmp_path.parent / (tmp_path.name + "_data"))
    prompts = write_prompts(tmp_path / "prompts_src")
    return proj, csv, prompts


def init(env):
    proj, csv, prompts = env
    argv = ["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--game-col", "game",
            "--keep-col", "subj", "--prompts", str(prompts), "--labels", "a,b"]
    assert cli.main(argv) == 0
    return proj


def fake(monkeypatch, n):
    p = FakeProvider([ok('{"a": 1, "b": 0}')] * n)
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: p)
    return p


RUN = ["--model", "claude-haiku-5-5", "--strategy", "few-shot", "--foreground"]


def result_files(proj):
    return sorted(proj.glob("runs/*/results_line_*.csv"))


def test_init_refuses_csv_inside_project(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    csv = write_csv(proj)
    with pytest.raises(ValueError, match="outside"):
        init_project(proj, csv, "msg", None, [], write_prompts(tmp_path / "p"), ["a"])


def test_init_writes_project_yaml(env):
    proj = init(env)
    cfg = load_project(proj)
    assert cfg["message_col"] == "msg" and cfg["game_col"] == "game" and cfg["keep_cols"] == ["subj"]
    assert cfg["label_keys"] == ["a", "b"] and cfg["section_order"] == "code"
    assert cfg["prompts_dir"] == "prompts" and len(cfg["csv_sha256"]) == 64
    assert cfg["pii"] == {"scanned": False, "hits": 0, "accepted": False}
    assert (proj / "prompts" / "role.txt").exists()
    sendable = pd.read_csv(proj / "data" / "sendable.csv")
    assert "subj" not in sendable.columns


def test_init_labels_from_paper_stores_aliases(env):
    proj, csv, prompts = env
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts", str(prompts),
                     "--labels-from-paper", PAPER]) == 0
    cfg = load_project(proj)
    assert cfg["label_keys"] == PAPER_LABEL_KEYS[PAPER] and cfg["label_aliases"] == PAPER_ALIASES[PAPER]


def test_run_requires_pii_ack(env, monkeypatch):
    proj = init(env)
    fake(monkeypatch, 3)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN])
    assert "llmcoder pii" in str(e.value)
    assert not result_files(proj)


def test_pii_hits_block_until_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "k")
    csv = write_csv(tmp_path.parent / (tmp_path.name + "_data2"), ["hola a@b.com", "dos", "tres"])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts",
              str(write_prompts(tmp_path / "p")), "--labels", "a,b"])
    assert cli.main(["pii", str(proj)]) == 0
    assert "0 email a@b.com" in capsys.readouterr().out
    assert load_project(proj)["pii"] == {"scanned": True, "hits": 1, "accepted": False}
    fake(monkeypatch, 3)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN])
    assert "--accept-pii" in str(e.value)
    assert cli.main(["run", str(proj), *RUN, "--accept-pii"]) == 0
    assert load_project(proj)["pii"]["accepted"] is True
    assert len(result_files(proj)) == 1


def test_accept_pii_before_scan_refused(env):
    proj = init(env)
    with pytest.raises(SystemExit):
        cli.main(["run", str(proj), *RUN, "--accept-pii"])
    assert load_project(proj)["pii"]["accepted"] is False


def test_cli_run_foreground_with_fake(env, monkeypatch, capsys):
    proj = init(env)
    cli.main(["pii", str(proj)])
    p = fake(monkeypatch, 3)
    assert cli.main(["run", str(proj), *RUN]) == 0
    out = capsys.readouterr()
    assert "sk-test-secret" not in out.out + out.err
    (res,) = result_files(proj)
    df = pd.read_csv(res)
    assert list(df.columns) == ["a", "b", "original_message", "row_id", "subj"]
    assert sorted(df["row_id"]) == [0, 1, 2] and len(p.calls) == 3
    assert (res.parent / "spec.json").exists() and (res.parent / "manifest.json").exists()
    assert "done" in out.out.lower()


def test_runs_creates_labels(env, monkeypatch):
    proj = init(env)
    cli.main(["pii", str(proj)])
    fake(monkeypatch, 6)
    assert cli.main(["run", str(proj), *RUN, "--runs", "2"]) == 0
    files = result_files(proj)
    assert len(files) == 2 and len({f.parent.name for f in files}) == 2
    labels = {json.loads((f.parent / "spec.json").read_text())["run_label"] for f in files}
    assert labels == {"run-1", "run-2"}


def test_run_refuses_changed_csv(env):
    proj = init(env)
    cli.main(["pii", str(proj)])
    env[1].write_text("msg,game,subj\nnuevo,A,1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN])
    assert "SHA-256" in str(e.value)


def test_background_passes_key_only_in_env(env, monkeypatch, capsys):
    proj = init(env)
    cli.main(["pii", str(proj)])
    seen = {}

    def fake_start(spec_path, env):
        seen.update(spec_path=spec_path, env=env)
        return 4242

    monkeypatch.setattr(cli, "start_background", fake_start)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot"]) == 0
    out = capsys.readouterr().out
    assert seen["env"]["LLMCODER_KEY_CLAUDE"] == "sk-test-secret" and "sk-test-secret" not in out
    assert "4242" in out and seen["spec_path"].name == "spec.json" and seen["spec_path"].exists()


def test_batch_submits_per_temperature(env, monkeypatch, capsys):
    proj = init(env)
    cli.main(["pii", str(proj)])
    calls = []
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: "client")
    monkeypatch.setattr(cli, "submit_batch", lambda spec, t, client: calls.append(t) or f"batch_{t}")
    argv = ["run", str(proj), "--model", "claude-sonnet-4-6", "--strategy", "few-shot", "--batch",
            "--temp", "0", "0.5"]
    assert cli.main(argv) == 0
    assert calls == [0, 0.5]
    out = capsys.readouterr().out
    assert "batch_0" in out and "batch_0.5" in out and "sk-test-secret" not in out


def test_status_lists_progress(env, monkeypatch, capsys):
    proj = init(env)
    cli.main(["pii", str(proj)])
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    capsys.readouterr()
    assert cli.main(["status", str(proj)]) == 0
    assert '"done": 3' in capsys.readouterr().out


def test_export_and_agree_commands(env, monkeypatch, tmp_path):
    proj = init(env)
    cli.main(["pii", str(proj)])
    fake(monkeypatch, 6)
    cli.main(["run", str(proj), *RUN, "--runs", "2"])
    ids = sorted(f.parent.name for f in result_files(proj))
    root = tmp_path / "paper"
    assert cli.main(["export", str(proj), "--run", ids[0], "--paper-layout", str(root),
                     "--project-name", "proj"]) == 0
    assert (root / "claude" / "proj" / "fewshot" / "results_line_tempdefault_modeuser.csv").exists()
    assert cli.main(["agree", str(proj), "--runs", *ids]) == 0
    assert (proj / "agreement" / "agreement.csv").exists()


def test_resolve_generation_paper_models():
    temps = [0, 0.5, 1]
    g = cli.resolve_generation("claude-sonnet-4-6", None, None, temps)
    assert g.thinking == "disabled" and "temperature" in request_payload(g, "p", "m", 0.5)
    g = cli.resolve_generation("gpt-5.4-mini", None, None, temps)
    assert g.effort == "none" and "temperature" in request_payload(g, "p", "m", 0.5)
    with pytest.raises(SystemExit, match="--effort"):
        cli.resolve_generation("gpt-6.2-sol", None, None, temps)


def test_resolve_generation_defaults_and_validation():
    g = cli.resolve_generation("claude-sonnet-5-5", None, None, [])
    assert (g.effort, g.thinking) == ("high", "adaptive")
    assert cli.resolve_generation("gpt-6.2-sol", "high", None, []).effort == "high"
    with pytest.raises(SystemExit):
        cli.resolve_generation("claude-sonnet-4-6", None, None, [1.5])  # Claude is limited to 0-1


def test_check_models_accepts_subcommand_without_calls(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "k")
    called = []
    from llmcoder import check_models
    monkeypatch.setattr(check_models, "probe_model",
                        lambda model, key: called.append(model) or {"model": model, "accepted": ["base"],
                                                                     "rejected": {}})
    assert cli.main(["check-models", "--model", "claude-haiku-5-5"]) == 0
    assert called == ["claude-haiku-5-5"]
    assert list(tmp_path.glob("check_models_*.json"))


@pytest.mark.live
def test_check_models_live():  # spends credits: never run by default
    assert cli.main(["check-models", "--model", "claude-haiku-5-5"]) == 0


def test_label_aliases_roundtrip_and_used_in_parsing(tmp_path):
    from dataclasses import replace
    from llmcoder.run import load_spec, run_online, save_spec
    from tests.fakes import make_spec_dir
    directory, spec = make_spec_dir(tmp_path)
    spec = replace(spec, label_keys=["discuss_coordinate"], label_aliases={"discuss_coordinte": "discuss_coordinate"},
                   run_label="run-9")
    save_spec(spec, tmp_path / "spec9.json")
    loaded = load_spec(tmp_path / "spec9.json")
    assert loaded.label_aliases == {"discuss_coordinte": "discuss_coordinate"}
    run_online(loaded, FakeProvider([ok('{"discuss_coordinte": 1}')] * 3))
    res = next(p for p in (tmp_path / "proj" / "runs").glob("*/results_line_*.csv") if p.parent != directory)
    assert list(pd.read_csv(res)["discuss_coordinate"]) == [1, 1, 1]


def test_manuscript_section_order_sent_and_changes_run_id(env, monkeypatch):
    from llmcoder.prompt import MANUSCRIPT_ORDER, assemble_prompt, load_prompt_dir
    proj, csv, prompts = env
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts", str(prompts),
              "--labels", "a,b", "--section-order", "manuscript"])
    assert load_project(proj)["section_order"] == "manuscript"
    cli.main(["pii", str(proj)])
    p = fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    sections = load_prompt_dir(prompts)
    expected = assemble_prompt(sections, "few-shot", order=MANUSCRIPT_ORDER)
    assert expected != assemble_prompt(sections, "few-shot")
    assert p.calls[0]["system"][0]["text"] == expected
    (res,) = result_files(proj)
    assert json.loads((res.parent / "manifest.json").read_text())["section_order"] == "manuscript"
    code_proj = env[0].parent / "proj_code"
    cli.main(["init", str(code_proj), "--csv", str(csv), "--message-col", "msg", "--prompts", str(prompts),
              "--labels", "a,b"])
    cli.main(["pii", str(code_proj)])
    fake(monkeypatch, 3)
    cli.main(["run", str(code_proj), *RUN])
    (res2,) = result_files(code_proj)
    assert res.parent.name != res2.parent.name


def test_run_unknown_section_order_raises(tmp_path):
    from dataclasses import replace
    from llmcoder.run import assembled_prompt
    from tests.fakes import make_spec_dir
    _, spec = make_spec_dir(tmp_path)
    with pytest.raises(ValueError, match="section_order"):
        assembled_prompt(replace(spec, section_order="x"))


def test_worker_error_redacts_key(tmp_path, monkeypatch):
    from llmcoder import worker
    from tests.fakes import make_spec_dir
    directory, spec = make_spec_dir(tmp_path)
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-ant-SECRETVALUE123")

    def boom(provider, key):
        raise RuntimeError(f"auth failed for {key}; api_key=abc123 sk-other-TOKEN999")

    monkeypatch.setattr(worker, "make_provider", boom)
    assert worker.main([str(directory / "spec.json")]) == 1
    text = (directory / "worker_error.txt").read_text()
    assert "SECRETVALUE123" not in text and "abc123" not in text and "TOKEN999" not in text
    assert "***" in text
