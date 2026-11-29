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
    assert "cheaptalk-coder pii" in str(e.value)
    assert not result_files(proj)


def test_pii_hits_block_until_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "k")
    csv = write_csv(tmp_path.parent / (tmp_path.name + "_data2"), ["hola a@b.com", "dos", "tres"])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts",
              str(write_prompts(tmp_path / "p")), "--labels", "a,b"])
    assert cli.main(["pii", str(proj)]) == 0
    assert "0 email a@b.com" in capsys.readouterr().out
    pii = load_project(proj)["pii"]
    assert {k: pii[k] for k in ("scanned", "hits", "accepted")} == {"scanned": True, "hits": 1, "accepted": False}
    assert pii["hits_digest"]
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
    labels = {i: json.loads((proj / "runs" / i / "spec.json").read_text())["run_label"] for i in ids}
    root = tmp_path / "paper"
    for rid in ids:  # run-1 keeps the plain name, run-2 carries -r2: both can be exported side by side
        assert cli.main(["export", str(proj), "--run", rid, "--paper-layout", str(root),
                         "--project-name", "proj"]) == 0
    folder = root / "claude" / "proj" / "fewshot"
    assert sorted(f.name for f in folder.glob("*.csv")) == ["results_line_tempdefault-r2_modeuser.csv",
                                                           "results_line_tempdefault_modeuser.csv"]
    assert sorted(labels.values()) == ["run-1", "run-2"]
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


# ---- final-review fixes ----
def _ready(env):
    proj = init(env)
    cli.main(["pii", str(proj)])
    return proj


def test_cap_refused_for_model_without_price(env, monkeypatch, capsys):
    from llmcoder import prices
    proj = _ready(env)
    monkeypatch.delitem(prices.PRICES, "claude-haiku-5-5")
    p = fake(monkeypatch, 3)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN, "--cap", "1"])
    assert "claude-haiku-5-5" in str(e.value) and "no price" in str(e.value)
    assert not p.calls and not list(proj.glob("runs/*"))


BATCH = ["--model", "claude-haiku-5-5", "--strategy", "few-shot", "--batch"]


def test_batch_cap_under_the_cap_submits(env, monkeypatch, capsys):
    proj = _ready(env)
    from tests.test_batch import FakeClaude
    client = FakeClaude()
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: client)
    assert cli.main(["run", str(proj), *BATCH, "--cap", "5"]) == 0  # the real submit_batch runs on the fake SDK
    assert len(client.created) == 1 and len(client.created[0]["requests"]) == 3
    assert "msgbatch_1" in capsys.readouterr().out


def test_batch_cap_over_the_cap_refuses_before_any_provider_call(env, monkeypatch):
    proj = _ready(env)
    monkeypatch.setattr(cli, "sdk_client", lambda *a, **k: pytest.fail("no provider client may be built"))
    monkeypatch.setattr(cli, "submit_batch", lambda *a, **k: pytest.fail("must not submit"))
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *BATCH, "--cap", "0.0001"])
    msg = str(e.value)
    assert "estimate" in msg and "$" in msg and "0.0001" in msg
    assert not list(proj.glob("runs/*"))


def test_batch_cap_estimate_is_half_the_online_rate_over_all_temperatures(env):
    from llmcoder.batch import BATCH_DISCOUNT, estimate_batch_cost
    from llmcoder.prices import PRICES
    from llmcoder.prompt import user_message
    from llmcoder.run import RunSpec, assembled_prompt
    from llmcoder.project import load_project, load_project_dataset, load_project_sections
    proj = _ready(env)
    cfg = load_project(proj)
    gen = cli.resolve_generation("claude-sonnet-4-6", None, None, [0, 1])
    spec = RunSpec(project_dir=proj, dataset=load_project_dataset(cfg), sections=load_project_sections(proj, cfg),
                   strategy="few-shot", label_keys=cfg["label_keys"], generation=gen, temperatures=[0, 1])
    one = RunSpec(**{**spec.__dict__, "temperatures": [0]})
    assert estimate_batch_cost(spec) == pytest.approx(2 * estimate_batch_cost(one))
    price = PRICES[gen.model]
    chars = [len(assembled_prompt(spec)) + len(user_message(r.message, r.game)) for r in spec.dataset.rows]
    want = sum((-(-c // 2) * price[0] + gen.max_tokens * price[1]) / 1e6 for c in chars)
    assert estimate_batch_cost(one) == pytest.approx(BATCH_DISCOUNT * want)


def test_batch_cap_refused_for_model_without_price(env, monkeypatch):
    from llmcoder import prices
    proj = _ready(env)
    monkeypatch.delitem(prices.PRICES, "claude-haiku-5-5")
    monkeypatch.setattr(cli, "submit_batch", lambda *a, **k: pytest.fail("must not submit"))
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *BATCH, "--cap", "1"])
    assert "claude-haiku-5-5" in str(e.value) and "no price" in str(e.value)
    assert not list(proj.glob("runs/*"))


def test_run_stopped_at_cap_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "k")
    csv = write_csv(tmp_path.parent / (tmp_path.name + "_many"), [f"mensaje {i}" for i in range(30)])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts",
              str(write_prompts(tmp_path / "p")), "--labels", "a,b"])
    cli.main(["pii", str(proj)])
    p = fake(monkeypatch, 30)
    capsys.readouterr()
    assert cli.main(["run", str(proj), *RUN, "--cap", "0.000000001"]) == 0
    assert "stopped at the cost cap" in capsys.readouterr().out
    assert 0 < len(p.calls) < 30
    (res,) = result_files(proj)
    assert json.loads((res.parent / "progress.json").read_text())["capped"] is True


def test_init_paper1_defaults_game_column(env, capsys):
    proj, csv, prompts = env
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--prompts", str(prompts),
                     "--labels-from-paper", PAPER]) == 0
    assert load_project(proj)["game_col"] == "game"
    assert "'game'" in capsys.readouterr().out


def test_init_game_default_only_for_paper1_without_explicit_choice(env, tmp_path):
    proj, csv, prompts = env
    base = ["--csv", str(csv), "--message-col", "msg", "--prompts", str(prompts)]
    cli.main(["init", str(tmp_path / "p1"), *base, "--labels", "a,b"])
    assert load_project(tmp_path / "p1")["game_col"] is None
    cli.main(["init", str(tmp_path / "p2"), *base, "--labels-from-paper", PAPER, "--game-col", "subj"])
    assert load_project(tmp_path / "p2")["game_col"] == "subj"


def test_second_background_run_refuses_while_locked(env, monkeypatch):
    from llmcoder.run import acquire_lock
    proj = _ready(env)
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    (res,) = result_files(proj)
    started = []
    monkeypatch.setattr(cli, "start_background", lambda *a, **k: started.append(1) or 1)
    with acquire_lock(res.parent):
        with pytest.raises(SystemExit) as e:
            cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot"])
    assert "run.lock" in str(e.value) and not started
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot"]) == 0
    assert started == [1]


def test_batch_run_writes_manifest_with_batch_mode(env, monkeypatch):
    proj = _ready(env)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: "client")
    monkeypatch.setattr(cli, "submit_batch", lambda spec, t, client: "batch_x")
    assert cli.main(["run", str(proj), "--model", "claude-sonnet-4-6", "--strategy", "few-shot", "--batch",
                     "--temp", "0"]) == 0
    (manifest,) = proj.glob("runs/*/manifest.json")
    assert json.loads(manifest.read_text(encoding="utf-8"))["data_flow"]["mode"] == "batch"


def test_status_shows_worker_error_only_when_newer_than_progress(env, monkeypatch, capsys):
    import os
    proj = _ready(env)
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    (res,) = result_files(proj)
    d = res.parent
    err, prog = d / "worker_error.txt", d / "progress.json"
    err.write_text("RuntimeError: old failure", encoding="utf-8")
    os.utime(err, (1_000_000, 1_000_000))  # long before the last progress
    capsys.readouterr()
    cli.main(["status", str(proj)])
    assert "old failure" not in capsys.readouterr().out
    err.write_text("RuntimeError: fresh failure", encoding="utf-8")
    os.utime(err, (prog.stat().st_mtime + 100, prog.stat().st_mtime + 100))
    cli.main(["status", str(proj)])
    assert "fresh failure" in capsys.readouterr().out


def test_collect_uses_the_directory_it_found_the_spec_in(env, monkeypatch, tmp_path):
    from types import SimpleNamespace
    proj = _ready(env)
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    (res,) = result_files(proj)
    batches = res.parent / "batches"
    batches.mkdir()
    (batches / "b-1.json").write_text(json.dumps({"batch_id": "b", "provider": "claude", "status": "pending",
                                                  "temperature": None, "rowmap": {}}), encoding="utf-8")
    seen = {}

    def fake_collect(spec, batch_id, client, directory=None):
        seen.update(directory=directory, project_dir=spec.project_dir)
        return SimpleNamespace(done=0, failed={}, est_cost_usd=0.0)

    monkeypatch.setattr(cli, "collect_batch", fake_collect)
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: "client")
    moved = tmp_path / "moved"
    proj.rename(moved)
    assert cli.main(["collect", str(moved)]) == 0
    assert seen["directory"] == moved / "runs" / res.parent.name
    assert seen["project_dir"] == moved.resolve()


def test_pii_scan_handles_numeric_messages(tmp_path):
    from llmcoder.project import scan_project
    data = tmp_path.parent / (tmp_path.name + "_num")
    data.mkdir()
    (data / "n.csv").write_text("msg\n12345\n67890\n", encoding="utf-8")
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(data / "n.csv"), "--message-col", "msg", "--prompts",
              str(write_prompts(tmp_path / "p")), "--labels", "a,b"])
    assert isinstance(scan_project(proj), list)


def test_status_reports_cap_stop(env, monkeypatch, capsys):
    proj = _ready(env)
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    (res,) = result_files(proj)
    (res.parent / "progress.json").write_text(json.dumps({"done": 1, "total": 3, "capped": True}), encoding="utf-8")
    capsys.readouterr()
    cli.main(["status", str(proj)])
    assert "stopped at the cost cap" in capsys.readouterr().out


def _run_with_batches(env, monkeypatch, ids=("b1", "b2")):
    """A finished online run whose folder also holds pending batch metas `ids` (written by hand)."""
    from llmcoder.batch import _save_meta
    proj = _ready(env)
    fake(monkeypatch, 3)
    cli.main(["run", str(proj), *RUN])
    (res,) = result_files(proj)
    for i, bid in enumerate(ids):
        _save_meta(res.parent, {"batch_id": bid, "provider": "claude", "status": "pending",
                                "temperature": i, "rowmap": {}})
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: "client")
    return proj, res.parent


def test_collect_continues_past_a_failing_batch(env, monkeypatch, capsys):
    from types import SimpleNamespace
    from llmcoder.batch import BatchCollectError, BatchNotReadyError
    proj, d = _run_with_batches(env, monkeypatch, ids=("b1", "b2", "b3"))
    seen = []

    def fake_collect(spec, batch_id, client, directory=None):
        seen.append(batch_id)
        if batch_id == "b1":
            raise BatchCollectError("keys do not match")
        if batch_id == "b2":
            raise BatchNotReadyError("Batch b2 is still running. Try again later.")
        return SimpleNamespace(done=3, failed={}, est_cost_usd=0.0)

    monkeypatch.setattr(cli, "collect_batch", fake_collect)
    capsys.readouterr()
    assert cli.main(["collect", str(proj)]) == 1  # a real failure outranks "not ready"
    cap = capsys.readouterr()
    assert seen == ["b1", "b2", "b3"]  # b3 was still collected
    assert "collected b3" in cap.out
    assert f"FAILED {d.name} batch b1: BatchCollectError: keys do not match" in cap.err
    assert f"NOT READY {d.name} batch b2: Batch b2 is still running" in cap.err and "FAILED" not in cap.out


def test_collect_all_ok_exits_zero(env, monkeypatch):
    from types import SimpleNamespace
    proj, _ = _run_with_batches(env, monkeypatch)
    monkeypatch.setattr(cli, "collect_batch", lambda *a, **k: SimpleNamespace(done=0, failed={}, est_cost_usd=0.0))
    assert cli.main(["collect", str(proj)]) == 0


def test_abandon_refuses_without_yes(env, monkeypatch):
    from llmcoder.batch import _load_meta
    proj, d = _run_with_batches(env, monkeypatch)
    with pytest.raises(SystemExit) as e:
        cli.main(["collect", str(proj), "--abandon", "b1"])
    assert "--yes" in str(e.value) and "abandoned" in str(e.value)
    assert _load_meta(d, "b1")["status"] == "pending"


def test_abandon_marks_meta_status_collect_skips_and_warns(env, monkeypatch, capsys):
    from llmcoder.batch import _load_meta, _meta_path
    proj, d = _run_with_batches(env, monkeypatch)
    monkeypatch.setattr(cli, "sdk_client", lambda *a, **k: pytest.fail("abandon makes no provider call"))
    capsys.readouterr()
    assert cli.main(["collect", str(proj), "--abandon", "b1", "--yes"]) == 0
    out = capsys.readouterr().out
    assert ("If the provider still finishes this batch, it will be billed, and its results will not be "
            "collected.") in out
    meta = _load_meta(d, "b1")
    assert meta["status"] == "abandoned" and meta["abandoned_utc"] and _meta_path(d, "b1").exists()
    assert cli.main(["status", str(proj)]) == 0
    assert "batch b1 (abandoned" in capsys.readouterr().out
    # collect now skips b1 and only touches b2
    seen = []
    from types import SimpleNamespace
    monkeypatch.setattr(cli, "sdk_client", lambda provider, key: "client")
    monkeypatch.setattr(cli, "collect_batch", lambda spec, bid, c, directory=None: seen.append(bid)
                        or SimpleNamespace(done=0, failed={}, est_cost_usd=0.0))
    assert cli.main(["collect", str(proj)]) == 0
    assert seen == ["b2"]


def test_abandon_unknown_batch_is_an_error(env, monkeypatch):
    proj, _ = _run_with_batches(env, monkeypatch)
    with pytest.raises(SystemExit, match="not found"):
        cli.main(["collect", str(proj), "--abandon", "nope", "--yes"])


def test_collect_exit_2_when_only_not_ready(env, monkeypatch, capsys):
    from llmcoder.batch import BatchNotReadyError
    proj, d = _run_with_batches(env, monkeypatch)

    def fake_collect(spec, batch_id, client, directory=None):
        raise BatchNotReadyError(f"Batch {batch_id} is still running. Try again later.")

    monkeypatch.setattr(cli, "collect_batch", fake_collect)
    capsys.readouterr()
    assert cli.main(["collect", str(proj)]) == 2
    assert "NOT READY" in capsys.readouterr().err


def test_collect_one_missing_key_does_not_stop_the_others(env, monkeypatch, capsys):
    from types import SimpleNamespace
    from llmcoder.batch import _save_meta
    from llmcoder.keys import KeyMissingError
    proj, d = _run_with_batches(env, monkeypatch, ids=("b1",))
    _save_meta(d, {"batch_id": "g1", "provider": "gemini", "status": "pending", "temperature": None, "rowmap": {}})

    def get_key(provider):
        if provider == "gemini":
            raise KeyMissingError("no gemini key")
        return "k"

    monkeypatch.setattr(cli, "get_key", get_key)
    seen = []
    monkeypatch.setattr(cli, "collect_batch", lambda spec, bid, c, directory=None: seen.append(bid)
                        or SimpleNamespace(done=0, failed={}, est_cost_usd=0.0))
    assert cli.main(["collect", str(proj)]) == 1
    cap = capsys.readouterr()
    assert seen == ["b1"] and "FAILED" in cap.err and "g1" in cap.err and "no gemini key" in cap.err


def test_yes_without_abandon_is_refused(env, monkeypatch):
    proj, _ = _run_with_batches(env, monkeypatch)
    with pytest.raises(SystemExit, match="--abandon"):
        cli.main(["collect", str(proj), "--yes"])


def test_batch_cap_is_a_total_across_runs(env, monkeypatch):
    from llmcoder.batch import estimate_batch_cost
    from llmcoder.project import load_project, load_project_dataset, load_project_sections
    from llmcoder.run import RunSpec
    proj = _ready(env)
    cfg = load_project(proj)
    spec = RunSpec(project_dir=proj, dataset=load_project_dataset(cfg), sections=load_project_sections(proj, cfg),
                   strategy="few-shot", label_keys=cfg["label_keys"],
                   generation=cli.resolve_generation("claude-haiku-5-5", None, None, []), temperatures=[None])
    one = estimate_batch_cost(spec)
    cap = str(one * 1.5)  # each run fits, three do not
    monkeypatch.setattr(cli, "sdk_client", lambda *a, **k: pytest.fail("no provider client may be built"))
    monkeypatch.setattr(cli, "submit_batch", lambda *a, **k: pytest.fail("must not submit"))
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *BATCH, "--runs", "3", "--cap", cap])
    assert "in total" in str(e.value) and "run-3" in str(e.value)
    assert not list(proj.glob("runs/*"))


# ---- A-fixes: Haiku disabled, --max-tokens, collect redaction ----
def test_cli_thinking_disabled_reaches_the_payload(env, monkeypatch):
    proj = _ready(env)
    p = fake(monkeypatch, 3)
    assert cli.main(["run", str(proj), *RUN, "--thinking", "disabled", "--effort", "low"]) == 0
    assert p.calls and all(c["thinking"] == {"type": "disabled"} for c in p.calls)


def test_cli_thinking_disabled_at_xhigh_refused(env, monkeypatch):
    proj = _ready(env)
    p = fake(monkeypatch, 3)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN, "--thinking", "disabled", "--effort", "xhigh"])
    assert "works only at low, medium or high effort" in str(e.value)
    assert not p.calls and not list(proj.glob("runs/*"))


def test_cli_max_tokens_reaches_payload_and_run_id(env, monkeypatch):
    proj = _ready(env)
    p = fake(monkeypatch, 6)
    assert cli.main(["run", str(proj), *RUN, "--max-tokens", "1000"]) == 0
    assert {c["max_tokens"] for c in p.calls} == {1000}
    assert cli.main(["run", str(proj), *RUN]) == 0  # default max_tokens: its own run id
    assert {c["max_tokens"] for c in p.calls[3:]} == {8192}
    assert len(list(proj.glob("runs/*"))) == 2


@pytest.mark.parametrize("value", ["100", "99999999"])
def test_cli_max_tokens_out_of_range_is_a_clear_error(env, monkeypatch, value):
    proj = _ready(env)
    p = fake(monkeypatch, 3)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), *RUN, "--max-tokens", value])
    assert "--max-tokens" in str(e.value) and "256" in str(e.value)
    assert not p.calls and not list(proj.glob("runs/*"))


def test_collect_failure_text_is_redacted_and_truncated(env, monkeypatch, capsys):
    proj, d = _run_with_batches(env, monkeypatch, ids=("b1",))
    secret = "sk-ant-SECRETVALUE123"
    monkeypatch.setattr(cli, "get_key", lambda provider: secret)

    def boom(spec, batch_id, client, directory=None):
        raise RuntimeError(f"GET https://x/y?key=AIzaFAKE999&z=1 failed for {secret} " + "x" * 600)

    monkeypatch.setattr(cli, "collect_batch", boom)
    capsys.readouterr()
    assert cli.main(["collect", str(proj)]) == 1
    err = capsys.readouterr().err
    assert "SECRETVALUE123" not in err and "AIzaFAKE999" not in err and "***" in err
    line = next(l for l in err.splitlines() if l.startswith("FAILED"))
    assert len(line.split(": ", 1)[1]) <= 300
