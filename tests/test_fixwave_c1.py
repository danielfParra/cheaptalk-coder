"""C1: masking and row exclusion survive every spec reload (worker, web, --exclude-run, batch)."""
import json
from pathlib import Path

import pytest

from llmcoder import worker
from llmcoder.catalog import GenerationConfig
from llmcoder.dataset import subset_dataset
from llmcoder.project import apply_pii_actions, init_project, load_project, load_project_sections, load_sendable_dataset
from llmcoder.run import RunSpec, load_spec, run_dir, run_id, save_spec
from tests.fakes import FakeProvider, ok, write_csv, write_prompts

MSGS = ["write me at alice@example.com", "hello", "call 555-123-4567 now"]


@pytest.fixture
def masked_project(tmp_path):
    csv = write_csv(tmp_path / "src", MSGS)
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    apply_pii_actions(proj, mask=True, exclude_rows=[1])
    return proj, csv


def _spec(proj, ds, **kw):
    cfg = load_project(proj)
    return RunSpec(project_dir=proj, dataset=ds, sections=load_project_sections(proj, cfg), strategy="few-shot",
                   label_keys=["a", "b"], generation=GenerationConfig("claude-haiku-5-5", "low", "adaptive"),
                   temperatures=[None], **kw)


def _texts(ds):
    return [(r.row_id, r.message) for r in ds.rows]


def test_save_load_spec_keeps_masking_and_exclusion(masked_project):
    proj, _ = masked_project
    cfg = load_project(proj)
    ds = load_sendable_dataset(proj, cfg)
    assert _texts(ds) == [(0, "write me at [REDACTED_EMAIL]"), (2, "call [REDACTED_PHONE] now")]
    spec = _spec(proj, ds)
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    back = load_spec(path)
    assert _texts(back.dataset) == _texts(ds)  # still masked, row 1 still gone
    assert run_id(back) == run_id(spec)
    assert back.dataset.rows[0].keep == {"subj": 0}  # keep columns still come from the original


def test_subset_of_masked_spec_roundtrips(masked_project):
    proj, _ = masked_project
    ds = subset_dataset(load_sendable_dataset(proj, load_project(proj)), [2])
    spec = _spec(proj, ds, row_ids=[2])
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    assert _texts(load_spec(path).dataset) == [(2, "call [REDACTED_PHONE] now")]


def test_masked_and_unmasked_runs_have_different_ids(masked_project, tmp_path):
    proj, csv = masked_project
    masked = load_sendable_dataset(proj, load_project(proj))
    plain_proj = tmp_path / "plain"
    init_project(plain_proj, csv, "msg", "game", ["subj"], write_prompts(tmp_path / "pr2"), ["a", "b"])
    plain = load_sendable_dataset(plain_proj, load_project(plain_proj))
    assert run_id(_spec(proj, masked)) != run_id(_spec(plain_proj, plain))


def test_load_spec_refuses_changed_or_missing_frozen_copy(masked_project):
    proj, _ = masked_project
    spec = _spec(proj, load_sendable_dataset(proj, load_project(proj)))
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    frozen = path.parent / "sendable.csv"
    original = frozen.read_text(encoding="utf-8")
    frozen.write_text(original.replace("[REDACTED_EMAIL]", "alice@example.com"), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_spec(path)
    frozen.unlink()
    with pytest.raises(ValueError, match="missing"):
        load_spec(path)


def test_load_spec_refuses_old_spec_without_reference_in_a_masked_project(masked_project):
    proj, csv = masked_project
    spec = _spec(proj, load_sendable_dataset(proj, load_project(proj)))
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["dataset"]["sendable"]  # a spec written before the freeze
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="predates the freeze"):
        load_spec(path)


def test_worker_entry_point_sends_only_masked_rows(masked_project, monkeypatch):
    proj, _ = masked_project
    spec = _spec(proj, load_sendable_dataset(proj, load_project(proj)))
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    fake = FakeProvider([ok('{"a": 1, "b": 0}')] * 5)
    monkeypatch.setattr(worker, "make_provider", lambda provider_id, key: fake)
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-not-real")
    assert worker.main([str(path)]) == 0
    sent = json.dumps(fake.calls)
    assert len(fake.calls) == 2  # row 1 excluded
    assert "alice@example.com" not in sent and "555-123-4567" not in sent and "hello" not in sent
    assert "[REDACTED_EMAIL]" in sent


def test_unmasked_project_spec_stays_on_original_reference(tmp_path):
    csv = write_csv(tmp_path / "src", MSGS)
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], write_prompts(tmp_path / "pr"), ["a", "b"])
    spec = _spec(proj, load_sendable_dataset(proj, load_project(proj)))
    path = run_dir(spec) / "spec.json"
    save_spec(spec, path)
    assert "sendable" not in json.loads(path.read_text(encoding="utf-8"))["dataset"]
    assert not (path.parent / "sendable.csv").exists()


def test_cli_default_background_path_spec_is_masked(tmp_path, monkeypatch):
    from llmcoder import cli
    from llmcoder.subset import coded_row_ids_for_exclude  # noqa: F401
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    csv = write_csv(tmp_path / "src", MSGS + ["extra row"])
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--game-col", "game",
                     "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"]) == 0
    assert cli.main(["pii", str(proj), "--mask", "--exclude-row", "1"]) == 0
    started = []
    monkeypatch.setattr(cli, "start_background", lambda spec_path, env: started.append(spec_path) or 7)
    argv = ["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot"]
    assert cli.main(argv) == 0  # default (background) path: spec.json is what the worker reloads
    loaded = load_spec(started[0])
    assert [r.message for r in loaded.dataset.rows] == [
        "write me at [REDACTED_EMAIL]", "call [REDACTED_PHONE] now", "extra row"]


def test_cli_exclude_run_reuse_path_loads_the_frozen_masked_rows(tmp_path, monkeypatch):
    from llmcoder import cli
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    csv = write_csv(tmp_path / "src", MSGS + ["extra row", "one more"])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--game-col", "game",
              "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"])
    cli.main(["pii", str(proj), "--mask", "--exclude-row", "1"])  # rows 0, 2, 3, 4 remain, masked
    prov = FakeProvider([ok('{"a": 1, "b": 0}')] * 20)
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: prov)
    ids = tmp_path / "pilot.txt"
    ids.write_text("0\n", encoding="utf-8")
    base = ["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot", "--foreground"]
    assert cli.main([*base, "--rows", str(ids)]) == 0
    (pilot,) = [d.name for d in (proj / "runs").iterdir()]
    assert cli.main([*base, "--exclude-run", pilot]) == 0  # creates the rest-run (rows 2, 3, 4)
    reloaded = []
    real = cli.load_spec
    monkeypatch.setattr(cli, "load_spec", lambda p: reloaded.append(real(p)) or reloaded[-1])
    assert cli.main([*base, "--exclude-run", pilot]) == 0  # same settings: takes the reuse path
    assert len(reloaded) == 1
    assert [r.message for r in reloaded[0].dataset.rows] == ["call [REDACTED_PHONE] now", "extra row", "one more"]
    sent = json.dumps(prov.calls)
    assert "alice@example.com" not in sent and "555-123-4567" not in sent and '"hello"' not in sent
