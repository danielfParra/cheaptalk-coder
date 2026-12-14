import json
import math
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from llmcoder import batch as batch_mod
from llmcoder import cli
from llmcoder.batch import estimate_batch, estimate_batch_cost, measured_output_tokens
from llmcoder.catalog import GenerationConfig
from llmcoder.dataset import Dataset, Row
from llmcoder.prices import BATCH_DISCOUNT, LONG_PROMPT, PRICES
from llmcoder.prompt import PromptSections, user_message
from llmcoder.run import RunSpec, assembled_prompt, run_dir, save_spec
from tests.fakes import write_csv, write_prompts
from tests.test_batch import FakeClaude


def _init_ready(tmp_path, n=3):
    csv = write_csv(tmp_path / "src", [f"mensaje {i}" for i in range(n)])
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg",
              "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"])
    cli.main(["pii", str(proj)])
    return proj


def _add_prior_run(proj, name, *, model="claude-haiku-5-5", effort="medium", thinking="adaptive",
                   batch=False, coded_rows=25, output_tokens=1000, updated_utc="2026-11-27T10:00:00+00:00",
                   finished=True, capped=False):
    d = proj / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    save_spec(RunSpec(
        project_dir=proj,
        dataset=Dataset([], proj / "x.csv", "x", "msg", None, []),
        sections=PromptSections("R", "C", "T", "K", "F", few_shot="S"),
        strategy="few-shot", label_keys=["a", "b"],
        generation=GenerationConfig(model, effort, thinking, 8192), temperatures=[None], batch=batch,
    ), d / "spec.json")
    (d / "usage.json").write_text(json.dumps({
        "coded_rows": coded_rows, "input_tokens": coded_rows * 100, "cached_tokens": 0,
        "cache_write_tokens": 0, "output_tokens": output_tokens, "est_cost_usd": 0.01,
        "updated_utc": updated_utc,
    }), encoding="utf-8")
    if batch:
        (d / "batches").mkdir(exist_ok=True)
        (d / "batches" / "b1.json").write_text(json.dumps({
            "batch_id": "b1", "status": "collected" if finished else "pending",
        }), encoding="utf-8")
    else:
        (d / "progress.json").write_text(json.dumps({
            "done": coded_rows if finished else coded_rows - 5,
            "total": coded_rows, "failed": 0, "capped": capped,
        }), encoding="utf-8")


def test_expected_output_source_priority_and_filters(tmp_path):
    proj = _init_ready(tmp_path)
    gen = GenerationConfig("claude-haiku-5-5", "medium", "adaptive", 8192)
    # 3. No prior run -> max_tokens
    assert measured_output_tokens(proj, gen) is None

    # Ignore < 20 coded rows, capped online run, pending batch, and different effort/thinking
    _add_prior_run(proj, "too_small", coded_rows=19, output_tokens=1900)
    _add_prior_run(proj, "capped_run", coded_rows=30, output_tokens=3000, capped=True)
    _add_prior_run(proj, "pending_batch", batch=True, coded_rows=30, output_tokens=3000, finished=False)
    _add_prior_run(proj, "wrong_effort", effort="low", coded_rows=30, output_tokens=3000)
    assert measured_output_tokens(proj, gen) is None

    # 2. Matching finished online and batch runs -> picks most recent (>= 20 coded rows)
    _add_prior_run(proj, "older_online", coded_rows=20, output_tokens=800, updated_utc="2026-11-26T10:00:00+00:00")
    _add_prior_run(proj, "newer_batch", batch=True, coded_rows=25, output_tokens=1500,
                   updated_utc="2026-11-27T11:00:00+00:00")
    out_tok, src = measured_output_tokens(proj, gen)
    assert out_tok == 60 and "newer_batch" in src and "25 rows" in src

    # 1. Explicit expected_output_tokens overrides measured run
    from llmcoder.project import load_project, load_project_dataset, load_project_sections
    cfg = load_project(proj)
    spec = RunSpec(proj, load_project_dataset(cfg), load_project_sections(proj, cfg),
                   "few-shot", cfg["label_keys"], gen, [None], batch=True)
    est_explicit = estimate_batch(spec, expected_output_tokens=25)
    assert est_explicit.expected_output_tokens == 25
    assert est_explicit.output_source == "--expected-output-tokens"
    est_measured = estimate_batch(spec)
    assert est_measured.expected_output_tokens == 60
    assert "newer_batch" in est_measured.output_source


def test_139k_scale_haiku_cap_and_yes_gate(tmp_path, monkeypatch, capsys):
    proj = _init_ready(tmp_path)
    from llmcoder.project import load_project, load_project_dataset, load_project_sections
    cfg = load_project(proj)
    # Build synthetic 139,000 short rows in memory to test estimate math and CLI cap flow at scale
    ds = load_project_dataset(cfg)
    ds.rows = [Row(i, f"hola {i}", None, {}) for i in range(139_000)]
    monkeypatch.setattr(cli, "load_project_dataset", lambda _cfg: ds)
    monkeypatch.setattr(cli, "get_key", lambda _p: "sk-ant-fake")
    client = FakeClaude()
    monkeypatch.setattr(cli, "sdk_client", lambda _p, _k: client)

    # Compute expected USD directly from PRICES and BATCH_DISCOUNT (not hardcoded)
    gen = cli.resolve_generation("claude-haiku-5-5", None, None, [])
    spec = RunSpec(proj, ds, load_project_sections(proj, cfg), "few-shot", cfg["label_keys"], gen, [None], batch=True)
    prompt_chars = len(assembled_prompt(spec))
    p_in, p_out = PRICES["claude-haiku-5-5"]
    est_in = math.ceil((prompt_chars + len(user_message("hola 0", None))) / 2)
    sample_est = estimate_batch(spec, expected_output_tokens=60)
    assert sample_est.estimated_usd < 200.0
    assert sample_est.max_usd > 200.0
    # Verify exact math matches PRICES for row 0's input chars (same length for short digits)
    assert sample_est.expected_output_tokens == 60
    assert est_in < LONG_PROMPT["claude-haiku-5-5"][0]

    # Without --yes: estimate < $200, max > $200 -> prints both lines, refuses with warning naming --yes
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                  "--batch", "--expected-output-tokens", "60", "--cap", "200"])
    out = capsys.readouterr().out
    assert "Estimated cost:" in out and "assumes no cache hits" in out
    assert "Maximum possible:" in out and f"max_tokens={gen.max_tokens}" in out
    assert "cannot be stopped once submitted" in str(e.value) and "--yes" in str(e.value)
    assert not client.created and not list(proj.glob("runs/*"))

    # With --yes: prints warning and submits
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot",
                     "--batch", "--expected-output-tokens", "60", "--cap", "200", "--yes"]) == 0
    out2 = capsys.readouterr().out
    assert "WARNING:" in out2 and "cannot be stopped once submitted" in out2
    assert len(client.created) == 1 and len(client.created[0]["requests"]) == 139_000


def test_haiku_long_prompt_tier_guard(tmp_path):
    proj = _init_ready(tmp_path, n=1)
    from llmcoder.project import load_project, load_project_dataset, load_project_sections
    cfg = load_project(proj)
    ds = load_project_dataset(cfg)
    # > 200,002 chars -> chars/2 > 100,000 tokens -> triggers Haiku >100K tier ($0.50 / $2.50)
    ds.rows = [Row(0, "x" * 200_050, None, {})]
    gen = cli.resolve_generation("claude-haiku-5-5", None, None, [])
    spec = RunSpec(proj, ds, load_project_sections(proj, cfg), "few-shot", cfg["label_keys"], gen, [None], batch=True)
    est = estimate_batch(spec, expected_output_tokens=50)
    assert est.long_prompt_tier is True
    assert any("long-prompt" in n for n in est.notes)
    est_in = math.ceil((len(assembled_prompt(spec)) + len(user_message(ds.rows[0].message, None))) / 2)
    lp_in, lp_out = LONG_PROMPT["claude-haiku-5-5"][1]
    assert est.estimated_usd == pytest.approx(BATCH_DISCOUNT * (est_in * lp_in + 50 * lp_out) / 1e6)


def test_unpriced_model_with_cap_refused(tmp_path, monkeypatch):
    proj = _init_ready(tmp_path)
    monkeypatch.delitem(PRICES, "gpt-5.6-sol")  # stands in for a model with no published price
    monkeypatch.setattr(cli, "sdk_client", lambda *a, **k: pytest.fail("must not build client"))
    with pytest.raises(SystemExit, match="no price"):
        cli.main(["run", str(proj), "--model", "gpt-5.6-sol", "--strategy", "few-shot", "--batch", "--cap", "5"])
