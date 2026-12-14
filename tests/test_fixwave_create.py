"""I2 (group column is never sent raw) and I3 (category creation: estimate, cap before the call, spend on record)."""
import json

import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.catalog import GenerationConfig
from llmcoder.create import (check_creation_estimate, create_categories, estimate_creation, group_label_map,
                             neutral_group_values, plan_chunks, write_chunks)
from llmcoder.dataset import load_column, load_dataset
from llmcoder.parse import ParseError
from llmcoder.prices import PRICES, price_for, token_cost
from tests.fakes import FakeProvider, ok, write_prompts

GEN = GenerationConfig("claude-haiku-5-5", "low", "adaptive")


def _grouped(tmp_path):
    d = tmp_path / "data_src"
    d.mkdir(parents=True, exist_ok=True)
    csv = d / "chat.csv"
    rows = [
        {"msg": "one " + "x" * 60, "game": "1", "who": "alice@example.com"},
        {"msg": "two " + "x" * 60, "game": "1", "who": "alice@example.com"},
        {"msg": "three " + "y" * 60, "game": "2", "who": "Bob Subject"},
        {"msg": "four " + "z" * 60, "game": "3", "who": "carol@example.org"},
    ]
    pd.DataFrame(rows).to_csv(csv, index=False, encoding="utf-8")
    return csv, load_dataset(csv, "msg", "game", []), load_column(csv, "msg", "who")


# ---------------------------------------------------------------- I2
def test_neutral_group_labels_map_back_locally(tmp_path):
    _, ds, groups = _grouped(tmp_path)
    neutral = neutral_group_values(ds.rows, groups)
    assert [neutral[r.row_id] for r in ds.rows] == ["1", "1", "2", "3"]
    assert group_label_map(ds.rows, groups) == {"1": "alice@example.com", "2": "Bob Subject",
                                                  "3": "carol@example.org"}


@pytest.mark.parametrize("budget", [10_000, 130])  # single pass and chunked
def test_group_values_never_reach_the_request_or_the_manifest(tmp_path, budget):
    _, ds, groups = _grouped(tmp_path)
    proj = tmp_path / "proj"
    plan = plan_chunks(ds, "Prompt.", max_input_tokens=budget, group_values=groups)
    n = len(plan.chunks) + (0 if plan.single_pass else 1)
    prov = FakeProvider([ok("{'a': 'Def A.', 'b': 'Def B.'}")] * n)
    res = create_categories(proj, ds, "Prompt.", GEN, prov, max_input_tokens=budget, group_values=groups,
                            group_col="who")
    sent = json.dumps(prov.calls)
    for secret in ("alice@example.com", "Bob Subject", "carol@example.org"):
        assert secret not in sent
    assert "## Group 1" in sent
    manifest = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "who" not in manifest["data_flow"]["columns_sent"]
    assert manifest["group_labels"].startswith("neutral")
    assert "alice@example.com" not in json.dumps(manifest)


def test_written_chunk_files_use_neutral_groups(tmp_path):
    _, ds, groups = _grouped(tmp_path)
    plan = plan_chunks(ds, "Prompt.", max_input_tokens=130, group_values=groups)
    out = tmp_path / "chunks"
    write_chunks(plan, "Prompt.", out)
    text = "".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    assert "alice@example.com" not in text and "Bob Subject" not in text


# ---------------------------------------------------------------- I3
def test_estimate_is_input_over_two_plus_max_tokens_per_call(tmp_path):
    _, ds, groups = _grouped(tmp_path)
    plan = plan_chunks(ds, "Prompt.", max_input_tokens=10_000, group_values=groups)
    est = estimate_creation(plan, "Prompt.", GEN)
    assert plan.single_pass and est.calls == 1
    in_tok = -(-len("Prompt.") // 2) + -(-len(plan.chunks[0].text) // 2)
    expected = token_cost(price_for(GEN.model, input_tokens=in_tok, prices=PRICES), in_tok, GEN.max_tokens)
    assert est.est_usd == pytest.approx(expected)
    est3 = estimate_creation(plan, "Prompt.", GEN, n_temps=3)
    assert est3.calls == 3 and est3.est_usd == pytest.approx(3 * expected)
    chunked = plan_chunks(ds, "Prompt.", max_input_tokens=130, group_values=groups)
    assert estimate_creation(chunked, "Prompt.", GEN).calls == len(chunked.chunks) + 1


def test_estimate_gate_cap_dollar_rule_and_yes(tmp_path, monkeypatch):
    from llmcoder.prices import PRICES
    monkeypatch.delitem(PRICES, "gpt-5.6-sol")  # stands in for a model with no published price
    _, ds, groups = _grouped(tmp_path)
    plan = plan_chunks(ds, "Prompt.", max_input_tokens=10_000, group_values=groups)
    est = estimate_creation(plan, "Prompt.", GEN)
    with pytest.raises(ValueError, match="exceeds the cap"):
        check_creation_estimate(est, est.est_usd / 2, yes=False)
    check_creation_estimate(est, est.est_usd * 2, yes=False)
    check_creation_estimate(est, est.est_usd / 2, yes=True)
    big = estimate_creation(plan, "Prompt.", GenerationConfig("claude-opus-5-5", "low", "adaptive"), n_temps=10)
    assert big.est_usd > 1.0
    with pytest.raises(ValueError, match="above \\$1 and no cap"):
        check_creation_estimate(big, None, yes=False)
    check_creation_estimate(big, None, yes=True)
    unpriced = estimate_creation(plan, "Prompt.", GenerationConfig("gpt-5.6-sol", "none", ""))
    with pytest.raises(ValueError, match="No price is known"):
        check_creation_estimate(unpriced, None, yes=False)


def test_cap_is_checked_before_the_call_with_the_next_calls_estimate(tmp_path):
    _, ds, groups = _grouped(tmp_path)
    plan = plan_chunks(ds, "Prompt.", max_input_tokens=10_000, group_values=groups)
    est = estimate_creation(plan, "Prompt.", GEN).est_usd
    prov = FakeProvider([ok("{'a': 'Def A.'}")])
    with pytest.raises(ValueError, match="next call up to"):
        create_categories(tmp_path / "p1", ds, "Prompt.", GEN, prov, max_input_tokens=10_000,
                          group_values=groups, cost_cap_usd=est / 2)
    assert prov.calls == []  # refused before the money was spent
    # --yes only waives the up-front estimate gate: the per-call check still refuses before spending
    prov2 = FakeProvider([ok("{'a': 'Def A.'}")])
    with pytest.raises(ValueError, match="next call up to"):
        create_categories(tmp_path / "p2", ds, "Prompt.", GEN, prov2, max_input_tokens=10_000,
                          group_values=groups, cost_cap_usd=est / 2)
    assert prov2.calls == []
    # a cap that fits the call's worst case lets it through
    prov3 = FakeProvider([ok("{'a': 'Def A.'}")])
    create_categories(tmp_path / "p3", ds, "Prompt.", GEN, prov3, max_input_tokens=10_000,
                      group_values=groups, cost_cap_usd=est * 2)
    assert len(prov3.calls) == 1


def test_usage_is_on_record_when_a_later_call_fails(tmp_path):
    _, ds, groups = _grouped(tmp_path)
    proj = tmp_path / "proj"
    prov = FakeProvider([ok("{'a': 'Def A.'}"), ok("not a dictionary")])
    with pytest.raises(ParseError):
        create_categories(proj, ds, "Prompt.", GEN, prov, max_input_tokens=130, group_values=groups)
    usage = json.loads(next((proj / "runs").glob("create_*/usage.json")).read_text(encoding="utf-8"))
    assert usage["calls"] == 2 and usage["est_cost_usd"] > 0


def test_cli_create_run_prints_estimate_and_refuses_before_any_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    csv, ds, _ = _grouped(tmp_path)
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--csv", str(csv), "--message-col", "msg", "--game-col", "game",
                     "--prompts", str(write_prompts(tmp_path / "pr")), "--labels", "a,b"]) == 0
    cli.main(["pii", str(proj)])

    def never(provider, key):
        raise AssertionError("the provider must not be built before the estimate gate")

    monkeypatch.setattr(cli, "make_provider", never)
    argv = ["create", "run", str(proj), "--model", "claude-haiku-5-5", "--cap", "0.0001",
            "--group-col", "who"]
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert "exceeds the cap" in str(e.value)
    assert "Estimated cost: up to $" in capsys.readouterr().out

    prov = FakeProvider([ok("{'a': 'Def A.'}")])
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: prov)
    with pytest.raises(SystemExit):  # --yes passes the estimate gate, but the cap still blocks the call
        cli.main([*argv, "--yes"])
    assert prov.calls == []
    argv_ok = ["create", "run", str(proj), "--model", "claude-haiku-5-5", "--group-col", "who", "--yes"]
    assert cli.main(argv_ok) == 0  # no cap: --yes accepts the estimate
    assert "alice@example.com" not in json.dumps(prov.calls)
