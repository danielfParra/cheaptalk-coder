import json
from datetime import date
from types import SimpleNamespace as NS

import pytest

from llmcoder import batch as batch_mod
from llmcoder import cli
from llmcoder import prices
from llmcoder import run as run_mod
from llmcoder.batch import collect_batch, submit_batch
from llmcoder.catalog import GenerationConfig
from llmcoder.providers import Completion
from llmcoder.run import run_dir, run_online
from tests.fakes import FakeProvider
from tests.test_batch import FakeClaude, claude_ok
from tests.test_run import GOOD, make_spec


def test_claude_cached_read_and_write_online_and_batch():
    # Sonnet 5.5: $2.00 in, $10.00 out, 0.05x read ($0.10/M)
    # 1000 total input = 200 uncached + 500 read + 300 write; 100 output
    online = prices.usage_cost("claude-sonnet-5-5", 1000, 500, 300, 100, batch=False)
    want_online = (200 * 2.0 + 500 * 2.0 * 0.05 + 300 * 2.0 * 1.25 + 100 * 10.0) / 1e6
    assert online == pytest.approx(want_online)

    batch = prices.usage_cost("claude-sonnet-5-5", 1000, 500, 300, 100, batch=True)
    want_batch = 0.5 * (200 * 2.0 + 500 * 2.0 * 0.05 + 300 * 2.0 * 2.0 + 100 * 10.0) / 1e6
    assert batch == pytest.approx(want_batch)

    # Spot-check per-model read rates across Haiku 5.5, Opus 5.5, Fable 5.2, and older Claude
    haiku = prices.usage_cost("claude-haiku-5-5", 1000, 1000, 0, 0, batch=False)
    assert haiku == pytest.approx(1000 * 0.10 * 0.10 / 1e6)
    opus = prices.usage_cost("claude-opus-5-5", 1000, 1000, 0, 0, batch=False)
    assert opus == pytest.approx(1000 * 4.0 * 0.05 / 1e6)
    fable = prices.usage_cost("claude-fable-5-2", 1000, 1000, 0, 0, batch=False)
    assert fable == pytest.approx(1000 * 8.0 * 0.025 / 1e6)
    older = prices.usage_cost("claude-sonnet-4-6", 1000, 1000, 0, 0, batch=False)
    assert older == pytest.approx(1000 * 3.0 * 0.10 / 1e6)


def test_openai_and_gemini_cached_pricing_and_notes():
    # OpenAI gpt-6.2-sol: $2.00 in, $10.00 out, $0.10 cached
    o_on = prices.usage_cost("gpt-6.2-sol", 1000, 600, 0, 50, batch=False)
    assert o_on == pytest.approx((400 * 2.0 + 600 * 0.10 + 50 * 10.0) / 1e6)
    o_ba = prices.usage_cost("gpt-6.2-sol", 1000, 600, 0, 50, batch=True)
    assert o_ba == pytest.approx(0.5 * o_on)
    assert prices.cost_notes("gpt-6.2-sol", batch=True) == []  # batch + cache stacking verified 2026-11-29
    # gpt-5.2 (priced 2026-11-29): $1.75 in, $14.00 out, $0.175 cached
    assert prices.usage_cost("gpt-5.2", 1000, 600, 0, 50) == pytest.approx((400 * 1.75 + 600 * 0.175 + 50 * 14.0) / 1e6)

    # Gemini 4 neon: $3.00 in, $15.00 out, $0.15 cached (0.05x)
    g_on = prices.usage_cost("gemini-4-neon", 1000, 700, 0, 50, batch=False)
    assert g_on == pytest.approx((300 * 3.0 + 700 * 0.15 + 50 * 15.0) / 1e6)
    g_ba = prices.usage_cost("gemini-4-neon", 1000, 700, 0, 50, batch=True)
    assert g_ba == pytest.approx(0.5 * g_on)
    assert prices.cost_notes("gemini-4-neon", batch=True) == []
    # Carbon's cached price follows its dated input price: $0.10 until 2026-11-30, $0.20 from 2026-12-01
    assert prices.usage_cost("gemini-4-carbon", 1000, 1000, 0, 0, on="2026-11-30") == pytest.approx(1000 * 0.10 / 1e6)
    assert prices.usage_cost("gemini-4-carbon", 1000, 1000, 0, 0, on="2026-12-01") == pytest.approx(1000 * 0.20 / 1e6)
    # Earlier Gemini models: 0.10x (gemini-3.5-flash-lite $0.03 on $0.30)
    assert prices.usage_cost("gemini-3.5-flash-lite", 1000, 1000, 0, 0) == pytest.approx(1000 * 0.03 / 1e6)


def test_date_effective_prices_and_stale_warning():
    for m in ("gemini-4-carbon", "gemini-4-argon"):
        assert prices.price_for(m, on="2026-11-30") == (2.0, 10.0)
        assert prices.price_for(m, on=date(2026, 12, 1)) == (4.0, 20.0)
    for m in ("gemini-3.8-flash", "gemini-3.6-flash"):
        assert prices.price_for(m, on="2026-12-31") == (0.75, 3.75)
        assert prices.price_for(m, on="2027-01-01") == (1.50, 7.50)

    # gpt-5.6-sol: standard price after its promotion ended 2026-11-30 (checked 2026-12-14)
    assert prices.price_for("gpt-5.6-sol", on="2026-12-14") == (5.0, 30.0)
    assert prices.price_for("gpt-5.6-sol", input_tokens=300_000) == (10.0, 45.0)

    assert prices.stale_warning("2027-01-13") is None
    w = prices.stale_warning("2027-01-14")
    assert w is not None and prices.PRICES_DATE in w and "31 days" in w


def test_run_online_prices_cache_write_and_writes_usage_json(tmp_path):
    spec = make_spec(tmp_path, n=2, temps=(0,), workers=1)  # claude-sonnet-5-5
    comp = Completion(GOOD, input_tokens=1000, cached_tokens=500, output_tokens=50,
                      finish="end_turn", model_reported="claude-sonnet-5-5", cache_write_tokens=300)
    s = run_online(spec, FakeProvider([comp, comp]))
    want_one = (200 * 2.0 + 500 * 2.0 * 0.05 + 300 * 2.0 * 1.25 + 50 * 10.0) / 1e6
    assert s.cache_write_tokens == 600
    assert s.est_cost_usd == pytest.approx(2 * want_one)
    usage = json.loads((run_dir(spec) / "usage.json").read_text(encoding="utf-8"))
    assert usage["coded_rows"] == 2
    assert usage["input_tokens"] == 2000
    assert usage["cached_tokens"] == 1000
    assert usage["cache_write_tokens"] == 600
    assert usage["output_tokens"] == 100
    assert usage["est_cost_usd"] == pytest.approx(2 * want_one)


def test_collect_batch_uses_submit_date_and_cached_rates(tmp_path, monkeypatch):
    # Claude batch with cache read + write
    c_dir = tmp_path / "c"
    c_dir.mkdir()
    spec = make_spec(c_dir, n=1, generation=GenerationConfig("claude-haiku-5-5", "medium", "adaptive"),
                     temps=(0,), batch=True)
    c = FakeClaude()
    bid = submit_batch(spec, None, c)
    c.status = "ended"
    c._results = [NS(custom_id="tdefault_r0", result=NS(
        type="succeeded",
        message=NS(content=[NS(type="text", text=GOOD)], stop_reason="end_turn", model="claude-haiku-5-5",
                   usage=NS(input_tokens=100, cache_read_input_tokens=600, cache_creation_input_tokens=300,
                            output_tokens=40))))]
    s = collect_batch(spec, bid, c)
    want_c = 0.5 * (100 * 0.10 + 600 * 0.10 * 0.10 + 300 * 0.10 * 2.0 + 40 * 0.50) / 1e6
    assert s.cache_write_tokens == 300
    assert s.est_cost_usd == pytest.approx(want_c)
    usage = json.loads((run_dir(spec) / "usage.json").read_text(encoding="utf-8"))
    assert usage["coded_rows"] == 1 and usage["cache_write_tokens"] == 300

    # Gemini-4-carbon: submit on 2026-11-30 vs 2026-12-01 determines collect price
    from tests.test_batch import FakeGemini, gemini_resp
    for sub_date, want_in, want_out in [("2026-11-30T10:00:00+00:00", 2.0, 10.0),
                                        ("2026-12-01T10:00:00+00:00", 4.0, 20.0)]:
        sub_dir = tmp_path / f"g_{sub_date[:10]}"
        sub_dir.mkdir()
        gspec = make_spec(sub_dir, n=1, generation=GenerationConfig("gemini-4-carbon", "medium"),
                          temps=(0,), batch=True)
        gc = FakeGemini(inline=[gemini_resp(GOOD)], state="JOB_STATE_SUCCEEDED")
        gbid = submit_batch(gspec, None, gc)
        mp = batch_mod._meta_path(run_dir(gspec), gbid)
        meta = json.loads(mp.read_text(encoding="utf-8"))
        meta["submitted_utc"] = sub_date
        mp.write_text(json.dumps(meta), encoding="utf-8")
        gs = collect_batch(gspec, gbid, gc)
        assert gs.est_cost_usd == pytest.approx(0.5 * (100 * want_in + 50 * want_out) / 1e6)


def test_long_prompt_tiers_openai_and_gemini_pro():
    # Checked 2026-11-29: OpenAI above 272K input tokens, gemini-3.1-pro-preview above 200K
    assert prices.price_for("gpt-6.2-sol", input_tokens=272_000) == (2.0, 10.0)
    assert prices.price_for("gpt-6.2-sol", input_tokens=300_000) == (4.0, 15.0)
    assert prices.price_for("gemini-3.1-pro-preview", input_tokens=200_000) == (2.0, 12.0)
    assert prices.price_for("gemini-3.1-pro-preview", input_tokens=200_001) == (4.0, 18.0)
    # Long-prompt cached input doubles too: gpt-6.2-sol $0.20 cached above 272K
    cost = prices.usage_cost("gpt-6.2-sol", 300_000, 100_000, 0, 0)
    assert cost == pytest.approx((200_000 * 4.0 + 100_000 * 0.20) / 1e6)


def test_creation_estimate_uses_long_prompt_tier():
    from llmcoder.create import _call_estimate, long_prompt_note
    text = "x" * (2 * 300_000)  # ~300K tokens at chars/2
    est = _call_estimate("gpt-6.2-sol", "", text, 1000)
    assert est == pytest.approx((300_000 * 4.0 + 1000 * 15.0) / 1e6)
    assert "272K" in long_prompt_note("gpt-6.2-sol")
