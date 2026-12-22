"""Every billed token is counted (failed answers included), the cache is warmed once per run, and cache
writes are priced for OpenAI and Gemini."""
import json
import threading
import time
from types import SimpleNamespace as NS

import anthropic
import httpx
import openai
import pytest

from llmcoder import prices
from llmcoder.batch import _gemini_dict_completion, _openai_body_completion, collect_batch, submit_batch
from llmcoder.create import create_categories
from llmcoder.providers import (ClaudeProvider, Completion, FatalError, OpenAIProvider, claude_completion,
                                gemini_completion)
from llmcoder.run import run_dir, run_online
from tests.fakes import FakeProvider, ok
from tests.test_batch import FakeClaude, claude_ok
from tests.test_create import _make_grouped_dataset
from tests.test_run import CLAUDE, GOOD, HAIKU, make_spec

CUT = Completion("", 1000, 500, 100, "max_tokens", "m", 300)
CUT_COST = (200 * 2.0 + 500 * 2.0 * 0.05 + 300 * 2.0 * 1.25 + 100 * 10.0) / 1e6  # claude-sonnet-5-5, online


def cut():
    return FatalError("limit", usage=CUT)


def tokens(exc):
    u = exc.value.usage
    return (u.input_tokens, u.cached_tokens, u.cache_write_tokens, u.output_tokens)


def read_usage(directory):
    return json.loads((directory / "usage.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- usage survives the error
def claude_msg(stop, text="x", out=7, **kw):
    return NS(stop_reason=stop, model="m", content=[NS(type="text", text=text)] if text else [],
              usage=NS(input_tokens=10, cache_read_input_tokens=30, cache_creation_input_tokens=5,
                       output_tokens=out), **kw)


@pytest.mark.parametrize("stop,text", [("max_tokens", "x"), ("schema_enforcement_failed", "x"), ("refusal", "x"),
                                       ("end_turn", "")])
def test_claude_failure_keeps_usage(stop, text):
    with pytest.raises(FatalError) as e:
        claude_completion(claude_msg(stop, text))
    assert tokens(e) == (45, 30, 5, 7)


@pytest.mark.parametrize("category,billed", [("cyber", False), ("cryptanalysis", False), ("general_harms", False),
                                             (None, False), ("bio", True), ("some_new_category", True)])
def test_claude_refusal_before_output_is_counted_only_when_billed(category, billed):
    msg = claude_msg("refusal", text="", out=0, stop_details=NS(category=category))
    with pytest.raises(FatalError) as e:
        claude_completion(msg)
    assert (e.value.usage is not None) == billed


def claude_stream_refusal(stop_details):
    """A refusal before any output, streamed through the real SDK."""
    events = [
        ("message_start", {"message": {"id": "m", "type": "message", "role": "assistant", "content": [],
                           "model": "claude-opus-5-6", "stop_reason": None, "stop_sequence": None,
                           "usage": {"input_tokens": 45, "output_tokens": 0}}}),
        ("message_delta", {"delta": {"stop_reason": "refusal", "stop_sequence": None, "stop_details": stop_details},
                           "usage": {"output_tokens": 0}}),
        ("message_stop", {}),
    ]
    body = "".join(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n" for k, v in events)
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode()))
    client = anthropic.Anthropic(api_key="x", http_client=httpx.Client(transport=transport))
    return ClaudeProvider(client).complete({"model": "claude-opus-5-6", "max_tokens": 300,
                                            "messages": [{"role": "user", "content": "U"}]})


@pytest.mark.parametrize("details,billed", [
    ({"type": "refusal", "category": "bio", "explanation": None}, True),
    ({"type": "refusal", "category": "cyber", "explanation": None}, False),
    ({"type": "refusal", "category": None, "explanation": None}, False),
    (None, True)])  # no details at all: unknown, so counted
def test_streamed_refusal_category_reaches_the_billing_rule(details, billed):
    with pytest.raises(FatalError, match="refused") as e:
        claude_stream_refusal(details)
    assert (e.value.usage is not None) == billed


def openai_body(finish="stop", text="hi", **details):
    return {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-6.2-sol",
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 9, "total_tokens": 2009,
                      "prompt_tokens_details": {"cached_tokens": 64, **details}}}


def openai_online(body):
    """Through the real SDK: the pinned version does not declare `cache_write_tokens`."""
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json=body))
    client = openai.OpenAI(api_key="x", http_client=httpx.Client(transport=transport))
    return OpenAIProvider(client).complete({"model": "gpt-6.2-sol", "messages": []})


@pytest.mark.parametrize("parse", [openai_online, _openai_body_completion])
def test_openai_reads_cache_writes(parse):
    assert parse(openai_body(cache_write_tokens=1500)).cache_write_tokens == 1500
    assert parse(openai_body()).cache_write_tokens == 0


@pytest.mark.parametrize("parse", [openai_online, _openai_body_completion])
@pytest.mark.parametrize("finish,text", [("length", "hi"), ("stop", "")])
def test_openai_failure_keeps_usage(parse, finish, text):
    with pytest.raises(FatalError) as e:
        parse(openai_body(finish, text, cache_write_tokens=1500))
    assert tokens(e) == (2000, 64, 1500, 9)


def gemini_obj(finish, text):
    return gemini_completion(NS(text=text, model_version="g", candidates=[NS(finish_reason=finish)],
                                usage_metadata=NS(prompt_token_count=50, cached_content_token_count=20,
                                                  candidates_token_count=6, thoughts_token_count=4)))


def gemini_dict(finish, text):
    return _gemini_dict_completion({
        "candidates": [{"finishReason": finish, "content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 50, "cachedContentTokenCount": 20, "candidatesTokenCount": 6,
                          "thoughtsTokenCount": 4}})


@pytest.mark.parametrize("parse", [gemini_obj, gemini_dict])
@pytest.mark.parametrize("finish,text", [("MAX_TOKENS", "x"), ("SAFETY", "x"), ("STOP", "")])
def test_gemini_failure_keeps_usage(parse, finish, text):
    with pytest.raises(FatalError) as e:
        parse(finish, text)
    assert tokens(e) == (50, 20, 0, 10)


def test_failure_without_usage_is_still_a_fatal_error():
    with pytest.raises(FatalError, match="block_reason"):
        gemini_completion(NS(text=None, candidates=None, usage_metadata=None,
                             prompt_feedback=NS(block_reason="SAFETY")))
    with pytest.raises(FatalError, match="finish_reason=none"):
        OpenAIProvider(NS(chat=NS(completions=NS(create=lambda **p: NS(choices=[], usage=None, model="m"))))
                       ).complete({})


# ---------------------------------------------------------------- the runs record it
def test_online_failure_is_billed(tmp_path):
    spec = make_spec(tmp_path, n=1, temps=(0,), workers=1)
    s = run_online(spec, FakeProvider([cut()]))
    assert s.done == 0 and len(s.failed) == 1
    assert s.est_cost_usd == pytest.approx(CUT_COST)
    usage = read_usage(run_dir(spec))
    assert (usage["input_tokens"], usage["cached_tokens"], usage["cache_write_tokens"],
            usage["output_tokens"]) == (1000, 500, 300, 100)
    raw = json.loads((run_dir(spec) / "raw_responses.jsonl").read_text(encoding="utf-8"))
    assert (raw["status"], raw["input_tokens"], raw["output_tokens"]) == ("api_error", 1000, 100)


def test_cost_cap_stops_a_run_where_every_answer_is_cut(tmp_path):
    spec = make_spec(tmp_path, n=10, temps=(0,), workers=1, cost_cap_usd=1.5 * CUT_COST)
    fake = FakeProvider([cut() for _ in range(10)])
    s = run_online(spec, fake)
    assert s.capped and len(fake.calls) == 2


def test_batch_failure_is_billed(tmp_path):
    spec = make_spec(tmp_path, n=1, temps=(0,), batch=True)  # claude-sonnet-5-5
    c = FakeClaude()
    bid = submit_batch(spec, None, c)
    c.status, c._results = "ended", [claude_ok("tdefault_r0", stop="max_tokens")]
    u = c._results[0].result.message.usage
    s = collect_batch(spec, bid, c)
    assert s.done == 0 and len(s.failed) == 1
    assert (s.input_tokens, s.output_tokens) == (u.input_tokens + (u.cache_read_input_tokens or 0)
                                                 + (u.cache_creation_input_tokens or 0), u.output_tokens)
    assert s.est_cost_usd > 0 and read_usage(run_dir(spec))["output_tokens"] == u.output_tokens


def test_category_creation_failure_is_billed(tmp_path):
    ds, _ = _make_grouped_dataset(tmp_path)
    with pytest.raises(FatalError):
        create_categories(tmp_path / "p", ds, "prompt", CLAUDE, FakeProvider([cut()]))
    usage = read_usage(next((tmp_path / "p" / "runs").glob("create_*")))
    assert usage["calls"] == 1 and usage["output_tokens"] == 100
    assert usage["est_cost_usd"] == pytest.approx(CUT_COST)


# ---------------------------------------------------------------- cache warm-up
class Concurrency:
    """Records how many calls were running when each call started. The first call can fail."""

    def __init__(self, first=None):
        self.lock, self.active, self.seen, self.first = threading.Lock(), 0, [], first

    def complete(self, params):
        with self.lock:
            self.active += 1
            self.seen.append(self.active)
            n = len(self.seen)
        time.sleep(0.05)
        with self.lock:
            self.active -= 1
        if n == 1 and self.first:
            raise self.first
        return ok(GOOD)


@pytest.mark.parametrize("first", [None, FatalError("boom")])
def test_first_request_runs_alone_then_workers_start(tmp_path, first):
    spec = make_spec(tmp_path, n=9, temps=(0,), workers=4)
    prov = Concurrency(first)
    run_online(spec, prov)
    assert prov.seen[:2] == [1, 1]  # the second call started after the first had ended
    assert max(prov.seen) > 1


def test_cache_is_warmed_once_across_temperatures(tmp_path):
    spec = make_spec(tmp_path, n=4, generation=HAIKU, temps=(0, 1), workers=4)
    prov = Concurrency()
    run_online(spec, prov)
    assert max(prov.seen[4:]) > 1 and prov.seen[4:].count(1) == 1  # second temperature: all four together


# ---------------------------------------------------------------- cache-write prices
def test_openai_cache_writes_cost_1_25x_from_gpt_5_6():
    # gpt-6.2-sol: $2 in, $0.10 cached, $10 out; the pricing page lists $2.50 write, $5.00 long, $1.25 batch
    def cost(*a, model="gpt-6.2-sol", **kw):
        return prices.usage_cost(model, *a, **kw) * 1e6
    assert cost(2000, 500, 1200, 50) == pytest.approx(300 * 2.0 + 500 * 0.10 + 1200 * 2.5 + 50 * 10.0)
    assert cost(2000, 0, 2000, 0, batch=True) == pytest.approx(2000 * 1.25)
    assert cost(300_000, 0, 300_000, 0) == pytest.approx(300_000 * 5.0)
    assert cost(2000, 500, 9999, 0) == pytest.approx(500 * 0.10 + 1500 * 2.5)  # never more than the prompt
    assert cost(2000, 0, 2000, 0, model="gpt-5.6-luna") == pytest.approx(2000 * 0.25)
    assert cost(2000, 0, 2000, 0, model="gpt-5.5") == pytest.approx(2000 * 5.0)  # no write charge


def test_gemini_4_cache_writes_from_2027_01_12():
    def cost(n, cached=0, model="gemini-4-neon", on="2027-01-12", **kw):
        return prices.usage_cost(model, n, cached, 0, 0, on=on, **kw) * 1e6
    assert cost(5000, 1000, on="2027-01-11") == pytest.approx(4000 * 3.0 + 1000 * 0.15)
    assert cost(5000, 1000) == pytest.approx(4000 * 3.75 + 1000 * 0.15)
    assert cost(4095) == pytest.approx(4095 * 3.0)  # below the cache minimum nothing is written
    assert cost(5000, batch=True) == pytest.approx(0.5 * 5000 * 3.0)  # batch jobs are exempt
    assert cost(5000, model="gemini-helium") == pytest.approx(5000 * 1.875)
    assert cost(5000, model="gemini-3.5-flash-lite") == pytest.approx(5000 * 0.30)


def test_gemini_upper_bound_is_disclosed():
    assert prices.cost_notes("gemini-4-neon", batch=False, on="2027-01-11") == []
    assert "upper bound" in prices.cost_notes("gemini-4-neon", batch=False, on="2027-01-12")[0]
    assert prices.cost_notes("gemini-4-neon", batch=True, on="2027-01-12") == []
    assert prices.cost_notes("gemini-3.5-flash-lite", batch=False, on="2027-01-12") == []
    assert prices.cost_notes("gpt-6.2-sol", batch=False, on="2027-01-12") == []
