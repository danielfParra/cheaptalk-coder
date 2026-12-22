import json
from types import SimpleNamespace as NS

import pytest

from llmcoder import providers
from llmcoder.providers import (ClaudeProvider, Completion, FatalError, GeminiProvider,
                                OpenAIProvider, with_retry)
from tests.fakes import FakeProvider, ok


class HttpErr(Exception):
    def __init__(self, status_code):
        super().__init__("boom")
        self.status_code = status_code


def run(responses, **kw):
    fake = FakeProvider(responses)
    sleeps, caps = [], []

    def rand(lo, hi):
        caps.append(hi)
        return hi / 2

    result = with_retry(lambda: fake.complete({}), sleep=sleeps.append, rand=rand, **kw)
    return fake, sleeps, caps, result


def test_retry_then_success():
    fake, sleeps, caps, result = run([HttpErr(429)] * 3 + [ok("x")])
    assert result.text == "x" and len(fake.calls) == 4
    assert len(sleeps) == 3 and caps == sorted(caps) and caps == [1.0, 2.0, 4.0]
    assert all(s <= c for s, c in zip(sleeps, caps))


def test_cap_is_respected():
    _, _, caps, _ = run([HttpErr(503)] * 4 + [ok()], base=10.0, cap=15.0)
    assert caps == [10.0, 15.0, 15.0, 15.0]


def test_connection_error_retried():
    fake, sleeps, _, _ = run([ConnectionError("x"), TimeoutError("y"), ok()])
    assert len(fake.calls) == 3 and len(sleeps) == 2


def test_fatal_not_retried():
    fake = FakeProvider([HttpErr(400), ok()])
    sleeps = []
    with pytest.raises(FatalError):
        with_retry(lambda: fake.complete({}), sleep=sleeps.append)
    assert len(fake.calls) == 1 and sleeps == []


def test_exhausted_attempts_is_fatal():
    fake = FakeProvider([HttpErr(429)] * 3)
    with pytest.raises(FatalError, match="3 attempts"):
        with_retry(lambda: fake.complete({}), attempts=3, sleep=lambda s: None)
    assert len(fake.calls) == 3


def test_refusal_is_fatal():
    stub = NS(content=[], stop_reason="refusal", usage=NS(input_tokens=1, output_tokens=0,
              cache_read_input_tokens=0, cache_creation_input_tokens=0), model="m")
    client = NS(messages=NS(stream=lambda **p: _Stream(stub)))
    fake = ClaudeProvider(client)
    sleeps = []
    with pytest.raises(FatalError, match="refus"):
        with_retry(lambda: fake.complete({}), sleep=sleeps.append)
    assert sleeps == []


def test_schema_enforcement_failed_is_fatal_through_the_sdk():
    """The pinned SDK predates this stop reason; the cut JSON must not be coded."""
    import anthropic
    import httpx

    events = [
        ("message_start", {"message": {"id": "m", "type": "message", "role": "assistant", "content": [],
                           "model": "claude-opus-5-6", "stop_reason": None, "stop_sequence": None,
                           "usage": {"input_tokens": 1, "output_tokens": 0}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": '{"a": 1}'}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "schema_enforcement_failed", "stop_sequence": None},
                           "usage": {"output_tokens": 5}}),
        ("message_stop", {}),
    ]
    body = "".join(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n" for k, v in events)
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode()))
    client = anthropic.Anthropic(api_key="x", http_client=httpx.Client(transport=transport))
    params = {"model": "claude-opus-5-6", "max_tokens": 300, "messages": [{"role": "user", "content": "U"}]}
    sleeps = []
    with pytest.raises(FatalError, match="did not match the --structured schema"):
        with_retry(lambda: ClaudeProvider(client).complete(params), sleep=sleeps.append)
    assert sleeps == []


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        return self.msg


def test_usage_mapping_claude():
    msg = NS(content=[NS(type="text", text="a"), NS(type="thinking", text="no"), NS(type="text", text="b")],
             stop_reason="end_turn", model="claude-x",
             usage=NS(input_tokens=10, cache_read_input_tokens=30, cache_creation_input_tokens=5, output_tokens=7))
    c = ClaudeProvider(NS(messages=NS(stream=lambda **p: _Stream(msg)))).complete({})
    assert c == Completion("a\nb", 45, 30, 7, "end_turn", "claude-x", 5)


def test_usage_mapping_claude_none_fields():
    msg = NS(content=[NS(type="text", text="a")], stop_reason="end_turn", model="m",
             usage=NS(input_tokens=10, cache_read_input_tokens=None, cache_creation_input_tokens=None,
                      output_tokens=None))
    c = ClaudeProvider(NS(messages=NS(stream=lambda **p: _Stream(msg)))).complete({})
    assert (c.input_tokens, c.cached_tokens, c.output_tokens) == (10, 0, 0)


def test_usage_mapping_openai():
    resp = NS(choices=[NS(finish_reason="stop", message=NS(content="hi"))], model="gpt-x",
              usage=NS(prompt_tokens=100, completion_tokens=9, prompt_tokens_details=NS(cached_tokens=64)))
    client = NS(chat=NS(completions=NS(create=lambda **p: resp)))
    assert OpenAIProvider(client).complete({}) == Completion("hi", 100, 64, 9, "stop", "gpt-x")


def test_openai_non_stop_is_fatal():
    resp = NS(choices=[NS(finish_reason="length", message=NS(content="hi"))], model="m",
              usage=NS(prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None))
    client = NS(chat=NS(completions=NS(create=lambda **p: resp)))
    with pytest.raises(FatalError):
        OpenAIProvider(client).complete({})


def _gemini(finish="STOP", text="ok"):
    resp = NS(text=text, model_version="gemini-x", candidates=[NS(finish_reason=finish)],
              usage_metadata=NS(prompt_token_count=50, cached_content_token_count=20,
                                candidates_token_count=6, thoughts_token_count=4))
    return GeminiProvider(NS(models=NS(generate_content=lambda **p: resp)))


def test_usage_mapping_gemini():
    c = _gemini().complete({})
    assert c == Completion("ok", 50, 20, 10, "STOP", "gemini-x")


def test_gemini_max_tokens_is_fatal():
    with pytest.raises(FatalError, match="limit"):
        _gemini("FinishReason.MAX_TOKENS").complete({})


def test_empty_text_is_fatal():
    with pytest.raises(FatalError):
        _gemini(text="  ").complete({})


def test_make_provider_caches_clients_and_hides_key():
    a = providers.make_provider("claude", "sk-test-1")
    b = providers.make_provider("claude", "sk-test-1")
    assert a.client is b.client
    assert providers.make_provider("chatgpt", "k").client is not None
    assert providers.make_provider("gemini", "k").client is not None
    with pytest.raises(ValueError):
        providers.make_provider("nope", "k")


@pytest.mark.parametrize("finish", ["FinishReason.SAFETY", "RECITATION", "FinishReason.OTHER", "None", ""])
def test_gemini_non_stop_finish_is_fatal(finish):
    with pytest.raises(FatalError, match="No complete answer"):
        _gemini(finish).complete({})


@pytest.mark.parametrize("finish", ["STOP", "FinishReason.STOP"])
def test_gemini_stop_finish_accepted(finish):
    assert _gemini(finish).complete({}).text == "ok"


def test_gemini_block_reason_is_fatal():
    resp = NS(text="", model_version="m", candidates=None, prompt_feedback=NS(block_reason="PROHIBITED_CONTENT"),
              usage_metadata=NS(prompt_token_count=1, cached_content_token_count=0, candidates_token_count=0,
                                thoughts_token_count=0))
    provider = GeminiProvider(NS(models=NS(generate_content=lambda **p: resp)))
    with pytest.raises(FatalError, match="block_reason=PROHIBITED_CONTENT"):
        provider.complete({})
