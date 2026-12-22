import importlib.util

import pytest

from conftest import ANALYSIS
from llmcoder import catalog, prices
from llmcoder.catalog import GenerationConfig, request_payload

OLD = ANALYSIS / "tool" / "model_config.py"


def _load_old():
    spec_ = importlib.util.spec_from_file_location("old_model_config", OLD)
    old = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(old)
    return old


@pytest.mark.skipif(not OLD.exists(), reason="ANALYSIS tool/model_config.py absent")
def test_port_matches_v101():
    old = _load_old()
    # The catalog date was refreshed on purpose; it is the only metadata that may differ.
    old.CATALOG_DATE = catalog.CATALOG_DATE
    assert set(old.MODELS) <= set(catalog.MODELS)
    for m, spec in old.MODELS.items():
        thinking = spec.thinking_modes[0] if spec.thinking_modes else ""
        new_cfg = GenerationConfig(m, spec.default_effort, thinking)
        old_cfg = old.GenerationConfig(m, spec.default_effort, thinking)
        assert request_payload(new_cfg, "P", "U", style="system") == old.request_payload(old_cfg, "P", "U"), m
        args = ("P", '[{"message": "hi"}]', "message", "game", ["id"], "run-1")
        assert catalog.run_fingerprint(new_cfg, *args) == old.run_fingerprint(old_cfg, *args), m
        new_spec = catalog.MODELS[m]
        # Deliberate change (reference 2026-11-26): Haiku 5.5 also takes thinking "disabled".
        old_modes = spec.thinking_modes + (("disabled",) if m == "claude-haiku-5-5" else ())
        assert (new_spec.provider, new_spec.efforts, new_spec.default_effort, new_spec.temperature,
                new_spec.thinking_modes) == (spec.provider, spec.efforts, spec.default_effort,
                                             spec.temperature, old_modes), m
    assert (catalog.APP_VERSION, catalog.EFFORTS) == (old.APP_VERSION, old.EFFORTS)
    assert catalog.CATALOG_DATE == "2026-11-26"
    # Deliberate changes to existing entries (this task's spec): only the Gemini 4 output budget.
    argon = catalog.MODELS["gemini-4-argon"]
    assert (argon.max_tokens, argon.default_max_tokens, argon.structured_output) == (65536, 32768, "recommended")
    assert catalog.MODELS["gemini-3-flash-preview"].status == "preview"
    assert catalog.MODELS["gemini-3.1-pro-preview"].status == "preview"


def test_gemini_paper_style():
    payload = request_payload(GenerationConfig("gemini-3-flash-preview", "high"), "P", "U")
    assert payload["contents"] == "P\n\nU"
    assert "system_instruction" not in payload["config"]


@pytest.mark.skipif(not OLD.exists(), reason="ANALYSIS tool/model_config.py absent")
def test_gemini_system_style_matches_v101():
    old = _load_old()
    for model in ("gemini-3-flash-preview", "gemini-4-argon"):
        spec = old.MODELS[model]
        assert (request_payload(GenerationConfig(model, spec.default_effort), "P", "U", style="system")
                == old.request_payload(old.GenerationConfig(model, spec.default_effort), "P", "U"))


def test_claude_and_openai_unchanged_by_style():
    for cfg in (GenerationConfig("claude-haiku-5-5", "medium", "adaptive"), GenerationConfig("gpt-6.1-sol", "low")):
        assert request_payload(cfg, "P", "U") == request_payload(cfg, "P", "U", style="system")


def test_unknown_style_rejected():
    with pytest.raises(ValueError):
        request_payload(GenerationConfig("gpt-6.1-sol", "low"), "P", "U", style="other")


NEW_IDS = ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-sol", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
           "gpt-5.5", "claude-fable-5-2", "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon",
           "gemini-3.6-flash", "gemini-3.1-flash-lite", "claude-opus-5-6", "claude-sonnet-5-6",
           "gpt-6.3-astra", "gemini-helium"]


def test_new_models_present():
    for m in NEW_IDS:
        assert m in catalog.MODELS, m
        spec = catalog.MODELS[m]
        assert spec.default_effort in spec.efforts or not spec.efforts, m


def test_gpt62_rejects_none():
    with pytest.raises(ValueError):
        GenerationConfig("gpt-6.2-sol", "none").validate()
    GenerationConfig("gpt-6.2-sol", "max").validate()


def test_gemini4_xhigh_ok_minimal_rejected():
    for m in ("gemini-4-neon", "gemini-4-hydrogen"):
        GenerationConfig(m, "xhigh").validate()
        with pytest.raises(ValueError):
            GenerationConfig(m, "minimal").validate()
    for m in ("gemini-4-carbon", "gemini-4-argon", "gemini-3.8-flash"):
        with pytest.raises(ValueError):
            GenerationConfig(m, "xhigh").validate()
    assert catalog.MODELS["gemini-4-neon"].default_effort == "high"


def test_gpt_6_3_astra_and_gemini_helium():
    for effort in ("none", "max"):  # Chat Completions may reject max on 6.3 Astra
        with pytest.raises(ValueError):
            GenerationConfig("gpt-6.3-astra", effort).validate()
    GenerationConfig("gpt-6.3-astra", "xhigh").validate()
    for effort in ("minimal", "xhigh"):
        GenerationConfig("gemini-helium", effort).validate()
    assert catalog.MODELS["gemini-helium"].default_effort == "high"
    assert prices.usage_cost("gpt-6.3-astra", 1000, 1000, 0, 100) == pytest.approx((1000 * 0.40 + 100 * 40) / 1e6)
    assert prices.price_for("gpt-6.3-astra", input_tokens=272_001) == (16.0, 60.0)
    assert prices.usage_cost("gemini-helium", 1000, 1000, 0, 100, batch=True) == pytest.approx(
        (1000 * 0.075 + 100 * 7.5) / 1e6 / 2)


def test_structured_and_token_defaults():
    for m, spec in catalog.MODELS.items():
        if m.startswith("gemini-4-") or m == "gemini-helium":
            assert (spec.structured_output, spec.default_max_tokens, spec.max_tokens) == ("recommended", 32768, 65536), m
        elif m.startswith(("gpt-6.2-", "gpt-6.3-")):
            assert spec.structured_output == "recommended", m
        else:
            assert spec.structured_output == "optional" and spec.default_max_tokens == 8192, m


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
          "additionalProperties": False}


def test_structured_schema_shapes():
    claude = request_payload(GenerationConfig("claude-haiku-5-5", "low", "adaptive"), "P", "U",
                             structured_schema=SCHEMA)
    assert claude["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    haiku45 = request_payload(GenerationConfig("claude-haiku-4-5-20251001", "", "disabled"), "P", "U",
                              structured_schema=SCHEMA)
    assert haiku45["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
    gpt = request_payload(GenerationConfig("gpt-6.2-sol", "low"), "P", "U", structured_schema=SCHEMA)
    assert gpt["response_format"] == {"type": "json_schema",
                                      "json_schema": {"name": "labels", "schema": SCHEMA, "strict": True}}
    gem = request_payload(GenerationConfig("gemini-4-neon", "low"), "P", "U", structured_schema=SCHEMA)
    assert gem["config"]["response_mime_type"] == "application/json"
    assert gem["config"]["response_json_schema"] == SCHEMA and "response_schema" not in gem["config"]
    plain = request_payload(GenerationConfig("gpt-6.2-sol", "low"), "P", "U")
    assert "response_format" not in plain


UNPRICED: set[str] = set()  # every catalog model has a published price (checked 2026-12-14)


def test_prices_cover_models():
    assert prices.PRICES_DATE == "2026-12-14"
    for m, spec in catalog.MODELS.items():
        if spec.status.startswith("shutdown:") or m in UNPRICED:
            continue
        assert m in prices.PRICES, m
        inp, out = prices.PRICES[m]
        assert 0 < inp < out, m


def _gemini_always(monkeypatch):
    monkeypatch.setitem(catalog.MODELS, "gemini-test-temp", catalog.ModelSpec("gemini", ("low",), "low", "always"))
    return catalog.GenerationConfig("gemini-test-temp", "low", "", 4096)


@pytest.mark.parametrize("style", ["paper", "system"])
def test_gemini_temperature_goes_inside_config(monkeypatch, style):
    gen = _gemini_always(monkeypatch)
    p = catalog.request_payload(gen, "P", "U", 0.5, style=style)
    assert p["config"]["temperature"] == 0.5 and "temperature" not in p
    assert "temperature" not in catalog.request_payload(gen, "P", "U", None)["config"]


def test_unsupported_provider_raises(monkeypatch):
    monkeypatch.setitem(catalog.MODELS, "weird", catalog.ModelSpec("mystery", ("low",), "low"))
    with pytest.raises(ValueError, match="Unsupported provider"):
        catalog.request_payload(catalog.GenerationConfig("weird", "low", "", 4096), "P", "U")


# ---- Haiku 5.5 thinking "disabled" ----
HAIKU_MSG = "Haiku 5.5 thinking 'disabled' works only at low, medium or high effort."


def test_haiku_disabled_payload_shape_and_other_modes_unchanged():
    p = request_payload(GenerationConfig("claude-haiku-5-5", "low", "disabled", 4096), "P", "U")
    assert p["thinking"] == {"type": "disabled"} and p["output_config"] == {"effort": "low"}
    a = request_payload(GenerationConfig("claude-haiku-5-5", "medium", "adaptive", 4096), "P", "U")
    assert a["thinking"] == {"type": "adaptive"}
    assert catalog.MODELS["claude-haiku-5-5"].thinking_modes[0] == "adaptive"  # the default stays adaptive


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_haiku_disabled_refused_at_xhigh_and_max(effort):
    with pytest.raises(ValueError) as e:
        GenerationConfig("claude-haiku-5-5", effort, "disabled").validate()
    assert str(e.value) == HAIKU_MSG
    with pytest.raises(ValueError):
        request_payload(GenerationConfig("claude-haiku-5-5", effort, "disabled"), "P", "U")


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_haiku_disabled_accepted_at_low_medium_high(effort):
    GenerationConfig("claude-haiku-5-5", effort, "disabled").validate()
    GenerationConfig("claude-haiku-5-5", effort, "adaptive").validate()
    GenerationConfig("claude-haiku-5-5", "max", "adaptive").validate()  # adaptive is fine at any effort


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5"])
def test_opus_and_sonnet_5_5_reject_disabled(model):
    with pytest.raises(ValueError, match="Unsupported thinking mode"):
        GenerationConfig(model, "low", "disabled").validate()


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_5_6_models_take_only_adaptive_thinking(model):
    for mode in ("disabled", "between_tools"):
        with pytest.raises(ValueError, match="Unsupported thinking mode"):
            GenerationConfig(model, "low", mode).validate()
    with pytest.raises(ValueError, match="Temperature"):
        GenerationConfig(model, "low", "adaptive").validate(0)
    for effort in catalog.EFFORTS:
        GenerationConfig(model, effort, "adaptive").validate()
    assert catalog.MODELS[model].default_effort == "medium"
    same_price = model.replace("5-6", "5-5")
    assert prices.PRICES[model] == prices.PRICES[same_price]
    assert prices.CLAUDE_CACHE_READ[model] == prices.CLAUDE_CACHE_READ[same_price] == 0.05


def test_retired_model_is_refused_from_its_shutdown_date(monkeypatch):
    from datetime import date
    from llmcoder import cli, prices

    assert catalog.MODELS["gemini-4-argon"].status == "shutdown:2026-12-15"
    monkeypatch.setattr(prices, "today", lambda: date(2026, 12, 14))
    assert cli.resolve_generation("gemini-4-argon", None, None, []).model == "gemini-4-argon"
    monkeypatch.setattr(prices, "today", lambda: date(2026, 12, 15))
    with pytest.raises(SystemExit, match="retired on 2026-12-15.*gemini-4-carbon"):
        cli.resolve_generation("gemini-4-argon", None, None, [])
    assert cli.resolve_generation("gemini-4-carbon", None, None, []).model == "gemini-4-carbon"
