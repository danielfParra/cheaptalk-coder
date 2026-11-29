"""`cheaptalk-coder check-models`: a tiny live call per model (spends credits; never run by tests)."""
from llmcoder.catalog import MODELS, GenerationConfig, request_payload
from llmcoder.providers import make_provider

PING = "Reply with an empty Python dictionary: {}"


def probe_model(model: str, key: str) -> dict:
    """Send tiny requests and report which parameter sets the provider accepted."""
    spec = MODELS[model]
    provider = make_provider(spec.provider, key)
    tokens = max(256, min(1024, spec.max_tokens))
    base = GenerationConfig(model, spec.default_effort, spec.thinking_modes[0] if spec.thinking_modes else "",
                            max_tokens=tokens)
    variants = {"base": (base, None)}
    if base.allows_temperature:
        variants["temperature"] = (base, 0)
    elif spec.temperature == "none" and "none" in spec.efforts:
        variants["temperature"] = (GenerationConfig(model, "none", base.thinking, tokens), 0)
    elif spec.temperature == "disabled" and "disabled" in spec.thinking_modes:
        variants["temperature"] = (GenerationConfig(model, base.effort, "disabled", tokens), 0)
    accepted, rejected = [], {}
    for name, (cfg, temp) in variants.items():
        try:
            provider.complete(request_payload(cfg, PING, "ping", temp))
            accepted.append(name)
        except Exception as e:  # trimmed; the key is masked in case an SDK echoes it
            rejected[name] = f"{type(e).__name__}: {str(e)[:200]}".replace(key, "***")
    return {"model": model, "provider": spec.provider, "accepted": accepted, "rejected": rejected}
