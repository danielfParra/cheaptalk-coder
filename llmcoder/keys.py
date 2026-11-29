"""API keys: OS keychain first, then the CHEAPTALK_CODER_KEY_<PROVIDER> environment variable
(the older LLMCODER_KEY_<PROVIDER> name still works). Never logged."""
import os

import keyring

SERVICE = "llmcoder"  # keychain service: kept from the old name so saved keys keep working


class KeyMissingError(RuntimeError):
    pass


def set_key(provider: str, value: str) -> None:
    keyring.set_password(SERVICE, provider, value)


def get_key(provider: str) -> str:
    try:
        value = keyring.get_password(SERVICE, provider)
    except Exception:  # no usable keychain backend: fall through to the environment
        value = None
    if value:
        return value
    var = f"CHEAPTALK_CODER_KEY_{provider.upper()}"
    value = os.environ.get(var) or os.environ.get(f"LLMCODER_KEY_{provider.upper()}")
    if value:
        return value
    raise KeyMissingError(f"No API key for {provider}. Save one with `cheaptalk-coder keys set {provider}` "
                          f"(OS keychain) or set the environment variable {var}.")
