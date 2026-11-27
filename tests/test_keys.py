import pytest

from llmcoder import cli
from llmcoder.keys import KeyMissingError, get_key, set_key


def test_key_roundtrip_uses_service_and_username(fake_keyring):
    set_key("claude", "sk-secret")
    assert fake_keyring[("llmcoder", "claude")] == "sk-secret"
    assert get_key("claude") == "sk-secret"


def test_key_env_fallback(monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_GEMINI", "env-key")
    assert get_key("gemini") == "env-key"


def test_key_missing_names_both_places(monkeypatch):
    monkeypatch.delenv("LLMCODER_KEY_CHATGPT", raising=False)
    with pytest.raises(KeyMissingError) as e:
        get_key("chatgpt")
    assert "LLMCODER_KEY_CHATGPT" in str(e.value) and "keys set chatgpt" in str(e.value)


def test_key_never_printed(monkeypatch, capsys, fake_keyring):
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-very-secret")
    assert cli.main(["keys", "set", "claude"]) == 0
    out = capsys.readouterr()
    assert "sk-very-secret" not in out.out + out.err
    assert out.out.strip() == "Key saved for claude."
    assert fake_keyring[("llmcoder", "claude")] == "sk-very-secret"
