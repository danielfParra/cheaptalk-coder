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
    monkeypatch.delenv("CHEAPTALK_CODER_KEY_CHATGPT", raising=False)
    with pytest.raises(KeyMissingError) as e:
        get_key("chatgpt")
    msg = str(e.value)
    assert "CHEAPTALK_CODER_KEY_CHATGPT" in msg and "cheaptalk-coder keys set chatgpt" in msg
    assert "LLMCODER" not in msg  # only the new name is advertised


def test_env_key_new_name_first_then_old_name(monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CHATGPT", "old-k")
    monkeypatch.delenv("CHEAPTALK_CODER_KEY_CHATGPT", raising=False)
    assert get_key("chatgpt") == "old-k"  # the old variable still works
    monkeypatch.setenv("CHEAPTALK_CODER_KEY_CHATGPT", "new-k")
    assert get_key("chatgpt") == "new-k"


def test_key_never_printed(monkeypatch, capsys, fake_keyring):
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-very-secret")
    assert cli.main(["keys", "set", "claude"]) == 0
    out = capsys.readouterr()
    assert "sk-very-secret" not in out.out + out.err
    assert out.out.strip() == "Key saved for claude."
    assert fake_keyring[("llmcoder", "claude")] == "sk-very-secret"
