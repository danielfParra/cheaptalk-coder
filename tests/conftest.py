import os
from pathlib import Path

ANALYSIS = Path(os.environ.get(
    "LLMCODER_ANALYSIS",
    r"C:\Users\danie\Dropbox\Javeriana\Proyecto LLMS text\LLMS_Project\LLMS_analysis"))


import pytest


@pytest.fixture(autouse=True)
def fake_keyring(monkeypatch):
    """Never touch the real OS keychain: keyring is an in-memory dict in every test."""
    import keyring
    store: dict = {}
    monkeypatch.setattr(keyring, "set_password", lambda service, user, value: store.__setitem__((service, user), value))
    monkeypatch.setattr(keyring, "get_password", lambda service, user: store.get((service, user)))
    return store
