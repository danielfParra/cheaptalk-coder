import os
from pathlib import Path

import pytest

ANALYSIS = Path(os.environ.get(
    "LLMCODER_ANALYSIS",
    r"C:\Users\danie\Dropbox\Javeriana\Proyecto LLMS text\LLMS_Project\LLMS_analysis"))



@pytest.fixture(autouse=True)
def fake_keyring(monkeypatch):
    """Never touch the real OS keychain: keyring is an in-memory dict in every test."""
    import keyring
    store: dict = {}
    monkeypatch.setattr(keyring, "set_password", lambda service, user, value: store.__setitem__((service, user), value))
    monkeypatch.setattr(keyring, "get_password", lambda service, user: store.get((service, user)))
    return store


LIVE_SKIP_REASON = "live test: set LLMCODER_LIVE=1 to run (spends API credits)"


def pytest_collection_modifyitems(config, items):
    """Skip every @pytest.mark.live test unless LLMCODER_LIVE=1 (live tests spend API credits)."""
    if os.environ.get("LLMCODER_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason=LIVE_SKIP_REASON)
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
