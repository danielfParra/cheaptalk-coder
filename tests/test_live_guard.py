import pytest

from tests.conftest import LIVE_SKIP_REASON, pytest_collection_modifyitems


class _Item:
    def __init__(self, live):
        self.keywords = {"live": True} if live else {}
        self.markers = []

    def add_marker(self, marker):
        self.markers.append(marker)


def test_live_guard_skips_without_env(monkeypatch):
    monkeypatch.delenv("LLMCODER_LIVE", raising=False)
    live, normal = _Item(True), _Item(False)
    pytest_collection_modifyitems(None, [live, normal])
    assert [m.name for m in live.markers] == ["skip"]
    assert live.markers[0].kwargs["reason"] == LIVE_SKIP_REASON == (
        "live test: set LLMCODER_LIVE=1 to run (spends API credits)")
    assert normal.markers == []


def test_live_guard_allows_with_env(monkeypatch):
    monkeypatch.setenv("LLMCODER_LIVE", "1")
    live = _Item(True)
    pytest_collection_modifyitems(None, [live])
    assert live.markers == []


@pytest.mark.live
def test_live_marked_test_is_skipped_by_default():
    raise AssertionError("must never run without LLMCODER_LIVE=1")
