from llmcoder.pii import scan


def test_pii_finds_email_phone():
    hits = scan({0: "mail me at ana@x.com or call +57 300 123 4567", 1: "ok"})
    kinds = {(h.row_id, h.kind) for h in hits}
    assert (0, "email") in kinds and (0, "phone") in kinds
    assert all(h.row_id == 0 for h in hits)


def test_pii_ignores_game_moves():
    assert scan({0: "f3 c3", 1: "I pick 12 and 345", 2: "round 2024"}) == []


def test_long_digit_run_is_id_number_only():
    hits = scan({0: "cc 1020304050"})
    assert [h.kind for h in hits] == ["id_number"]
