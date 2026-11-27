import pytest

from llmcoder.parse import PAPER_ALIASES, PAPER_LABEL_KEYS, ParseError, parse_answer
from parity import code_reference

KEYS = code_reference.EXPECTED_LABEL_KEYS
ALIASES = code_reference.LEGACY_KEY_ALIASES
PROJECT = "managerial_leadership_Jordi_Cooper"

ANSWERS = [
    "{'any_suggestion': 1, 'suggest_safe': 0}",
    "Sure! Here it is: {'any_suggestion': 1, 'truthful': 1} hope it helps",
    "{'suggest_safe ': 1}",
    "{'discuss_coordinte': 1}",
    "{'\ufeffany_suggestion': 1, 'ask_game': 0}",
    "{'any_suggestion': '1', 'suggest_safe': 0.5, 'truthful': True}",
    "{'ask_game': 1}",
    "{'any_suggestion': 1, 'bogus': 5, 'another': 'x', 'ask_game': 1}",
    "```python\n{'DISCUSSCOORDINATE': 1, 'Discusshowtoplay': 1}\n```",
    "{'any_suggestion': False, 'explanation': 'yes'}",
    "{\"any_suggestion\": 1, \"neither_report\": 1}",
    "\u2022 {'\u200bcontradict': 1, 'receive_report': 1}",
]


def test_paper_constants_match_reference():
    assert PAPER_LABEL_KEYS[PROJECT] == KEYS
    assert PAPER_ALIASES[PROJECT] == ALIASES


def test_parity_with_code_parse():
    compared = 0
    for s in ANSWERS:
        ref = code_reference.parse_llm_dict(s)
        if "error" in ref:
            continue
        got = parse_answer(s, KEYS, ALIASES)
        assert got == ref, s
        assert list(got) == list(ref), s
        compared += 1
    assert compared >= 10


@pytest.mark.parametrize("s", [
    "no braces here",
    "[1, 2, 3]",
    "{'foo': 1, 'bar': 2}",
    "{}",
    "{'any_suggestion': 1",
    "{1, 2}",
    "",
])
def test_error_cases_raise(s):
    with pytest.raises(ParseError) as ei:
        parse_answer(s, KEYS, ALIASES)
    assert ei.value.snippet == s[:300]


def test_snippet_truncated_to_300():
    s = "x" * 500
    with pytest.raises(ParseError) as ei:
        parse_answer(s, KEYS)
    assert ei.value.snippet == "x" * 300


def test_json_true_parses():
    s = '{"any_suggestion": true, "suggest_safe": false, "ask_game": null}'
    got = parse_answer(s, KEYS, ALIASES)
    assert got["any_suggestion"] is True
    assert got["suggest_safe"] is False
    assert got["ask_game"] is None
    assert got["truthful"] == 0
    assert list(got) == KEYS


def test_json_non_dict_raises():
    with pytest.raises(ParseError):
        parse_answer("{} ", KEYS)
    with pytest.raises(ParseError):
        parse_answer("x {1} y", KEYS)


def test_exception_text_has_no_model_answer_but_snippet_attribute_does():
    answer = "SECRET-ANSWER {'any_suggestion': 1"
    with pytest.raises(ParseError) as ei:
        parse_answer(answer, KEYS)
    text = str(ei.value)
    assert "SECRET-ANSWER" not in text and "any_suggestion" not in text
    assert str(len(answer)) in text and "could not parse model answer" in text
    assert ei.value.snippet == answer


def test_all_parse_error_reasons_hide_the_answer():
    for answer, reason in (("{1, 2, 'SECRET'}", "answer is not a dict"), ("{'foo': 'SECRET'}", "no expected keys")):
        with pytest.raises(ParseError) as ei:
            parse_answer(answer, KEYS)
        assert "SECRET" not in str(ei.value) and reason in str(ei.value)
