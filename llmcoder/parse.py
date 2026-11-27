"""Parse a model answer into a schema-complete label dict.

Mirrors ``parse_llm_dict`` from the paper pipeline (Code/text_llms_new.py),
except that failures raise ``ParseError`` and a JSON fallback is tried so
structured-output models returning ``true``/``false``/``null`` still parse.
"""
import ast
import json
import re

PAPER_LABEL_KEYS: dict[str, list[str]] = {
    "managerial_leadership_Jordi_Cooper": [
        "any_suggestion",
        "suggest_safe",
        "suggest_efficient",
        "agree_proposal",
        "discuss_coordinate",
        "discuss_fairness",
        "discuss_efficient",
        "discuss_rules",
        "explanation",
        "discuss_howtoplay",
        "ask_game",
        "receive_report",
        "truthful",
        "falsehood",
        "contradict",
        "neither_report",
    ],
}

PAPER_ALIASES: dict[str, dict[str, str]] = {
    "managerial_leadership_Jordi_Cooper": {
        "discuss_coordinte": "discuss_coordinate",
        "discusscoordinate": "discuss_coordinate",
        "discusshowtoplay": "discuss_howtoplay",
    },
}


class ParseError(ValueError):
    def __init__(self, snippet: str, message: str = "could not parse model answer", length: int | None = None):
        # The text can end up in logs and tracebacks, so it never carries the model's answer.
        super().__init__(f"{message} (answer length {length if length is not None else len(snippet)})")
        self.snippet = snippet


def parse_answer(
    ans: str,
    expected_keys: list[str],
    aliases: dict[str, str] | None = None,
) -> dict[str, object]:
    snippet = ans[:300] if isinstance(ans, str) else str(ans)[:300]
    if not isinstance(ans, str):
        raise ParseError(snippet, "answer is not text", len(snippet))
    aliases = aliases or {}

    raw = ans[ans.find("{"): ans.rfind("}") + 1]
    try:
        parsed = ast.literal_eval(raw)
    except Exception:
        try:
            parsed = json.loads(raw)
        except Exception:
            raise ParseError(snippet, length=len(ans)) from None
    if not isinstance(parsed, dict):
        raise ParseError(snippet, "answer is not a dict", len(ans))

    canonical_to_expected = {
        re.sub(r"[^a-z_]", "", key.lower()): key for key in expected_keys
    }
    normalized: dict[str, object] = {}
    for k, v in parsed.items():
        key = str(k).strip().lower()
        key = aliases.get(key, key)
        expected = canonical_to_expected.get(re.sub(r"[^a-z_]", "", key))
        if expected is not None:
            normalized[expected] = v
    if not normalized:
        raise ParseError(snippet, "no expected keys found", len(ans))

    complete: dict[str, object] = {key: 0 for key in expected_keys}
    complete.update(normalized)
    return complete
