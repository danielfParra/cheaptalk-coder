"""Heuristic personal-data scan over the texts that would be sent to a provider."""
import re
from dataclasses import dataclass

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ID_NUMBER = re.compile(r"(?<!\d)\d{8,}(?!\d)")
# 7+ digits, optionally with spaces/dashes between them and a leading +.
PHONE = re.compile(r"(?<![\w])\+?\d(?:[ -]?\d){6,}(?!\d)")


@dataclass
class PiiHit:
    row_id: int
    kind: str
    match: str


def scan(texts: dict[int, str]) -> list[PiiHit]:
    """Return personal-data hits per row.

    Rule for overlap: a plain run of 8+ consecutive digits is reported only as
    `id_number`, never also as `phone`. `phone` is reported for 7+ digit
    sequences that contain a separator (space or dash) or a leading `+`, or are
    exactly 7 digits.
    """
    hits: list[PiiHit] = []
    for row_id, text in texts.items():
        for m in EMAIL.finditer(text):
            hits.append(PiiHit(row_id, "email", m.group()))
        for m in ID_NUMBER.finditer(text):
            hits.append(PiiHit(row_id, "id_number", m.group()))
        for m in PHONE.finditer(text):
            s = m.group()
            if re.fullmatch(r"\d{8,}", s):
                continue
            hits.append(PiiHit(row_id, "phone", s))
    return hits
