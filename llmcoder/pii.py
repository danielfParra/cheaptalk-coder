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


KIND_LABELS = {"email": "an email address", "id_number": "an ID-like number", "phone": "a phone number"}


def describe_kinds(texts: dict[int, str]) -> str:
    """Names the kinds of personal-data hits in `texts` (never the matched text); empty when there are none."""
    kinds = sorted({h.kind for h in scan(texts)})
    return " and ".join(KIND_LABELS[k] for k in kinds)


def hits_digest(hits: list[PiiHit]) -> str:
    """Hash of the exact hits (row, kind, match): acceptance must not carry over when the hits change."""
    import hashlib
    import json
    payload = sorted([h.row_id, h.kind, h.match] for h in hits)
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def mask_text(text: str) -> tuple[str, int]:
    """Replace emails, ID-like digit runs, and phone numbers in `text` with redaction tokens."""
    count = 0

    def _sub(pattern: re.Pattern[str], token: str, s: str, *, skip_plain_digits: bool = False) -> str:
        nonlocal count

        def _rep(m: re.Match[str]) -> str:
            nonlocal count
            val = m.group()
            if skip_plain_digits and re.fullmatch(r"\d{8,}", val):
                return val
            count += 1
            return token

        return pattern.sub(_rep, s)

    out = _sub(EMAIL, "[REDACTED_EMAIL]", text)
    out = _sub(ID_NUMBER, "[REDACTED_ID]", out)
    out = _sub(PHONE, "[REDACTED_PHONE]", out, skip_plain_digits=True)
    return out, count
