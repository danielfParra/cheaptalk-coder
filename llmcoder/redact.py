"""Remove keys and `key=...` fragments from text that may be printed or written to disk."""
import re

_SECRET = re.compile(r"(?i)\b(?:api_?key|key)\s*[=:]\s*\S+|\bsk-[A-Za-z0-9_\-]{6,}")


def redact(text: str, key: str | None = None) -> str:
    if key:
        text = text.replace(key, "***")
    return _SECRET.sub("***", text)
