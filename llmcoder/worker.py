"""Background worker: `python -m llmcoder.worker <spec_path>`. The key comes from LLMCODER_KEY_<PROVIDER>."""
import os
import re
import sys
from pathlib import Path

from llmcoder.providers import make_provider
from llmcoder.run import acquire_lock, load_spec, run_online, write_manifest


_SECRET = re.compile(r"(?i)\b(?:api_?key|key)\s*[=:]\s*\S+|\bsk-[A-Za-z0-9_\-]{6,}")


def redact(text: str, key: str | None = None) -> str:
    if key:
        text = text.replace(key, "***")
    return _SECRET.sub("***", text)


def main(argv: list[str]) -> int:
    spec_path = Path(argv[0])
    directory = spec_path.parent
    key = None
    try:
        spec = load_spec(spec_path)
        provider_id = spec.generation.spec.provider
        key = os.environ.get(f"LLMCODER_KEY_{provider_id.upper()}")
        if not key:
            raise RuntimeError(f"Missing environment variable LLMCODER_KEY_{provider_id.upper()}.")
        provider = make_provider(provider_id, key)
        with acquire_lock(directory):
            write_manifest(spec, directory)
            run_online(spec, provider, directory=directory)
    except Exception as e:  # recorded as type and message only, never the key
        (directory / "worker_error.txt").write_text(redact(f"{type(e).__name__}: {e}", key), encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
