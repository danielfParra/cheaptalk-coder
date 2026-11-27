import importlib.util
from pathlib import Path

import pytest

from llmcoder import catalog

OLD = Path(r"C:\Users\danie\Dropbox\Javeriana\Proyecto LLMS text\LLMS_Project\LLMS_analysis\tool\model_config.py")


@pytest.mark.skipif(not OLD.exists(), reason="ANALYSIS tool/model_config.py absent")
def test_port_matches_v101():
    spec_ = importlib.util.spec_from_file_location("old_model_config", OLD)
    old = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(old)
    assert set(catalog.MODELS) == set(old.MODELS)
    for m, spec in old.MODELS.items():
        thinking = spec.thinking_modes[0] if spec.thinking_modes else ""
        new_cfg = catalog.GenerationConfig(m, spec.default_effort, thinking)
        old_cfg = old.GenerationConfig(m, spec.default_effort, thinking)
        assert catalog.request_payload(new_cfg, "P", "U") == old.request_payload(old_cfg, "P", "U"), m
        args = ("P", '[{"message": "hi"}]', "message", "game", ["id"], "run-1")
        assert catalog.run_fingerprint(new_cfg, *args) == old.run_fingerprint(old_cfg, *args), m
    assert (catalog.APP_VERSION, catalog.CATALOG_DATE, catalog.EFFORTS) == (old.APP_VERSION, old.CATALOG_DATE, old.EFFORTS)
