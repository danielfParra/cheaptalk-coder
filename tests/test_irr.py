"""IRR scripts (ANALYSIS/IRR_analysis) with models that have no temperature.

The scripts are copied into tmp_path and imported from there, with RESULTS/OUT pointing into tmp_path, so
nothing under ANALYSIS is ever written (their import-time `OUT.mkdir` and `main()` write there).
`tests/parity/legacy/*.txt` are the scripts as they were before the change; the new code must give
identical outputs on numeric-temperature data."""
import importlib.util
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import ANALYSIS
from tests.parity import irr_reference

IRR_DIR = Path(ANALYSIS) / "IRR_analysis"
LEGACY = Path(__file__).parent / "parity" / "legacy"
pytestmark = pytest.mark.skipif(not IRR_DIR.exists(), reason="ANALYSIS tree not available")

PAPER = "trust_promises_Ederer_Schneider"
LABELS = ["is_promise", "is_efficiency", "is_ethics"]


def _load(tmp_path, source: Path, tag: str, results: Path):
    dest = tmp_path / "scripts" / tag / "IRR_analysis" / "script.py"
    dest.parent.mkdir(parents=True)
    shutil.copy(source, dest)
    name = f"irr_under_test_{tag}"
    spec = importlib.util.spec_from_file_location(name, dest)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)  # OUT.mkdir runs here, inside tmp_path
    finally:
        sys.modules.pop(name, None)
    module.RESULTS = Path(results)
    module.OUT = tmp_path / "out"
    return module


@pytest.fixture
def scripts(tmp_path):
    results = tmp_path / "Results"
    results.mkdir()
    new_irr = _load(tmp_path, IRR_DIR / "llm_irr.py", "new_irr", results)
    new_inter = _load(tmp_path, IRR_DIR / "llm_inter_irr.py", "new_inter", results)
    old_irr = _load(tmp_path, LEGACY / "llm_irr.py.txt", "old_irr", results)
    old_inter = _load(tmp_path, LEGACY / "llm_inter_irr.py.txt", "old_inter", results)
    return type("S", (), dict(results=results, irr=new_irr, inter=new_inter, old_irr=old_irr,
                              old_inter=old_inter))


def _frame(seed: int, n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({k: rng.integers(0, 2, n) for k in LABELS})
    df["original_message"] = [f"m{i}" for i in range(n)]
    df["row_id"] = range(n)
    return df


def _write(results: Path, llm: str, strategy: str, names: list[str], paper: str = PAPER) -> None:
    folder = results / llm / paper / strategy
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        _frame(zlib.crc32(name.encode()) % 1000 + i).to_csv(folder / name, index=False)


def _same_dfs(a: dict, b: dict) -> None:
    assert list(a) == list(b)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


# ---------------------------------------------------------------- backward compatibility
NUMERIC = ["results_line_temp0_modeuser.csv", "results_line_temp0.5_modeuser.csv", "results_line_temp1_modeuser.csv",
           "results_line_batch_temp0_modeuser.csv", "results_temp1.2_modeuser.csv",
           "results_paper_3_temp0_modeuser_typefewshot.csv", "notes.txt"]  # the last two are not rater files


def test_numeric_only_tree_gives_identical_outputs(scripts):
    s = scripts
    _write(s.results, "claude", "fewshot", NUMERIC)
    _write(s.results, "gpt", "fewshot", NUMERIC[:3])
    _write(s.results, "gemini", "fewshot", NUMERIC[:1])  # a single temperature: no alpha
    for llm in ("claude", "gpt", "gemini"):
        old, new = s.old_irr.load_temp_files(llm, PAPER, "fewshot"), s.irr.load_temp_files(llm, PAPER, "fewshot")
        _same_dfs(old, new)
        _same_dfs(old, irr_reference.load_temp_files(llm, PAPER, "fewshot", s.results))
        pd.testing.assert_frame_equal(s.old_irr.compute_alpha_across_temps(old, LABELS),
                                      s.irr.compute_alpha_across_temps(new, LABELS))
        pd.testing.assert_frame_equal(s.old_irr.compute_alpha_across_temps(old, LABELS),
                                      irr_reference.compute_alpha_across_temps(new, LABELS))
        a, b = s.old_inter.load_representative(llm, PAPER, "fewshot"), s.inter.load_representative(llm, PAPER, "fewshot")
        assert (a is None) == (b is None)
        if a is not None:
            pd.testing.assert_frame_equal(a, b)
    assert list(s.irr.load_temp_files("claude", PAPER, "fewshot")) == ["0", "0.5", "1", "1.2"]
    pd.testing.assert_frame_equal(s.old_irr.run_all(), s.irr.run_all())
    assert s.old_inter.compute_inter_llm_alpha(PAPER, "fewshot", LABELS).equals(
        s.inter.compute_inter_llm_alpha(PAPER, "fewshot", LABELS))


def test_real_results_tree_gives_identical_outputs(scripts):
    """Reads the paper's Results folder (read-only) through both versions of the scripts."""
    real = Path(ANALYSIS) / "Results"
    if not real.exists():
        pytest.skip("no Results folder")
    s = scripts
    guarded = [real, IRR_DIR]
    before = max(p.stat().st_mtime_ns for r in guarded for p in r.rglob("*"))
    s.irr.RESULTS = s.old_irr.RESULTS = s.inter.RESULTS = s.old_inter.RESULTS = real
    checked = with_alpha = 0
    for llm in s.irr.LLMS:
        for paper, labels in s.irr.PAPER_LABELS.items():
            for strategy in s.irr.STRATEGIES:
                old, new = s.old_irr.load_temp_files(llm, paper, strategy), s.irr.load_temp_files(llm, paper, strategy)
                _same_dfs(old, new)
                _same_dfs(old, irr_reference.load_temp_files(llm, paper, strategy, real))
                a_old = s.old_irr.compute_alpha_across_temps(old, labels)
                pd.testing.assert_frame_equal(a_old, s.irr.compute_alpha_across_temps(new, labels))
                a, b = s.old_inter.load_representative(llm, paper, strategy), s.inter.load_representative(llm, paper, strategy)
                assert (a is None) == (b is None)
                if a is not None:
                    pd.testing.assert_frame_equal(a, b)
                checked += 1
                with_alpha += not a_old.empty
    assert checked == 18 and with_alpha >= 1  # the real tree does exercise the alpha path
    pd.testing.assert_frame_equal(s.old_irr.run_all(), s.irr.run_all())
    for paper, labels in s.irr.PAPER_LABELS.items():
        for strategy in s.irr.STRATEGIES:
            old = s.old_inter.compute_inter_llm_alpha(paper, strategy, labels)
            new = s.inter.compute_inter_llm_alpha(paper, strategy, labels)
            assert (old is None) == (new is None)
            if old is not None:
                pd.testing.assert_frame_equal(old, new)
    assert max(p.stat().st_mtime_ns for r in guarded for p in r.rglob("*")) == before  # read-only


# ---------------------------------------------------------------- models without temperature
RUNS = ["results_line_tempdefault_modeuser.csv", "results_line_tempdefault-r2_modeuser.csv",
        "results_line_tempdefault-r3_modeuser.csv"]


def test_repeated_runs_of_a_model_without_temperature_are_the_raters(scripts):
    s = scripts
    _write(s.results, "claude", "fewshot", RUNS)
    for load, alpha in ((s.irr.load_temp_files, s.irr.compute_alpha_across_temps),
                        (lambda *a: irr_reference.load_temp_files(*a, s.results),
                         irr_reference.compute_alpha_across_temps)):
        dfs = load("claude", PAPER, "fewshot")
        assert sorted(dfs) == ["default", "default-r2", "default-r3"]
        out = alpha(dfs, LABELS)
        assert list(out["n_raters"]) == [3, 3, 3] and out["krippendorff_alpha"].notna().all()
    df = s.irr.run_all()
    assert list(df["temps"].unique()) == ["['default', 'default-r2', 'default-r3']"]
    assert (df["n_raters"] == 3).all()
    summary = s.results.parent / "summary.txt"
    s.irr.write_summary(df, summary)
    assert "'default-r2'" in summary.read_text(encoding="utf-8")


def test_a_single_default_file_gives_no_alpha_and_no_crash(scripts):
    s = scripts
    _write(s.results, "claude", "fewshot", RUNS[:1])
    dfs = s.irr.load_temp_files("claude", PAPER, "fewshot")
    assert list(dfs) == ["default"]
    assert s.irr.compute_alpha_across_temps(dfs, LABELS).empty
    assert s.irr.run_all().empty


def test_sort_does_not_crash_and_orders_by_base_then_run(scripts):
    irr = scripts.irr
    toks = ["default-r10", "default", "1", "default-r2", "0.5", "0", "0-r2"]
    assert sorted(toks, key=irr.token_sort_key) == ["0", "0-r2", "0.5", "1", "default", "default-r2", "default-r10"]
    assert sorted(toks, key=irr_reference.token_sort_key) == sorted(toks, key=irr.token_sort_key)


def test_with_two_numeric_temperatures_run_suffixed_files_are_ignored(scripts):
    s = scripts
    _write(s.results, "gpt", "0shot", ["results_line_temp0_modeuser.csv", "results_line_temp1_modeuser.csv",
                                       "results_line_temp0-r2_modeuser.csv", "results_line_temp1-r2_modeuser.csv",
                                       "results_line_tempdefault_modeuser.csv"])
    assert list(s.irr.load_temp_files("gpt", PAPER, "0shot")) == ["0", "1"]


def test_one_numeric_temperature_with_repeats_uses_the_repeats(scripts):
    s = scripts
    _write(s.results, "gpt", "0shot", ["results_line_temp0_modeuser.csv", "results_line_temp0-r2_modeuser.csv"])
    assert sorted(s.irr.load_temp_files("gpt", PAPER, "0shot")) == ["0", "0-r2"]


def test_batch_file_is_preferred_per_token(scripts):
    s = scripts
    _write(s.results, "gpt", "0shot", ["results_line_tempdefault_modeuser.csv",
                                       "results_line_batch_tempdefault_modeuser.csv",
                                       "results_line_tempdefault-r2_modeuser.csv"])
    dfs = s.irr.load_temp_files("gpt", PAPER, "0shot")
    batch = pd.read_csv(s.results / "gpt" / PAPER / "0shot" / "results_line_batch_tempdefault_modeuser.csv")
    assert sorted(dfs) == ["default", "default-r2"]
    assert dfs["default"][LABELS].reset_index(drop=True).equals(batch[LABELS])


# ---------------------------------------------------------------- inter-LLM representative
def test_inter_falls_back_to_tempdefault_and_includes_the_model(scripts):
    s = scripts
    _write(s.results, "claude", "fewshot", ["results_line_temp0_modeuser.csv"])
    _write(s.results, "gpt", "fewshot", ["results_line_tempdefault_modeuser.csv"])
    assert s.inter.load_representative("gpt", PAPER, "fewshot") is not None
    out = s.inter.compute_inter_llm_alpha(PAPER, "fewshot", LABELS)
    assert out is not None and (out["n_raters"] == 2).all() and "gpt" in out["raters"].iloc[0]


def test_inter_prefers_temp0_over_default_and_never_picks_a_run_suffixed_file(scripts):
    s = scripts
    _write(s.results, "claude", "fewshot", ["results_line_tempdefault_modeuser.csv",
                                            "results_line_temp0_modeuser.csv"])
    got = s.inter.load_representative("claude", PAPER, "fewshot")
    want = pd.read_csv(s.results / "claude" / PAPER / "fewshot" / "results_line_temp0_modeuser.csv")
    pd.testing.assert_frame_equal(got, want)
    _write(s.results, "gemini", "fewshot", ["results_line_temp0-r2_modeuser.csv"])
    assert s.inter.load_representative("gemini", PAPER, "fewshot") is None  # a repeat is never the representative
    _write(s.results, "gpt", "fewshot", ["results_line_temp0-r2_modeuser.csv", "results_line_tempdefault_modeuser.csv"])
    got = s.inter.load_representative("gpt", PAPER, "fewshot")
    pd.testing.assert_frame_equal(got, pd.read_csv(s.results / "gpt" / PAPER / "fewshot" / "results_line_tempdefault_modeuser.csv"))
    _write(s.results, "gemini", "0shot", ["results_line_tempdefault-r2_modeuser.csv"])
    assert s.inter.load_representative("gemini", PAPER, "0shot") is None
