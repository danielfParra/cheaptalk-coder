# cheaptalk-coder: notes for coding agents

The package is imported as `llmcoder`. This repo is public, so participant data and API keys stay out of it.

## Tests
- Offline suite: `python -m pytest -m "not live"`, using the interpreter in `.venv`.
- Tests marked `live` call paid provider APIs and run only with `LLMCODER_LIVE=1`. Run them, `check-models` or a real coding run only when the user asks, because they spend the user's credits.
- The parity tests compare results with the paper's analysis code, which is not in this repo. Without that folder (`LLMCODER_ANALYSIS`) they skip, so a green CI run does not show that the paper's results still reproduce. Run the suite on a machine that has the folder before a release.

## Things the code does not make obvious
- Leave `CATALOG_DATE` and `APP_VERSION` in `catalog.py` as they are, even when adding models. They are part of the run fingerprint, so a new value changes every run id and existing runs stop matching. The package version is separate.
- The paper's `metrics_analysis.py` runs `main()` on import and overwrites the paper's result tables. Import it only through `_import_metrics_analysis` in `tests/test_parity.py`, which redirects its output. Treat the whole analysis folder as read-only.
- A release changes the version in both `pyproject.toml` and `.claude-plugin/plugin.json`.
- The site's video link stays on the `v0.1.0` release, where the file is attached. `tests/test_site.py` checks this.
- README links are absolute because PyPI does not resolve relative ones.
