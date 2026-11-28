"""Dated paper validation results table (spec §5.8).

Ships empty until the author's paper publishes validation benchmarks comparing setups
against human coders on the author's data.

Each future entry dict uses keys:
    setup, model, strategy, option, agreement_with_humans, dataset, notes
"""
from __future__ import annotations

PAPER_RESULTS_DATE = "2026-11-26"
PAPER_RESULTS_URL = ""
PAPER_RESULTS: list[dict] = []


def format_paper_results_markdown() -> str:
    """Render `PAPER_RESULTS` as a Markdown table, or a clear empty-state note."""
    if not PAPER_RESULTS:
        return (
            f"Paper validation results table (checked {PAPER_RESULTS_DATE}): "
            "not yet populated; entries will be added when the R&R validation runs complete."
        )
    lines = [
        f"Paper validation results (checked {PAPER_RESULTS_DATE}):",
        "",
        "| Setup | Model | Strategy | Option | Agreement vs. Humans | Dataset | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in PAPER_RESULTS:
        lines.append(
            "| "
            + " | ".join(
                str(row.get(k, "-")).replace("|", "\\|")
                for k in ("setup", "model", "strategy", "option", "agreement_with_humans", "dataset", "notes")
            )
            + " |"
        )
    if PAPER_RESULTS_URL:
        lines.append(f"\nPaper: {PAPER_RESULTS_URL}")
    return "\n".join(lines)
