"""Pre-run guards shared by the CLI and the web workbench (one code path, so they cannot drift).

`check_pii` is the personal-data gate. `guard_run` adds the cost guards for a set of run specs: priced model
for a cap, batch estimate and maximum-possible against the cap (with explicit confirmation), a
duplicate-submit check across every run and temperature, and the run lock. Nothing here submits or sends.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from llmcoder.batch import BatchPendingError, estimate_batch
from llmcoder.prices import PRICES, price_for
from llmcoder.project import save_project
from llmcoder.run import RunLockedError, RunSpec, effective_temperatures, is_run_locked, run_dir


class GuardError(ValueError):
    """A pre-run guard refused. The message says what to do; nothing was sent or written."""


@dataclass
class Preflight:
    priced: bool
    batch: bool
    est_total: float = 0.0
    max_total: float = 0.0
    expected_output_tokens: int = 0
    output_source: str = ""
    max_tokens: int = 0
    rows: int = 0
    runs_count: int = 0
    notes: list[str] = field(default_factory=list)
    split: str = ""
    cap: float | None = None
    over_cap: bool = False  # estimate above the cap: refused
    needs_confirm: bool = False  # maximum possible above the cap: needs --yes / the confirm checkbox
    warning: str = ""

    def lines(self) -> list[str]:
        if not self.priced:
            return []
        extra = ("; " + "; ".join(self.notes)) if self.notes else ""
        out = [f"Estimated cost: ${self.est_total:.4f} (output ~{self.expected_output_tokens} tokens/row from "
               f"{self.output_source}; assumes no cache hits{extra})",
               f"Maximum possible: ${self.max_total:.4f} (every row at max_tokens={self.max_tokens})"]
        return out


def check_cap_priced(model: str, cap: float | None) -> None:
    if cap is not None and price_for(model, prices=PRICES) is None:
        raise GuardError(f"--cap cannot be enforced: no price is known for model {model}.")


def check_pii(project_dir: Path, cfg: dict, accept: bool, *, web: bool = False) -> None:
    pii = cfg["pii"]
    if web and (not pii["scanned"] or (pii["hits"] and not pii["accepted"])):
        raise GuardError("Complete and acknowledge the personal-data scan on the Data screen before "
                         "starting a run.")
    if not pii["scanned"]:
        raise GuardError(f"Personal-data scan not done. Run `cheaptalk-coder pii {project_dir}` first.")
    if accept and not pii["accepted"]:
        pii["accepted"] = True
        save_project(project_dir, cfg)
    if pii["hits"] and not pii["accepted"]:
        raise GuardError(f"The scan found {pii['hits']} possible personal-data hit(s). Review them with "
                         f"`cheaptalk-coder pii {project_dir}`, then pass --accept-pii to send anyway.")


def estimate_specs(specs: list[RunSpec], *, batch: bool, expected_output_tokens: int | None = None,
                   cap: float | None = None) -> Preflight:
    """Estimate cost for `specs` (online or batch pricing). No refusal here."""
    model = specs[0].generation.model
    if price_for(model, prices=PRICES) is None:
        return Preflight(priced=False, batch=batch, runs_count=len(specs), cap=cap,
                         rows=len(specs[0].dataset.rows), notes=[f"No price known for {model}"])
    ests = [estimate_batch(s, expected_output_tokens=expected_output_tokens, batch=batch) for s in specs]
    pf = Preflight(
        priced=True, batch=batch, est_total=sum(e.estimated_usd for e in ests),
        max_total=sum(e.max_usd for e in ests), expected_output_tokens=ests[0].expected_output_tokens,
        output_source=ests[0].output_source, max_tokens=specs[0].generation.max_tokens,
        rows=len(specs[0].dataset.rows), runs_count=len(specs), cap=cap,
        notes=list(dict.fromkeys(n for e in ests for n in e.notes)),
        split=", ".join(f"{s.run_label} ${e.estimated_usd:.4f}" for s, e in zip(specs, ests)))
    if cap is not None:
        pf.over_cap = pf.est_total > cap
        pf.needs_confirm = pf.max_total > cap
        if pf.needs_confirm:
            pf.warning = (f"WARNING: maximum possible {'batch ' if batch else ''}cost is ${pf.max_total:.4f} "
                          f"(exceeds cap ${cap})" + (" and cannot be stopped once submitted." if batch else "."))
    return pf


def _check_no_duplicate_submit(specs: list[RunSpec]) -> None:
    """Refuse before anything is submitted if any run/temperature already has a live batch."""
    for spec in specs:
        bdir = run_dir(spec) / "batches"
        if not bdir.is_dir():
            continue
        metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(bdir.glob("*.json"))]
        for t in effective_temperatures(spec):
            for m in metas:
                if m.get("status") in ("pending", "ended") and (m.get("temperature") == t):
                    raise BatchPendingError(t, m["batch_id"])


def guard_run(project_dir: Path, cfg: dict, specs: list[RunSpec], *, batch: bool, cap: float | None,
              accept_pii: bool = False, yes: bool = False, web: bool = False,
              expected_output_tokens: int | None = None, report=None) -> Preflight:
    """Every pre-run check, in one place. Raises GuardError (or RunLockedError / BatchPendingError).
    `report(preflight)` is called with the estimate before any cost refusal."""
    check_cap_priced(specs[0].generation.model, cap)
    check_pii(project_dir, cfg, accept_pii, web=web)
    if batch:
        _check_no_duplicate_submit(specs)
    else:
        for spec in specs:
            d = run_dir(spec)
            if is_run_locked(d):
                raise RunLockedError(d / "run.lock")
    pf = estimate_specs(specs, batch=batch, expected_output_tokens=expected_output_tokens, cap=cap)
    if report is not None:  # shown before any refusal, so the user sees the numbers they are refused on
        report(pf)
    if batch and pf.priced and cap is not None:
        if pf.over_cap:
            raise GuardError(
                f"The batch estimate ${pf.est_total:.4f} in total ({pf.split}; 50% batch rate, every unfinished "
                f"row at every temperature, all runs) exceeds the cap ${cap}. "
                "Nothing was submitted. Raise the cap or code fewer rows.")
        if pf.needs_confirm and not yes:
            raise GuardError(pf.warning + (" Tick the confirm box to submit anyway." if web
                                            else " Pass --yes to submit anyway."))
    return pf
