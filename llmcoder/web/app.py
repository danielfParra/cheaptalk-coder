"""Localhost FastAPI + Jinja2 + htmx workbench for llmcoder (`cheaptalk-coder serve`)."""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import math
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit
import webbrowser

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import pandas as pd
import yaml

from llmcoder.agreement import agreement_table, disagreements, write_agreement
from llmcoder.batch import submit_batch
from llmcoder.catalog import MODELS
from llmcoder.codebook import Category, Codebook, CodebookError, Example, Rule, codebook_history, load_codebook, write_codebook
from llmcoder.create import (DEFAULT_MAX_INPUT_TOKENS, estimate_creation, input_budget, load_create_prompt,
                             load_instructions, plan_chunks)
from llmcoder.dataflow import data_panel, kept_columns, kept_columns_line, write_setup_summary
from llmcoder.dataset import csv_columns, load_column
from llmcoder.export import paper_layout
from llmcoder.guidance import review_prompt, suggest_effort
from llmcoder.keys import get_key
from llmcoder.paper_results import PAPER_RESULTS, PAPER_RESULTS_DATE, format_paper_results_markdown
from llmcoder.pii import hits_digest, scan as pii_scan
from llmcoder.preflight import GuardError, estimate_specs, guard_run
from llmcoder.prices import PRICES, price_for
from llmcoder.project import (
    apply_pii_actions,
    runs_label_keys,
    sync_label_keys,
    check_prompts_fresh,
    codebook_sha256,
    load_project,
    load_project_dataset,
    load_project_sections,
    load_sendable_dataset,
    save_project,
)
from llmcoder.prompt_versions import (SECTION_FILES, apply_suggestions, current_version, history_versions,
                                      sync_prompt_version,
                                      prompts_path, write_sections)
from llmcoder.prompt import CODE_ORDER, MANUSCRIPT_ORDER, STRATEGY_FOLDERS, assemble_prompt
from llmcoder.providers import sdk_client
from llmcoder.redact import redact
from llmcoder.review import (
    ReviewDecision,
    collect_flagged_rows,
    export_coded_csv,
    export_replication_package,
    save_review,
)
from llmcoder.run import (
    RunSpec,
    acquire_lock,
    check_run_id,
    effective_temperatures,
    load_spec,
    run_id as compute_run_id,
    save_spec,
    start_background,
    write_manifest,
)
from llmcoder.subset import (check_exclude_prompt, parse_row_ids_text, reuse_exclude_run, select_subset,
                            subset_args)
from llmcoder.dataset import subset_dataset

_WEB_DIR = Path(__file__).resolve().parent

def _csrf_context(request: Request) -> dict:
    return {"csrf_token": request.app.state.csrf_token}


DISAGREEMENT_PAGE_SIZE = 50
PREVIEW_ROWS = 50
_TEMPLATES = Jinja2Templates(directory=str(_WEB_DIR / "templates"), context_processors=[_csrf_context])
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_STATE_CHANGING = {"POST", "PUT", "DELETE", "PATCH"}

_REPLICATION_CHOICES = [
    ("codebook", "Codebook & history", "codebook.yaml and archived codebook_history/*.yaml files."),
    ("manifests", "Run manifests & usage", "Model versions, parameters, prompts, and token usage JSONs."),
    ("prompts", "Prompts & instructions", "prompts/ sections and instructions/ files."),
    ("labels", "Per-run labels (by row_id)", "Coded labels per run (omits message text unless Messages is checked)."),
    ("agreement", "Agreement metrics", "agreement/agreement.csv (generated from selected runs if needed)."),
    ("reviews", "Review decisions", "review.jsonl with researcher accept/override decisions."),
    ("decisions", "Project decisions.md", "Human-readable setup decision log if present."),
    ("messages", "Participant messages", "data/sendable.csv and original_message columns in result CSVs."),
    ("raw_responses", "Raw responses", "raw_responses.jsonl per run: each row's raw model output, status and token counts."),
]


def _list_instruction_files(project_dir: Path) -> list[str]:
    inst_dir = project_dir / "instructions"
    if not inst_dir.is_dir():
        return []
    return sorted(
        p.name for p in inst_dir.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )


def _default_runs(project_dir: Path, avail: list[str]) -> list[str]:
    """The runs a screen selects when none are chosen: those coded with the project's current labels
    (runs from before a codebook rename would mix label sets); all runs when none match."""
    import json as _json
    current = list(load_project(project_dir).get("label_keys") or [])
    same = []
    for rid in avail:
        try:
            keys = _json.loads((project_dir / "runs" / rid / "spec.json").read_text(encoding="utf-8")).get("label_keys")
        except (OSError, ValueError, AttributeError):
            keys = None
        if keys is None or list(keys) == current:
            same.append(rid)
    return same or avail


def _available_run_ids(project_dir: Path, *, require_results: bool = True) -> list[str]:
    runs_dir = project_dir / "runs"
    if not runs_dir.is_dir():
        return []
    out: list[str] = []
    for d in sorted(runs_dir.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        if require_results and not list(d.glob("results_line*_modeuser.csv")):
            continue
        out.append(d.name)
    return out


def _run_table_rows(project_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for rid in _available_run_ids(project_dir, require_results=False):
        rdir = project_dir / "runs" / rid
        label = model = progress_str = cost_str = batches_str = "-"
        if (rdir / "spec.json").exists():
            try:
                sp = json.loads((rdir / "spec.json").read_text(encoding="utf-8"))
                label = f"{sp.get('run_label', '')} / {'batch' if sp.get('batch') else 'online'}"
                model = (sp.get("generation") or {}).get("model", "-")
            except ValueError:
                pass
        elif (rdir / "manifest.json").exists():
            try:
                mf = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
                label = mf.get("mode", "create")
                gens = mf.get("generations") or []
                if gens:
                    model = gens[0].get("model", "-")
            except ValueError:
                pass
        if (rdir / "progress.json").exists():
            try:
                pr = json.loads((rdir / "progress.json").read_text(encoding="utf-8"))
                progress_str = f"{pr.get('done', 0)}/{pr.get('total', 0)} (failed {pr.get('failed', 0)})"
                if pr.get("capped"):
                    progress_str += " [capped]"
            except ValueError:
                pass
        if (rdir / "usage.json").exists():
            try:
                us = json.loads((rdir / "usage.json").read_text(encoding="utf-8"))
                cost_str = f"${float(us.get('est_cost_usd', 0.0)):.4f}"
            except ValueError:
                pass
        bdir = rdir / "batches"
        if bdir.is_dir():
            metas = []
            for bp in sorted(bdir.glob("*.json")):
                try:
                    m = json.loads(bp.read_text(encoding="utf-8"))
                    metas.append(f"{m.get('batch_id', '?')} ({m.get('status', '?')})")
                except ValueError:
                    pass
            if metas:
                batches_str = ", ".join(metas)
        rows.append(
            {
                "run_id": rid,
                "label": label,
                "model": model,
                "progress": progress_str,
                "cost": cost_str,
                "batches": batches_str,
            }
        )
    return rows


def _parse_values_list(raw: str) -> list[int | float]:
    vals: list[int | float] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        f = float(s)
        vals.append(int(f) if f.is_integer() else f)
    return vals


def _parse_temps(raw: str) -> list[float]:
    out: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = float(s)
        out.append(int(v) if v.is_integer() else v)
    return out


def _base_ctx(project_dir: Path, title: str, active_tab: str) -> dict:
    return {
        "title": title,
        "active_tab": active_tab,
        "project_name": project_dir.name,
    }


def _hosts_for(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}


def create_app(project_dir: Path, *, port: int = 8765) -> FastAPI:
    """Create the FastAPI application bound to `project_dir`.

    Protection (the server holds API keys and serves research data): only loopback `Host` headers are
    served (blocks DNS rebinding); a state-changing request must carry a loopback Origin/Referer when it
    has one, and the per-session CSRF token (header `X-CSRF-Token` or form field `csrf_token`)."""
    project_dir = Path(project_dir).resolve()
    allowed_hosts = _hosts_for(port)
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    async def csrf_guard(request: Request) -> None:
        if request.method not in _STATE_CHANGING:
            return
        supplied = request.headers.get("x-csrf-token")
        if supplied is None:
            form = await request.form()
            supplied = str(form.get("csrf_token") or "")
        if not hmac.compare_digest(supplied.encode(), request.app.state.csrf_token.encode()):
            raise HTTPException(status_code=403, detail="Missing or invalid CSRF token. Reload the page.")

    app = FastAPI(title="cheaptalk-coder local workbench", dependencies=[Depends(csrf_guard)])
    app.state.csrf_token = secrets.token_urlsafe(32)

    @app.middleware("http")
    async def loopback_only(request: Request, call_next):
        if request.headers.get("host", "").lower() not in allowed_hosts:
            return PlainTextResponse("Forbidden: unexpected Host header.", status_code=403)
        if request.method in _STATE_CHANGING:
            origin = request.headers.get("origin")
            if origin is not None and origin not in allowed_origins:
                return PlainTextResponse("Forbidden: cross-origin request.", status_code=403)
            referer = request.headers.get("referer")
            if referer:
                parts = urlsplit(referer)
                if f"{parts.scheme}://{parts.netloc}" not in allowed_origins:
                    return PlainTextResponse("Forbidden: cross-origin request.", status_code=403)
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=str(_WEB_DIR / "static")), name="static")

    # ---------------------------------------------------------------- Screen 1: Data & PII
    @app.get("/", response_class=HTMLResponse)
    async def screen_data(request: Request):
        cfg = load_project(project_dir)
        ds = load_sendable_dataset(project_dir, cfg)
        ctx = {
            **_base_ctx(project_dir, "Project & Data", "data"),
            "cfg": cfg,
            "total_rows": len(ds.rows),
            "preview_rows": ds.rows[:PREVIEW_ROWS],
            "instruction_files": _list_instruction_files(project_dir),
            "hits": [],
            "notice": "",
        }
        return _TEMPLATES.TemplateResponse(request, "data.html", ctx)

    @app.post("/data/pii-scan", response_class=HTMLResponse)
    async def data_pii_scan(request: Request):
        cfg = load_project(project_dir)
        ds = load_sendable_dataset(project_dir, cfg)
        texts = {r.row_id: str(r.message) if r.game is None else f"{r.message}\n{r.game}" for r in ds.rows}
        hits = pii_scan(texts)
        cfg["pii"] = {**cfg["pii"], "scanned": True, "hits": len(hits), "hits_digest": hits_digest(hits),
                      "accepted": False}
        save_project(project_dir, cfg)
        return _TEMPLATES.TemplateResponse(
            request,
            "_pii_status.html",
            {"cfg": cfg, "hits": hits, "notice": f"Scan complete: {len(hits)} hit(s) found."},
        )

    @app.post("/data/pii-mask", response_class=HTMLResponse)
    async def data_pii_mask(request: Request):
        hits = apply_pii_actions(project_dir, mask=True)
        cfg = load_project(project_dir)
        msg = "Masked personal data in data/sendable.csv only (original CSV unchanged)."
        ctx = {"cfg": cfg, "hits": hits, "notice": msg, "oob": True,
               "preview_rows": load_sendable_dataset(project_dir, cfg).rows[:PREVIEW_ROWS]}
        return _TEMPLATES.TemplateResponse(request, "_pii_masked.html", ctx)

    @app.post("/data/pii-accept", response_class=HTMLResponse)
    async def data_pii_accept(request: Request):
        cfg = load_project(project_dir)
        if not cfg["pii"].get("scanned"):
            return HTMLResponse('<div class="alert alert--danger">Run personal-data scan first.</div>', status_code=400)
        cfg["pii"]["accepted"] = True
        save_project(project_dir, cfg)
        return _TEMPLATES.TemplateResponse(
            request,
            "_pii_status.html",
            {"cfg": cfg, "hits": [], "notice": "Personal-data hits acknowledged; runs unlocked."},
        )

    @app.post("/data/instructions", response_class=HTMLResponse)
    async def data_instructions_add(request: Request):
        form = await request.form()
        raw_name = Path(str(form.get("filename") or "").strip()).name
        content = str(form.get("content") or "").strip()
        if not raw_name or Path(raw_name).suffix.lower() not in {".txt", ".md"}:
            return HTMLResponse(
                '<div class="alert alert--danger">File name must end in .txt or .md.</div>', status_code=400
            )
        if not content:
            return HTMLResponse('<div class="alert alert--danger">Instruction text cannot be empty.</div>', status_code=400)
        inst_dir = project_dir / "instructions"
        inst_dir.mkdir(parents=True, exist_ok=True)
        (inst_dir / raw_name).write_text(content + "\n", encoding="utf-8")
        return HTMLResponse(f'<div class="alert alert--ok">Saved <span class="mono">{raw_name}</span>. Reload to see it in the list.</div>')

    # ---------------------------------------------------------------- Screen 2: Codebook & Creation Plan
    def _prompt_ctx(cfg: dict, cb: Codebook | None) -> dict:
        """Prompt editor (one textarea per known section file) and examples editor rows."""
        pdir = prompts_path(project_dir, cfg)
        sections = []
        if pdir.is_dir():
            by_lower = {p.name.lower(): p for p in pdir.iterdir() if p.is_file()}
            for field, filename in SECTION_FILES.items():
                p = by_lower.get(filename.lower())
                text = p.read_bytes().decode("utf-8").replace("\r\n", "\n") if p else ""
                sections.append({"field": field, "filename": filename, "text": text, "exists": p is not None})
        example_rows = [{"category": c.name, "row_id": e.row_id if e.row_id is not None else "", "text": e.text}
                        for c in (cb.categories if cb else []) for e in c.examples]
        return {"prompt_sections": sections, "has_prompts": pdir.is_dir(),
                "prompt_version": current_version(project_dir, cfg),
                "prompt_history_versions": history_versions(project_dir),
                "example_rows": example_rows,
                "category_names": [c.name for c in cb.categories] if cb else []}

    def _codebook_ctx(project_dir: Path, status_msg: str = "", status_err: bool = False) -> dict:
        cfg = load_project(project_dir)
        cb = load_codebook(project_dir) if (project_dir / "codebook.yaml").exists() else None
        if cb is not None:
            cats = cb.categories
            rules_yaml = (
                yaml.safe_dump(
                    [
                        (
                            {"type": r.type, "child": r.child, "parent": r.parent}
                            if r.type == "requires"
                            else {
                                "type": r.type,
                                "categories": list(r.categories),
                                **({"when": r.when} if r.when is not None else {}),
                            }
                        )
                        for r in cb.rules
                    ],
                    sort_keys=False,
                )
                if cb.rules
                else ""
            )
        else:
            cats = [Category(name=k, definition=f"Coding category for {k}.") for k in cfg["label_keys"]]
            rules_yaml = ""
        csv_cols = csv_columns(Path(cfg["csv_path"]))
        return {
            **_base_ctx(project_dir, "Codebook", "codebook"),
            "codebook": cb,
            "categories": cats,
            "rules_yaml": rules_yaml,
            "csv_cols": csv_cols,
            "history": codebook_history(project_dir),
            **_prompt_ctx(cfg, cb),
            "models": MODELS,
            "strategies": sorted(STRATEGY_FOLDERS),
            "status_msg": status_msg,
            "status_err": status_err,
        }

    @app.get("/codebook", response_class=HTMLResponse)
    async def screen_codebook(request: Request):
        return _TEMPLATES.TemplateResponse(request, "codebook.html", _codebook_ctx(project_dir))

    @app.post("/codebook/save", response_class=HTMLResponse)
    async def codebook_save(request: Request):
        form = await request.form()
        overlap = str(form.get("overlap") or "multi_label")
        created_by = str(form.get("created_by") or "manual")
        names = [str(x).strip() for x in form.getlist("cat_name")]
        defs = [str(x).strip() for x in form.getlist("cat_def")]
        vals_raw = [str(x).strip() for x in form.getlist("cat_values")]
        rules_text = str(form.get("rules_yaml") or "").strip()

        existing_map = {}
        if (project_dir / "codebook.yaml").exists():
            try:
                existing_map = {c.name: c for c in load_codebook(project_dir).categories}
            except CodebookError:
                pass

        try:
            cats: list[Category] = []
            for n, d, vraw in zip(names, defs, vals_raw):
                if not n and not d:
                    continue
                prev = existing_map.get(n)
                vals = _parse_values_list(vraw or "0, 1")
                cats.append(
                    Category(
                        name=n,
                        definition=d,
                        use_when=prev.use_when if prev else "",
                        do_not_use_when=prev.do_not_use_when if prev else "",
                        examples=prev.examples if prev else [],
                        values=vals,
                    )
                )
            rules: list[Rule] = []
            if rules_text:
                loaded_rules = yaml.safe_load(rules_text)
                if not isinstance(loaded_rules, list):
                    raise ValueError("Rules YAML must be a list of rule mappings.")
                for r in loaded_rules:
                    if not isinstance(r, dict):
                        raise ValueError("Each rule must be a mapping.")
                    rules.append(
                        Rule(
                            type=str(r.get("type") or ""),
                            child=r.get("child"),
                            parent=r.get("parent"),
                            categories=list(r.get("categories") or []),
                            when=r.get("when"),
                        )
                    )
            cb = Codebook(categories=cats, overlap=overlap, rules=rules, created_by=created_by)
            write_codebook(project_dir, cb)
            notice = sync_label_keys(project_dir)
            return _TEMPLATES.TemplateResponse(
                request,
                "codebook.html",
                _codebook_ctx(project_dir, f"Saved codebook v{cb.version} ({len(cb.categories)} categories)."
                              + (f" {notice}" if notice else "")),
            )
        except (CodebookError, ValueError, yaml.YAMLError) as exc:
            return _TEMPLATES.TemplateResponse(
                request,
                "codebook.html",
                _codebook_ctx(project_dir, str(exc), status_err=True),
                status_code=400,
            )

    @app.post("/codebook/create-plan", response_class=HTMLResponse)
    async def codebook_create_plan(request: Request):
        form = await request.form()
        cfg = load_project(project_dir)
        ds = load_sendable_dataset(project_dir, cfg)
        try:
            from llmcoder.cli import resolve_generation

            model = str(form.get("model") or "").strip()
            generation = resolve_generation(model, None, None, [], None) if model else None
            max_in_raw = str(form.get("max_input_tokens") or "").strip()
            if max_in_raw:
                max_in = int(max_in_raw)
            elif generation:  # the same budget `create run` uses for this model
                max_in = input_budget(generation.model, generation.max_tokens)
            else:
                max_in = DEFAULT_MAX_INPUT_TOKENS
            group_col = str(form.get("group_col") or "").strip() or None
            group_vals = (
                load_column(Path(cfg["csv_path"]), cfg["message_col"], group_col) if group_col else None
            )
            pdir = project_dir / cfg["prompts_dir"] if cfg.get("prompts_dir") else project_dir / "prompts"
            prompt = load_create_prompt(pdir if pdir.is_dir() else None, instructions=load_instructions(project_dir))
            plan = plan_chunks(ds, prompt, max_input_tokens=max_in, group_values=group_vals)
            est_line = ""
            if generation:  # dollar estimate before any call (creation itself runs from the CLI or the agent)
                est_line = estimate_creation(plan, prompt, generation).line()
            return _TEMPLATES.TemplateResponse(
                request, "_create_plan.html", {"plan": plan, "error": "", "est_line": est_line}
            )
        except (ValueError, KeyError, FileNotFoundError, SystemExit) as exc:
            return _TEMPLATES.TemplateResponse(
                request, "_create_plan.html", {"plan": None, "error": str(exc)[:300]}, status_code=400
            )

    @app.post("/codebook/review-prompt", response_class=HTMLResponse)
    async def codebook_review_prompt(request: Request):
        form = await request.form()
        model = str(form.get("model") or "").strip()
        strategy = str(form.get("strategy") or "zero-shot").strip()
        difficulty = str(form.get("difficulty") or "inductive").strip()
        try:
            cfg = load_project(project_dir)
            sections = load_project_sections(project_dir, cfg)
            order = CODE_ORDER if cfg.get("section_order", "code") == "code" else MANUSCRIPT_ORDER
            prompt_text = assemble_prompt(sections, strategy, order=order)
            cb = load_codebook(project_dir) if (project_dir / "codebook.yaml").exists() else None
            effort_sug = suggest_effort(model, difficulty)
            suggestions = review_prompt(prompt_text, model=model, strategy=strategy, codebook=cb,
                                        sections=sections)
            return _TEMPLATES.TemplateResponse(
                request,
                "_prompt_review.html",
                {"error": "", "effort_sug": effort_sug, "suggestions": suggestions, "strategy": strategy,
                 "model": model, "can_apply": prompts_path(project_dir, cfg).is_dir()},
            )
        except (ValueError, FileNotFoundError) as exc:
            return _TEMPLATES.TemplateResponse(
                request,
                "_prompt_review.html",
                {"error": str(exc), "effort_sug": None, "suggestions": [], "strategy": strategy},
                status_code=400,
            )

    @app.post("/prompts/save", response_class=HTMLResponse)
    async def prompts_save(request: Request):
        form = await request.form()
        texts: dict[str, str] = {}
        for key in form.keys():
            if key in ("csrf_token", "matches_codebook"):
                continue
            field = key[len("section_"):] if key.startswith("section_") else None
            if field not in SECTION_FILES:  # file names never come from the form: known fields only
                return _TEMPLATES.TemplateResponse(
                    request, "codebook.html",
                    _codebook_ctx(project_dir, "Unknown prompt field; nothing was saved.", status_err=True),
                    status_code=400)
            texts[field] = str(form.get(key) or "")
        try:
            before = current_version(project_dir)
            version = write_sections(project_dir, texts, matches_codebook=bool(form.get("matches_codebook")))
        except (ValueError, OSError) as exc:
            return _TEMPLATES.TemplateResponse(
                request, "codebook.html", _codebook_ctx(project_dir, str(exc), status_err=True), status_code=400)
        msg = ("No prompt text changed; nothing was saved." if version == before else
               f"Prompt version {version} saved; the original is in prompts_history/v{version - 1}/.")
        if form.get("matches_codebook"):
            msg += " Marked as matching the current codebook."
        return _TEMPLATES.TemplateResponse(request, "codebook.html", _codebook_ctx(project_dir, msg))

    @app.post("/prompts/apply", response_class=HTMLResponse)
    async def prompts_apply(request: Request):
        form = await request.form()
        model = str(form.get("model") or "").strip()
        strategy = str(form.get("strategy") or "zero-shot").strip()
        accepted = [str(x) for x in form.getlist("accept")]
        try:
            cfg = load_project(project_dir)
            sections = load_project_sections(project_dir, cfg)
            order = CODE_ORDER if cfg.get("section_order", "code") == "code" else MANUSCRIPT_ORDER
            cb = load_codebook(project_dir) if (project_dir / "codebook.yaml").exists() else None
            suggestions = review_prompt(assemble_prompt(sections, strategy, order=order), model=model,
                                        strategy=strategy, codebook=cb, sections=sections)
            version = apply_suggestions(project_dir, suggestions, accepted)
        except (ValueError, OSError) as exc:  # FileNotFoundError and a file locked by sync are OSError
            return HTMLResponse(f'<div class="alert alert--danger">{html.escape(redact(str(exc) or type(exc).__name__))}</div>',
                                status_code=400)
        if not accepted:
            return HTMLResponse('<div class="alert alert--ok">Nothing accepted; the prompt is unchanged.</div>')
        return HTMLResponse(f'<div class="alert alert--ok">Prompt version {version} saved; the original is in '
                            f'prompts_history/v{version - 1}/. Reload to see the edited files.</div>')

    @app.post("/codebook/examples", response_class=HTMLResponse)
    async def codebook_examples(request: Request):
        form = await request.form()
        cats, ids, texts = (form.getlist(k) for k in ("ex_category", "ex_row_id", "ex_text"))

        def fail(msg: str):
            return _TEMPLATES.TemplateResponse(
                request, "codebook.html", _codebook_ctx(project_dir, msg, status_err=True), status_code=400)

        if not (project_dir / "codebook.yaml").exists():
            return fail("There is no codebook.yaml to attach examples to; save a codebook first.")
        if not (len(cats) == len(ids) == len(texts)):
            return fail("Each example needs a category, a row id and an excerpt.")
        try:
            cb = load_codebook(project_dir)
            ds = load_sendable_dataset(project_dir, load_project(project_dir))
        except (CodebookError, ValueError, FileNotFoundError) as exc:
            return fail(str(exc))
        sent = {r.row_id: str(r.message) for r in ds.rows}  # exactly what the model would receive
        names = {c.name for c in cb.categories}
        per_cat: dict[str, list[Example]] = {c.name: [] for c in cb.categories}
        for cat, rid_raw, text in zip(cats, ids, texts):
            cat, rid_raw, text = str(cat).strip(), str(rid_raw).strip(), str(text).strip()
            if not (cat or rid_raw or text):
                continue  # an empty row
            if cat not in names:
                return fail(f"Unknown category {cat!r}.")
            if not rid_raw:  # a text-only example (no row link) has nothing to check against
                if not text:
                    return fail("An example needs an excerpt.")
                kinds = sorted({h.kind for h in pii_scan({0: text})})  # same scanner as the run gate
                if kinds:  # name the kind of hit, never the matched text
                    names = {"email": "an email address", "id_number": "an ID-like number",
                             "phone": "a phone number"}
                    return fail(f"This example contains what looks like {' and '.join(names[k] for k in kinds)}; "
                                "remove it or link the example to a row.")
                per_cat[cat].append(Example(text=text))
                continue
            try:
                rid = int(rid_raw)
            except ValueError:
                return fail(f"Row id {rid_raw!r} is not a whole number.")
            if rid not in sent:
                return fail(f"Row {rid} is not in the data that would be sent (it may be excluded or not exist).")
            if not text or text not in sent[rid]:
                return fail(f"The excerpt {text!r} is not part of row {rid}'s message as it would be sent.")
            per_cat[cat].append(Example(text=text, row_id=rid))
        for c in cb.categories:
            c.examples = per_cat[c.name]
        try:
            write_codebook(project_dir, cb)
        except (CodebookError, ValueError) as exc:
            return fail(str(exc))
        return _TEMPLATES.TemplateResponse(
            request, "codebook.html",
            _codebook_ctx(project_dir, f"Saved codebook v{cb.version} with the edited examples."))

    # ---------------------------------------------------------------- Screen 3: Run Setup & Live Progress
    def _opt_int(form, name: str, label: str, minimum: int | None = 1) -> int | None:
        raw = str(form.get(name) or "").strip()
        if not raw:
            return None
        try:
            val = int(raw)
        except ValueError:
            raise ValueError(f"{label} must be a whole number (got {raw[:20]!r}).") from None
        if minimum is not None and val < minimum:
            raise ValueError(f"{label} must be at least {minimum}.")
        return val

    def _build_run_specs_from_form(form, notices: list[str]) -> tuple[list[RunSpec], bool, int | None, list[str] | None]:
        """Specs, batch flag, expected output tokens, and the subset flags (for the README reproduce command).

        The prompt-version and label notices are added to `notices` as they happen: the change is already saved,
        so they must reach the page even when a later step raises."""
        from llmcoder.cli import resolve_generation

        if notice := sync_prompt_version(project_dir):  # a hand edit after a billed run becomes a new version
            notices.append(notice)
        if notice := sync_label_keys(project_dir):  # a codebook written since init may have new categories
            notices.append(notice)
        cfg = load_project(project_dir)
        ds = load_sendable_dataset(project_dir, cfg)
        check_prompts_fresh(project_dir, cfg, use_existing=bool(form.get("use_existing_prompts")))
        sections = load_project_sections(project_dir, cfg)
        cb_sha = codebook_sha256(project_dir)
        prompt_version = current_version(project_dir, cfg)
        model = str(form.get("model") or "").strip()
        strategy = str(form.get("strategy") or "zero-shot").strip()
        effort = str(form.get("effort") or "").strip() or None
        thinking = str(form.get("thinking") or "").strip() or None
        temps = _parse_temps(str(form.get("temps") or ""))
        runs_count = int(str(form.get("runs_count") or "1").strip())
        if runs_count < 1:
            raise ValueError("Repeated runs must be at least 1.")
        max_tokens = _opt_int(form, "max_tokens", "Output token limit")
        expected_out = _opt_int(form, "expected_output_tokens", "Expected output tokens")
        cap_raw = str(form.get("cap_usd") or "").strip()
        cap = float(cap_raw) if cap_raw else None
        if cap is not None and price_for(model, prices=PRICES) is None:
            raise ValueError(f"Cannot enforce cost cap: no price known for model {model}.")

        generation = resolve_generation(model, effort, thinking, temps, max_tokens)
        batch = bool(form.get("batch"))
        structured = bool(form.get("structured"))
        # the same subset path as the CLI (subset.select_subset), over the sendable rows
        mode = str(form.get("subset_mode") or ("sample" if str(form.get("sample_n") or "").strip() else "none"))
        sample = _opt_int(form, "sample_n", "Sample size") if mode == "sample" else None
        seed = _opt_int(form, "seed", "Seed", None) if mode == "sample" else None
        seed = 42 if seed is None else seed
        stratify = (str(form.get("stratify_col") or "").strip() or None) if mode == "sample" else None
        strat_len = bool(form.get("stratify_length")) and mode == "sample"
        exclude_run = (str(form.get("exclude_run") or "").strip() or None) if mode == "exclude" else None
        if mode == "none" and (str(form.get("sample_n") or "").strip() or str(form.get("rows_text") or "").strip()):
            raise ValueError("A sample size or row list is filled in, but the subset is set to All rows. "
                             "Pick the subset mode (sample or only these row_ids), or clear the field.")
        if mode == "sample" and sample is None:
            raise ValueError("Enter the sample size, or choose another row subset.")
        if mode == "exclude" and exclude_run is None:
            raise ValueError("Choose the run to exclude.")
        rows_ids = None
        if mode == "rows":
            rows_ids = parse_row_ids_text(str(form.get("rows_text") or ""), "the row list")
        if stratify and stratify not in csv_columns(Path(cfg["csv_path"])):
            raise ValueError(f"Column {stratify!r} is not in the data.")
        if exclude_run:  # the rest of a pilot must be coded with the pilot's prompt text
            check_exclude_prompt(project_dir, exclude_run, sections, strategy,
                                 cfg.get("section_order", "code"), prompt_version)
        row_ids, base_row_ids, _ = select_subset(
            project_dir, cfg, ds, row_ids=rows_ids, sample=sample, seed=seed, stratify=stratify,
            stratify_length=strat_len, exclude_run=exclude_run)
        if row_ids is not None:
            ds = subset_dataset(ds, row_ids)
        rows_rel = None
        if mode == "rows":  # keyed by the sorted ids, so each distinct list keeps its own file
            rows_rel = f"subsets/rows-{hashlib.sha256(chr(10).join(map(str, rows_ids)).encode()).hexdigest()[:12]}.txt"
        sub_args = subset_args(rows=rows_rel,
                               sample=sample if mode == "sample" else None, seed=seed,
                               stratify=stratify, stratify_length=strat_len, exclude_run=exclude_run)

        eff_temps = temps or [None]
        section_order = cfg.get("section_order", "code")
        specs = []
        for i in range(1, runs_count + 1):
            if exclude_run:  # the CLI's guard: reuse the frozen run, or refuse a second paid one
                ex_dir = reuse_exclude_run(
                    project_dir, exclude_run, row_ids, generation=generation, strategy=strategy,
                    structured=structured, section_order=section_order, batch=batch, temps=eff_temps,
                    run_label=f"run-{i}", source_sha256=ds.source_sha256, base_row_ids=base_row_ids,
                    codebook_sha=cb_sha, sections=sections, current_version=prompt_version)
                if ex_dir is not None:
                    reused = load_spec(ex_dir / "spec.json")
                    reused.cost_cap_usd = cap
                    specs.append(reused)
                    continue
            specs.append(RunSpec(
                project_dir=project_dir,
                dataset=ds,
                sections=sections,
                strategy=strategy,
                label_keys=cfg["label_keys"],
                generation=generation,
                temperatures=eff_temps,
                run_label=f"run-{i}",
                batch=batch,
                structured=structured,
                cost_cap_usd=cap,
                label_aliases=cfg.get("label_aliases"),
                section_order=section_order,
                row_ids=row_ids,
                excluded_run=exclude_run,
                base_row_ids=base_row_ids,
                codebook_sha256=cb_sha,
                prompt_version=prompt_version,
            ))
        return specs, batch, expected_out, sub_args

    @app.get("/runs", response_class=HTMLResponse)
    async def screen_runs(request: Request):
        cfg = load_project(project_dir)
        ds = load_sendable_dataset(project_dir, cfg)  # what would be sent, not the original row count
        pii = cfg["pii"]
        pii_ok = bool(pii.get("scanned")) and not (pii.get("hits") and not pii.get("accepted"))
        ctx = {
            **_base_ctx(project_dir, "Runs", "runs"),
            "cfg": cfg,
            "total_rows": len(ds.rows),
            "pii_ok": pii_ok,
            "models": MODELS,
            "strategies": sorted(STRATEGY_FOLDERS),
            "runs": _run_table_rows(project_dir),
            "panel": data_panel(project_dir, [], batch=False),
            "kept_line": kept_columns_line(kept_columns(project_dir)),
            "columns": csv_columns(Path(cfg["csv_path"])),
            "exclude_choices": _available_run_ids(project_dir, require_results=False),
            "paper_results": PAPER_RESULTS,
            "paper_results_date": PAPER_RESULTS_DATE,
            "paper_results_note": format_paper_results_markdown(),
        }
        return _TEMPLATES.TemplateResponse(request, "runs.html", ctx)

    @app.get("/runs/fragment", response_class=HTMLResponse)
    async def runs_fragment(request: Request):
        return _TEMPLATES.TemplateResponse(request, "_runs_table.html", {"runs": _run_table_rows(project_dir)})

    def _estimate_ctx(pf, specs) -> dict:
        return {
            "estimated_usd": pf.est_total,
            "max_usd": pf.max_total,
            "rows": pf.rows,
            "runs_count": pf.runs_count,
            "batch": pf.batch,
            "notes": pf.notes,
            "cap": pf.cap,
            "needs_confirm": pf.needs_confirm,
            "over_cap": pf.over_cap,
            "priced": pf.priced,
        }

    @app.post("/runs/estimate", response_class=HTMLResponse)
    async def runs_estimate(request: Request):
        form = await request.form()
        notices: list[str] = []
        try:
            specs, batch, expected_out, _ = _build_run_specs_from_form(form, notices)
            pf = estimate_specs(specs, batch=batch, cap=specs[0].cost_cap_usd, expected_output_tokens=expected_out)
            return _TEMPLATES.TemplateResponse(
                request, "_estimate.html", {"est": _estimate_ctx(pf, specs), "started_msg": "", "error": "",
                 "notices": notices, "panel": data_panel(project_dir, specs, batch=batch)}
            )
        except (SystemExit, ValueError, FileNotFoundError, KeyError) as exc:
            return _TEMPLATES.TemplateResponse(
                request, "_estimate.html", {"est": None, "started_msg": "", "error": str(exc)[:300], "notices": notices},
                status_code=400
            )

    @app.post("/runs/start", response_class=HTMLResponse)
    async def runs_start(request: Request):
        form = await request.form()
        key = None
        notices: list[str] = []
        try:
            cfg = load_project(project_dir)
            specs, batch, expected_out, sub_args = _build_run_specs_from_form(form, notices)
            # the same guards as `cheaptalk-coder run`: PII gate, cap, estimate vs cap, maximum + confirm,
            # duplicate-submit and run lock. Nothing is written or sent before they pass.
            guard_run(project_dir, cfg, specs, batch=batch, cap=specs[0].cost_cap_usd,
                      yes=bool(form.get("confirm")), web=True, expected_output_tokens=expected_out)
            panel = data_panel(project_dir, specs, batch=batch)
            if specs[0].base_row_ids is not None:  # a pasted row list: save it so the reproduce command can read it
                rows_file = project_dir / next(a for a in sub_args if a.startswith("subsets/"))
                rows_file.parent.mkdir(exist_ok=True)
                tmp = rows_file.with_name(rows_file.name + ".tmp")
                tmp.write_text("\n".join(str(i) for i in specs[0].base_row_ids) + "\n", encoding="utf-8")
                os.replace(tmp, rows_file)
            provider = specs[0].generation.spec.provider
            key = get_key(provider)
            for spec in specs:
                rdir = project_dir / "runs" / compute_run_id(spec)
                with acquire_lock(rdir):  # never overwrite the spec of a live worker
                    save_spec(spec, rdir / "spec.json")
                    write_manifest(spec, rdir)
            write_setup_summary(project_dir, specs, batch=batch, cap=specs[0].cost_cap_usd,
                                subset_args=sub_args, use_existing_prompts=bool(form.get("use_existing_prompts")))
            started: list[str] = []
            client = sdk_client(provider, key) if batch else None
            for spec in specs:
                rid = compute_run_id(spec)
                rdir = project_dir / "runs" / rid
                if batch:
                    for t in effective_temperatures(spec):
                        bid = submit_batch(spec, t, client)
                        started.append(f"{rid} (batch {bid})")
                else:
                    pid = start_background(rdir / "spec.json", env={**os.environ, f"LLMCODER_KEY_{provider.upper()}": key})
                    started.append(f"{rid} (PID {pid})")
            return _TEMPLATES.TemplateResponse(
                request,
                "_estimate.html",
                {"est": None, "started_msg": "Started: " + ", ".join(started), "error": "", "notices": notices,
                 "panel": panel},
            )
        except (Exception, SystemExit) as exc:  # shown to the user: never raw (an SDK error may echo a key or request)
            return _TEMPLATES.TemplateResponse(
                request, "_estimate.html",
                {"est": None, "started_msg": "", "error": redact(str(exc) or type(exc).__name__, key)[:300],
                 "notices": notices},
                status_code=400,
            )

    # ---------------------------------------------------------------- Screen 4: Agreement
    def _agreement_context(project_dir: Path, selected_runs: list[str], saved_path: str = "", page: int = 1):
        cfg = load_project(project_dir)
        avail = _available_run_ids(project_dir)
        chosen = [r for r in selected_runs if r in avail] if selected_runs else _default_runs(project_dir, avail)
        files: dict[str, Path] = {}
        for rid in chosen:
            for p in sorted((project_dir / "runs" / rid).glob("results_line*_modeuser.csv")):
                files[f"{rid}/{p.name}"] = p
        table_rows: list[dict] = []
        dis_rows: list[dict] = []
        dis_total = dis_pages = 0
        dis_raters: list[str] = []
        err = ""
        label_keys: list[str] = []
        if len(files) >= 2:
            try:
                label_keys = runs_label_keys(project_dir, chosen, cfg)
            except ValueError as exc:
                err = str(exc)
        if len(files) >= 2 and not err:
            df = agreement_table(files, label_keys)
            msgs = {r.row_id: r.message for r in load_sendable_dataset(project_dir, cfg).rows}
            dis = disagreements(files, label_keys, msgs)
            dis_total = len(dis)
            dis_pages = max(1, math.ceil(dis_total / DISAGREEMENT_PAGE_SIZE))
            page = min(max(page, 1), dis_pages)
            raters = [c for c in dis.columns if c not in ("row_id", "category", "message")]
            for _, d in dis.iloc[(page - 1) * DISAGREEMENT_PAGE_SIZE: page * DISAGREEMENT_PAGE_SIZE].iterrows():
                dis_rows.append({"row_id": int(d["row_id"]), "category": d["category"], "message": d["message"],
                                 "ratings": [("-" if pd.isna(d[r]) else int(d[r])) for r in raters]})
            dis_raters = raters
            for _, row in df.iterrows():
                def _fmt(v):
                    return "-" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{float(v):.4f}"
                table_rows.append(
                    {
                        "label": row["label"],
                        "n_items": int(row["n_items"]),
                        "alpha": _fmt(row["krippendorff_alpha"]),
                        "percent": _fmt(row["percent_agreement"]),
                        "kappa": _fmt(row["cohen_kappa_mean"]),
                        "note": row["note"] or "",
                    }
                )
        elif chosen and not err:
            err = "Need at least 2 result CSV files (multiple runs, temperatures, or models) to compute agreement."
        return {
            **_base_ctx(project_dir, "Agreement", "agreement"),
            "available_runs": avail,
            "selected_runs": chosen,
            "rater_count": len(files),
            "table_rows": table_rows,
            "dis_rows": dis_rows,
            "dis_raters": dis_raters,
            "dis_total": dis_total,
            "dis_page": page,
            "dis_pages": dis_pages,
            "saved_path": saved_path,
            "error": err,
        }

    @app.get("/agreement", response_class=HTMLResponse)
    async def screen_agreement(request: Request, runs: list[str] = Query(default=[]), page: int = 1):
        return _TEMPLATES.TemplateResponse(request, "agreement.html", _agreement_context(project_dir, runs, page=page))

    @app.post("/agreement/save", response_class=HTMLResponse)
    async def agreement_save(request: Request):
        form = await request.form()
        runs = [str(r) for r in form.getlist("runs")]
        cfg = load_project(project_dir)
        avail = _available_run_ids(project_dir)
        chosen = [r for r in runs if r in avail] or _default_runs(project_dir, avail)
        files: dict[str, Path] = {}
        for rid in chosen:
            for p in sorted((project_dir / "runs" / rid).glob("results_line*_modeuser.csv")):
                files[f"{rid}/{p.name}"] = p
        try:
            label_keys = runs_label_keys(project_dir, chosen, cfg)
        except ValueError:  # the page shows the reason; nothing is saved
            return _TEMPLATES.TemplateResponse(request, "agreement.html", _agreement_context(project_dir, chosen),
                                              status_code=400)
        df = agreement_table(files, label_keys)
        messages = {r.row_id: r.message for r in load_sendable_dataset(project_dir, cfg).rows}  # masked only
        out = write_agreement(df, project_dir / "agreement", files=files,
                              label_keys=label_keys, messages=messages)
        return _TEMPLATES.TemplateResponse(
            request, "agreement.html", _agreement_context(project_dir, chosen, saved_path=str(out))
        )

    # ---------------------------------------------------------------- Screen 5: Flagged Review
    @app.get("/review", response_class=HTMLResponse)
    async def screen_review(request: Request, runs: list[str] = Query(default=[])):
        cfg = load_project(project_dir)
        avail = _available_run_ids(project_dir)
        chosen = [r for r in runs if r in avail] if runs else _default_runs(project_dir, avail)
        try:
            label_keys = runs_label_keys(project_dir, chosen, cfg)
            flagged = collect_flagged_rows(project_dir, chosen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        reviewed_count = sum(1 for item in flagged if item.review is not None)
        ctx = {
            **_base_ctx(project_dir, "Review", "review"),
            "available_runs": avail,
            "selected_runs": chosen,
            "label_keys": label_keys,
            "flagged": flagged,
            "reviewed_count": reviewed_count,
        }
        return _TEMPLATES.TemplateResponse(request, "review.html", ctx)

    @app.post("/review/decide", response_class=HTMLResponse)
    async def review_decide(request: Request):
        form = await request.form()
        cfg = load_project(project_dir)
        row_id = int(str(form.get("row_id") or "-1"))
        action = str(form.get("action") or "accept")
        note = str(form.get("note") or "")
        runs = [str(r) for r in form.getlist("runs")] or _default_runs(project_dir, _available_run_ids(project_dir))
        try:
            label_keys = runs_label_keys(project_dir, runs, cfg)  # the labels the reviewed runs were coded with
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        labels: dict[str, int | float] = {}
        for k in label_keys:
            raw = str(form.get(f"label_{k}") or "0").strip()
            f = float(raw)
            labels[k] = int(f) if f.is_integer() else f
        save_review(project_dir, ReviewDecision(row_id=row_id, action=action, labels=labels, note=note))
        flagged = collect_flagged_rows(project_dir, runs)
        match = next((item for item in flagged if item.row_id == row_id), None)
        if match is None:
            return HTMLResponse(f'<div class="alert alert--ok">Saved decision for row {row_id}.</div>')
        return _TEMPLATES.TemplateResponse(
            request,
            "_review_card.html",
            {"item": match, "label_keys": label_keys, "selected_runs": runs},
        )

    # ---------------------------------------------------------------- Screen 6: Export & Replication
    def _export_ctx(project_dir: Path, status_msg: str = "", status_err: bool = False) -> dict:
        return {
            **_base_ctx(project_dir, "Export", "export"),
            "available_runs": _available_run_ids(project_dir),
            "replication_choices": _REPLICATION_CHOICES,
            "default_results_root": str(project_dir / "exports" / "paper_layout"),
            "status_msg": status_msg,
            "status_err": status_err,
        }

    @app.get("/export", response_class=HTMLResponse)
    async def screen_export(request: Request):
        return _TEMPLATES.TemplateResponse(request, "export.html", _export_ctx(project_dir))

    def _validated_runs(form) -> list[str]:
        """Run ids from the form: each must be a plain id of an existing run (no path traversal)."""
        runs = [str(r) for r in form.getlist("runs")]
        if not runs:
            return _available_run_ids(project_dir)
        for rid in runs:
            check_run_id(project_dir, rid)
        return runs

    @app.post("/export/coded-csv", response_model=None)
    async def export_coded_csv_route(request: Request):
        form = await request.form()
        try:
            runs = _validated_runs(form)
            out = export_coded_csv(project_dir, runs, project_dir / "exports" / "coded_results.csv",
                                   apply_reviews=bool(form.get("apply_reviews")),
                                   excel_safe=bool(form.get("excel_safe")))
        except (ValueError, FileNotFoundError, KeyError) as exc:
            return _TEMPLATES.TemplateResponse(
                request, "export.html", _export_ctx(project_dir, str(exc)[:300], status_err=True), status_code=400)
        return FileResponse(out, media_type="text/csv", filename="coded_results.csv")

    def _checked_results_root(raw: str) -> Path:
        """A directory the user typed (absolute), never inside the project's runs/ or data/."""
        if not raw:
            raise ValueError("Enter the results root folder (an absolute path).")
        root = Path(raw).expanduser()
        if not root.is_absolute():
            raise ValueError("The results root must be an absolute path.")
        root = root.resolve()
        for protected in ("runs", "data"):
            if root.is_relative_to((project_dir / protected).resolve()):
                raise ValueError(f"Refusing to export into the project's {protected}/ folder; "
                                 "choose a folder outside it (the default is under exports/).")
        return root

    @app.post("/export/paper-layout", response_class=HTMLResponse)
    async def export_paper_layout_route(request: Request):
        form = await request.form()
        proj_name = str(form.get("project_name") or project_dir.name).strip()
        paper = bool(form.get("paper"))
        try:
            rdir = check_run_id(project_dir, str(form.get("run_id") or "").strip())
            results_root = _checked_results_root(str(form.get("results_root") or "").strip())
            sp = json.loads((rdir / "spec.json").read_text(encoding="utf-8"))
            provider = MODELS[sp["generation"]["model"]].provider
            files = paper_layout(
                rdir,
                results_root,
                provider,
                proj_name,
                STRATEGY_FOLDERS[sp["strategy"]],
                paper=paper,
                overwrite=bool(form.get("overwrite")),  # same semantics as `cheaptalk-coder export --overwrite`
            )
            return _TEMPLATES.TemplateResponse(
                request,
                "export.html",
                _export_ctx(project_dir, f"Exported {len(files)} file(s) to {results_root}."),
            )
        except (ValueError, FileNotFoundError, KeyError) as exc:
            return _TEMPLATES.TemplateResponse(
                request,
                "export.html",
                _export_ctx(project_dir, str(exc)[:300], status_err=True),
                status_code=400,
            )

    @app.post("/export/replication", response_model=None)
    async def export_replication_route(request: Request):
        form = await request.form()
        items = [str(x) for x in form.getlist("items")]
        try:
            runs = _validated_runs(form)
            out_zip = export_replication_package(
                project_dir, runs, items, project_dir / "exports" / "replication_package.zip"
            )
            return FileResponse(out_zip, media_type="application/zip", filename="replication_package.zip")
        except (ValueError, FileNotFoundError, KeyError) as exc:
            return _TEMPLATES.TemplateResponse(
                request,
                "export.html",
                _export_ctx(project_dir, str(exc)[:300], status_err=True),
                status_code=400,
            )

    return app


def serve(project_dir: Path, *, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Start the local workbench server strictly on a loopback address."""
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"Refusing to bind to non-loopback host {host!r}; local UI is restricted to 127.0.0.1.")
    app = create_app(project_dir, port=port)
    if open_browser:
        shown = f"[{host}]" if ":" in host else host
        url = f"http://{shown}:{port}/"
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
