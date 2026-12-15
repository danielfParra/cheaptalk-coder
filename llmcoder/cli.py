"""`llmcoder` command line: argparse subcommands over the engine modules."""
import argparse
import dataclasses
import getpass
import json
import os
import sys
import textwrap
from datetime import date
from pathlib import Path

from llmcoder import check_models, prices
from llmcoder.agreement import agreement_table, disagreements, write_agreement
from llmcoder.batch import (BatchCollectError, BatchNotReadyError, BatchPendingError, abandon_batch,
                            collect_batch, estimate_batch, submit_batch)
from llmcoder.catalog import MODELS, GenerationConfig
from llmcoder.codebook import (check_result_file, codebook_history, export_categories_csv, load_codebook,
                               load_codebook_file, render_constraints, write_codebook)
from llmcoder.create import (DEFAULT_MAX_INPUT_TOKENS, add_instruction, check_creation_estimate,
                             create_categories, estimate_creation, input_budget, load_create_prompt, load_instructions,
                             plan_chunks, write_chunks)
from llmcoder.dataflow import data_panel, write_setup_summary
from llmcoder.dataset import csv_columns, load_column, subset_dataset
from llmcoder.export import ExportConflictError, paper_layout
from llmcoder.guidance import (DecisionEntry, model_guide_stale_warning, record_decision, review_prompt,
                               suggest_effort)
from llmcoder.keys import KeyMissingError, get_key, set_key
from llmcoder.parse import PAPER_ALIASES, PAPER_LABEL_KEYS
from llmcoder.preflight import check_cap_priced, check_pii, guard_run
from llmcoder.prices import PRICES, cost_notes, price_for, stale_warning
from llmcoder.project import (apply_pii_actions, check_prompts_fresh, codebook_sha256, init_project, load_project, load_project_dataset,
                              load_project_sections, load_sendable_dataset, record_prompts_codebook, save_project,
                              runs_label_keys, scan_project, sync_label_keys)
from llmcoder.prompt import STRATEGY_FOLDERS
from llmcoder.prompt_versions import (apply_suggestions, current_version, prompt_dir_for_version,
                                      sync_prompt_version,
                                      version_codebook_sha)
from llmcoder.providers import FatalError, make_provider, sdk_client
from llmcoder.redact import redact
from llmcoder.run import (RunLockedError, check_run_id, RunSpec, acquire_lock, effective_temperatures, load_spec,
                          run_dir, run_id, run_online, save_spec, start_background, write_manifest)
from llmcoder.subset import (NothingToCode, check_exclude_prompt, load_row_ids_file, reuse_exclude_run,
                            select_subset, subset_args)

PROVIDERS = ("claude", "chatgpt", "gemini")
TEMP_CHOICES = "0, 0.1, 0.5, 1, 1.2"
PAPER1 = "managerial_leadership_Jordi_Cooper"  # Code/ always sends this paper's `game` column
_USER_ERRORS = (ValueError, FileNotFoundError, KeyMissingError, RunLockedError, BatchPendingError,
                BatchNotReadyError, BatchCollectError, ExportConflictError)


# why a retired model cannot simply be run under its old name
RETIRED_NOTES = {"gemini-4-argon": ": Google now answers it with gemini-4-carbon, so the run would not be argon "
                                  "(use gemini-4-carbon)"}


def resolve_generation(model: str, effort: str | None, thinking: str | None,
                       temps: list[float] | None, max_tokens: int | None = None) -> GenerationConfig:
    """Pick effort/thinking so the requested temperatures are allowed where the model can do so."""
    if model not in MODELS:
        raise SystemExit(f"Unknown model: {model}. Known models: {', '.join(MODELS)}")
    spec = MODELS[model]
    if spec.status.startswith("shutdown:"):
        retired = spec.status.split(":", 1)[1]
        if prices.today().isoformat() >= retired:
            note = RETIRED_NOTES.get(model, "")
            raise SystemExit(f"{model} was retired on {retired}{note}. Choose another model.")
    temps = list(temps or [])
    if temps:
        if thinking is None and "disabled" in spec.thinking_modes:
            thinking = "disabled"
        if effort is None and spec.temperature == "none":
            effort = "none"
    effort = spec.default_effort if effort is None else effort
    thinking = (spec.thinking_modes[0] if spec.thinking_modes else "") if thinking is None else thinking
    config = GenerationConfig(model, effort, thinking, spec.default_max_tokens if max_tokens is None else max_tokens)
    if temps and not config.allows_temperature:
        raise SystemExit(f"{model} does not accept --temp with these settings. Vary the reasoning with "
                         "--effort instead, or choose a model that supports temperature.")
    try:
        config.validate()
        for t in temps:
            config.validate(t)
    except ValueError as e:
        if max_tokens is not None and "Output token limit" in str(e):
            raise SystemExit(f"--max-tokens {max_tokens}: {e}")
        raise SystemExit(str(e))
    return config


def _temp(text: str):
    value = float(text)
    return int(value) if value.is_integer() else value


# ---------------------------------------------------------------- commands
def cmd_init(args) -> int:
    cb = None
    if args.labels_from_paper:
        keys, aliases = PAPER_LABEL_KEYS[args.labels_from_paper], PAPER_ALIASES.get(args.labels_from_paper)
    elif args.from_codebook:
        cb = load_codebook_file(Path(args.from_codebook))
        keys, aliases = [c.name for c in cb.categories], None
    else:
        keys, aliases = [k.strip() for k in args.labels.split(",") if k.strip()], None
    game_col = args.game_col
    if args.labels_from_paper == PAPER1 and game_col is None and "game" in csv_columns(Path(args.csv)):
        game_col = "game"  # as Code/ (line 703) does for paper 1
        print("Using column 'game' as the game column, as the paper pipeline does for this paper "
              "(pass --game-col to choose another).")
    path = init_project(Path(args.project_dir), Path(args.csv), args.message_col, game_col,
                        args.keep_col or [], Path(args.prompts) if args.prompts else None, keys, aliases,
                        args.section_order)
    if cb is not None:
        write_codebook(Path(args.project_dir), cb)
        if args.prompts:
            record_prompts_codebook(Path(args.project_dir))  # the prompt files were supplied with this codebook
    print(f"Project created: {path}\nNext: cheaptalk-coder pii {args.project_dir}")
    return 0


def cmd_pii(args) -> int:
    project_dir = Path(args.project_dir)
    if args.mask or args.exclude_row:
        hits = apply_pii_actions(project_dir, mask=args.mask, exclude_rows=args.exclude_row)
    else:
        hits = scan_project(project_dir)
    for h in hits:
        print(f"{h.row_id} {h.kind} {h.match}")
    if hits:
        print(f"{len(hits)} possible personal-data hit(s). Review them, pass --mask to redact sendable.csv, "
              "or pass --accept-pii to `cheaptalk-coder run`.")
    else:
        print("No personal-data hits. You can run `cheaptalk-coder run` now.")
    return 0


def cmd_keys_set(args) -> int:
    value = getpass.getpass(f"API key for {args.provider}: ").strip()
    if not value:
        raise SystemExit("Empty key; nothing saved.")
    set_key(args.provider, value)
    print(f"Key saved for {args.provider}.")
    return 0


def _pii_gate(project_dir: Path, cfg: dict, accept: bool) -> None:
    check_pii(project_dir, cfg, accept)


def _select_subset(args, project_dir: Path, cfg: dict, dataset):
    if args.rows and args.sample is not None:
        raise SystemExit("--rows and --sample cannot be used together.")
    if args.stratify and args.sample is None:
        raise SystemExit("--stratify requires --sample.")
    if args.stratify_length and args.sample is None:
        raise SystemExit("--stratify-length requires --sample.")
    if args.exclude_run and args.sample is not None:
        raise SystemExit("--exclude-run cannot be combined with --sample.")

    try:
        chosen_ids, base_row_ids, n_excluded = select_subset(
            project_dir, cfg, dataset, row_ids=load_row_ids_file(Path(args.rows)) if args.rows else None,
            sample=args.sample, seed=args.seed, stratify=args.stratify,
            stratify_length=args.stratify_length, exclude_run=args.exclude_run)
    except NothingToCode as exc:
        raise SystemExit(str(exc))
    if n_excluded is not None:
        print(f"Excluding {n_excluded} rows already coded in {args.exclude_run}")
    return chosen_ids, base_row_ids


def _rows_arg(rows: str | None, project_dir: Path) -> str | None:
    """The --rows path for the README, which says to run from the project folder: relative to the project when
    the file sits inside it, otherwise absolute."""
    if not rows:
        return None
    p = Path(rows).resolve()
    try:
        return p.relative_to(Path(project_dir).resolve()).as_posix()
    except ValueError:
        return str(p)


def _subset_args(args, project_dir: Path) -> list[str] | None:
    """The row-subset flags as given, for the README's reproduce command (None: all rows or --exclude-run)."""
    return subset_args(rows=_rows_arg(args.rows, project_dir), sample=args.sample, seed=args.seed, stratify=args.stratify,
                       stratify_length=args.stratify_length, exclude_run=args.exclude_run)


def cmd_run(args) -> int:
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")
    if args.expected_output_tokens is not None and args.expected_output_tokens < 1:
        raise SystemExit("--expected-output-tokens must be at least 1.")
    check_cap_priced(args.model, args.cap)  # refuse before anything is written or sent
    if stale := stale_warning():
        print(stale, file=sys.stderr)
    project_dir = Path(args.project_dir).resolve()
    if notice := sync_label_keys(project_dir):  # a codebook written since init may have new categories
        print(notice, file=sys.stderr)
    cfg = load_project(project_dir)
    _pii_gate(project_dir, cfg, args.accept_pii)
    temps = args.temp or []
    generation = resolve_generation(args.model, args.effort, args.thinking, temps, args.max_tokens)
    provider = generation.spec.provider
    key = get_key(provider)
    dataset = load_sendable_dataset(project_dir, cfg, orig=load_project_dataset(cfg))
    chosen_ids, base_row_ids = _select_subset(args, project_dir, cfg, dataset)
    if notice := sync_prompt_version(project_dir):
        print(notice, file=sys.stderr)
        cfg = load_project(project_dir)
    if args.prompt_version is not None:  # an explicit saved version: run it as it was
        vdir = prompt_dir_for_version(project_dir, args.prompt_version)
        cur_cb = codebook_sha256(project_dir)
        if cur_cb and not args.use_existing_prompts and \
                any(p.name.lower() == "classificationtask.txt" for p in vdir.iterdir() if p.is_file()) \
                and version_codebook_sha(project_dir, cfg, args.prompt_version) != cur_cb:
            # used verbatim next to the codebook frozen into the run; judged by the version's own marker,
            # and this path never touches the marker of the current prompts/
            raise SystemExit(
                f"Prompt version {args.prompt_version} is stale: its classificationTask.txt was not confirmed to "
                "match the current codebook.yaml, which this run would freeze. To run it as it is, pass "
                "--use-existing-prompts (a codebook edit always starts a new run id).")
        sections = load_project_sections(project_dir, cfg, prompts_path=vdir)
        prompt_version = args.prompt_version
    else:
        check_prompts_fresh(project_dir, cfg, use_existing=args.use_existing_prompts)
        sections = load_project_sections(project_dir, cfg)
        prompt_version = current_version(project_dir, cfg)
    cb_sha = codebook_sha256(project_dir)
    section_order = cfg.get("section_order", "code")
    if args.exclude_run:  # the rest of a pilot must be coded with the pilot's prompt text
        try:
            check_exclude_prompt(project_dir, args.exclude_run, sections, args.strategy, section_order,
                                 prompt_version)
        except ValueError as exc:
            raise SystemExit(str(exc))
    eff_temps = temps or [None]
    specs: list[RunSpec] = []
    for n in range(1, args.runs + 1):
        label = f"run-{n}"
        if args.exclude_run:
            try:
                ex_dir = reuse_exclude_run(project_dir, args.exclude_run, chosen_ids, generation=generation,
                                           strategy=args.strategy, structured=args.structured,
                                           section_order=section_order, batch=args.batch, temps=eff_temps,
                                           run_label=label, source_sha256=dataset.source_sha256,
                                           base_row_ids=base_row_ids, codebook_sha=cb_sha,
                                           sections=sections, current_version=prompt_version)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if ex_dir is not None:
                reused = load_spec(ex_dir / "spec.json")
                reused.cost_cap_usd = args.cap
                specs.append(reused)
                continue
        run_ds = subset_dataset(dataset, chosen_ids) if chosen_ids is not None else dataset
        specs.append(RunSpec(project_dir=project_dir, dataset=run_ds, sections=sections, strategy=args.strategy,
                             label_keys=cfg["label_keys"], generation=generation, temperatures=eff_temps,
                             run_label=label, batch=args.batch, structured=args.structured,
                             cost_cap_usd=args.cap, label_aliases=cfg.get("label_aliases"),
                             section_order=section_order, row_ids=chosen_ids, excluded_run=args.exclude_run,
                             base_row_ids=base_row_ids, codebook_sha256=cb_sha,
                             prompt_version=prompt_version))
    # the same guards the web workbench uses: PII gate, cap, estimate, duplicate-submit, run lock
    def _show(pf) -> None:
        if args.batch:
            for line in pf.lines():
                print(line)

    pf = guard_run(project_dir, cfg, specs, batch=args.batch, cap=args.cap, accept_pii=args.accept_pii,
              yes=args.yes, expected_output_tokens=args.expected_output_tokens, report=_show)
    if args.batch and pf.needs_confirm:  # only reached with --yes
        print(pf.warning)
    for line in data_panel(project_dir, specs, batch=args.batch):  # after the guards, before any start/submit
        print(line)
    for spec in specs:  # lock check and frozen spec first, so a refused run never leaves a README behind
        directory = run_dir(spec)
        if not args.batch:
            with acquire_lock(directory):  # RunLockedError (names run.lock) if a run is already live
                pass
        save_spec(spec, directory / "spec.json")
    write_setup_summary(project_dir, specs, batch=args.batch, cap=args.cap,
                        subset_args=_subset_args(args, project_dir),
                        use_existing_prompts=bool(args.use_existing_prompts))
    client = sdk_client(provider, key) if args.batch else None
    live = make_provider(provider, key) if args.foreground and not args.batch else None
    for spec in specs:
        directory = run_dir(spec)
        spec_path = directory / "spec.json"
        rid = run_id(spec)
        if args.batch:
            write_manifest(spec, directory)
            for t in effective_temperatures(spec):
                print(f"{rid} {spec.run_label}: batch {submit_batch(spec, t, client)} submitted "
                      f"(temperature {t if t is not None else 'default'}). Later: cheaptalk-coder collect")
        elif live is not None:
            with acquire_lock(directory):
                write_manifest(spec, directory)
                s = run_online(spec, live, directory=directory)
            notes = cost_notes(spec.generation.model, batch=False)
            suffix = f" ({'; '.join(notes)})" if notes else ""
            print(f"{rid} {spec.run_label}: done {s.done}, failed {len(s.failed)}, "
                  f"est. cost ${s.est_cost_usd:.4f}{suffix}")
            if s.capped:
                print(f"{rid} {spec.run_label}: stopped at the cost cap (${spec.cost_cap_usd}); rows left "
                      "uncoded. Run again with a higher --cap to resume.")
        else:
            pid = start_background(spec_path, env={**os.environ, f"LLMCODER_KEY_{provider.upper()}": key})
            print(f"{rid} {spec.run_label}: started in background, PID {pid}. Check: cheaptalk-coder status "
                  f"{args.project_dir}")
    return 0


def _run_dirs(project_dir: Path) -> list[Path]:
    return sorted(p for p in (Path(project_dir) / "runs").glob("*") if p.is_dir())


def _batch_metas(directory: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((directory / "batches").glob("*.json"))]


def cmd_status(args) -> int:
    for d in _run_dirs(Path(args.project_dir)):
        label = ""
        if (d / "spec.json").exists():
            label = json.loads((d / "spec.json").read_text(encoding="utf-8")).get("run_label", "")
        print(f"{d.name} {label}")
        if (d / "progress.json").exists():
            raw = (d / "progress.json").read_text(encoding="utf-8")
            print("  progress:", raw)
            if json.loads(raw).get("capped"):
                print("  stopped at the cost cap; rows left uncoded. Run again with a higher --cap to resume.")
        for m in _batch_metas(d):
            if m.get("status") != "collected":
                print(f"  batch {m['batch_id']} ({m.get('status')}, temperature {m.get('temperature')})")
        err = d / "worker_error.txt"
        progress = d / "progress.json"
        if err.exists() and (not progress.exists() or err.stat().st_mtime > progress.stat().st_mtime):
            print("  worker error:", err.read_text(encoding="utf-8"))  # only if newer than the last progress
    return 0


ABANDON_WARNING = "If the provider still finishes this batch, it will be billed, and its results will not be collected."


def _abandon(args) -> int:
    project_dir = Path(args.project_dir)
    for d in _run_dirs(project_dir):
        for m in _batch_metas(d):
            if m["batch_id"] != args.abandon:
                continue
            if not args.yes:
                raise SystemExit(f"Refusing to abandon batch {args.abandon} without --yes. This marks the batch "
                                 f"as abandoned in {d.name} (its file is kept, the provider is not contacted), "
                                 "so its rows may be submitted again and `collect` skips it. "
                                 f"{ABANDON_WARNING} Add --yes to confirm.")
            abandon_batch(d, args.abandon)
            print(f"{d.name}: batch {args.abandon} marked abandoned.")
            print(ABANDON_WARNING)
            return 0
    raise SystemExit(f"Batch {args.abandon} not found in {project_dir}.")


def cmd_collect(args) -> int:
    if args.abandon:
        return _abandon(args)
    if args.yes:
        raise SystemExit("--yes only confirms --abandon; nothing to confirm here.")
    failures: list[str] = []
    not_ready = 0
    for d in _run_dirs(Path(args.project_dir)):
        for m in _batch_metas(d):
            if m.get("status") in ("collected", "abandoned"):
                continue
            key = None
            try:
                spec = load_spec(d / "spec.json")
                key = get_key(m["provider"])
                client = sdk_client(m["provider"], key)
                s = collect_batch(spec, m["batch_id"], client, directory=d)
            except BatchNotReadyError as e:
                not_ready += 1
                failures.append(f"NOT READY {d.name} batch {m['batch_id']}: {e}")
                continue
            except Exception as e:  # one batch's problem (key, network, collect error) must not stop the rest
                text = redact(f"{type(e).__name__}: {e}", key)[:300]  # redact first: a cut key would no longer match
                failures.append(f"FAILED {d.name} batch {m['batch_id']}: {text}")
                continue
            notes = cost_notes(spec.generation.model, batch=True)
            suffix = f" ({'; '.join(notes)})" if notes else ""
            print(f"{d.name}: collected {m['batch_id']}: done {s.done}, failed {len(s.failed)}, "
                  f"est. cost ${s.est_cost_usd:.4f}{suffix}")
    for line in failures:
        print(line, file=sys.stderr)
    if len(failures) > not_ready:
        return 1  # a real failure
    return 2 if not_ready else 0  # only batches still running


def cmd_agree(args) -> int:
    project_dir = Path(args.project_dir)
    cfg = load_project(project_dir)
    files = {}
    for rid in args.runs:
        found = sorted(check_run_id(project_dir, rid).glob("results_line*_modeuser.csv"))
        if not found:
            raise SystemExit(f"No result files for run {rid}.")
        files.update({f"{rid}/{f.name}": f for f in found})
    try:
        label_keys = runs_label_keys(project_dir, args.runs, cfg)
    except ValueError as exc:
        raise SystemExit(str(exc))
    table = agreement_table(files, label_keys)
    messages = {r.row_id: r.message for r in load_sendable_dataset(project_dir, cfg).rows}  # masked text only
    dis = disagreements(files, label_keys, messages)  # once: written to disagreements.csv and counted
    path = write_agreement(table, project_dir / "agreement", files=files,
                           label_keys=label_keys, messages=messages, dis=dis)
    print(table.to_string(index=False))
    counts = dis["category"].value_counts()
    print("Disagreements per category: " + ", ".join(
        f"{k}: {int(counts.get(k, 0))}" for k in label_keys))
    print(f"Saved: {path}")
    return 0


def cmd_export(args) -> int:
    d = check_run_id(Path(args.project_dir), args.run)
    spec_path = d / "spec.json"
    if not spec_path.exists():
        raise SystemExit(f"Run {args.run} not found in {args.project_dir}.")
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    provider = MODELS[data["generation"]["model"]].provider
    files = paper_layout(d, Path(args.paper_layout), provider, args.project_name,
                         STRATEGY_FOLDERS[data["strategy"]], include_errors=not args.no_errors, paper=args.paper,
                         overwrite=args.overwrite)
    for f in files:
        print(f)
    return 0


def cmd_check_models(args) -> int:
    names = args.model or list(MODELS)
    report = []
    for name in names:
        if name not in MODELS:
            raise SystemExit(f"Unknown model: {name}")
        try:
            key = get_key(MODELS[name].provider)
        except KeyMissingError as e:
            if args.model:
                raise SystemExit(str(e))
            continue  # no key for this provider: skip it when checking everything
        report.append(check_models.probe_model(name, key))
    for r in report:
        rejected = "; ".join(f"{k}: {v}" for k, v in r["rejected"].items())
        print(f"{r['model']:<28} accepted: {', '.join(r['accepted']) or '-':<24} rejected: {rejected or '-'}")
    out = Path(f"check_models_{date.today().isoformat()}.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {out}")
    return 0


def cmd_codebook_write(args) -> int:
    cb = load_codebook_file(Path(args.from_file))
    out = write_codebook(Path(args.project_dir).resolve(), cb)
    if args.export_csv:
        export_categories_csv(cb, Path(args.export_csv))
    print(f"Saved codebook v{cb.version} to {out} ({len(cb.categories)} categories, {len(cb.rules)} rules)")
    if notice := sync_label_keys(Path(args.project_dir).resolve()):
        print(notice)
    return 0


def cmd_codebook_validate(args) -> int:
    cb = load_codebook_file(Path(args.file))
    print(f"Valid codebook: v{cb.version}, {len(cb.categories)} categories, {len(cb.rules)} rules")
    return 0


def cmd_codebook_show(args) -> int:
    cb = load_codebook(Path(args.project_dir).resolve())
    print(f"Codebook v{cb.version} (overlap={cb.overlap}, created_by={cb.created_by})")
    for c in cb.categories:
        vals = ", ".join(str(v) for v in c.values)
        print(f"  - {c.name} [{vals}]: {c.definition}")
    if cb.rules:
        print("Rules:")
        print(render_constraints(cb))
    return 0


def cmd_codebook_history(args) -> int:
    hist = codebook_history(Path(args.project_dir).resolve())
    if not hist:
        print("No archived codebook versions.")
        return 0
    for p in hist:
        print(p)
    return 0


def cmd_codebook_check(args) -> int:
    project_dir = Path(args.project_dir).resolve()
    cb = load_codebook(project_dir)
    rdir = project_dir / "runs" / args.run
    if not rdir.is_dir():
        raise SystemExit(f"Run {args.run} not found in {project_dir}.")
    files = sorted(rdir.glob("results_line*_modeuser.csv"))
    if not files:
        raise SystemExit(f"No result files found in {rdir}.")
    total_rows = 0
    for f in files:
        findings = check_result_file(cb, f)
        total_rows += len(findings)
        print(f"{f.name}: {len(findings)} row(s) with rule violations")
        shown = 0
        for rid, vs in findings:
            for v in vs:
                if shown >= 20:
                    break
                print(f"  row {rid} [{v.rule}]: {v.message}")
                shown += 1
            if shown >= 20:
                break
    return 1 if total_rows else 0


def cmd_instructions_add(args) -> int:
    out = add_instruction(Path(args.project_dir).resolve(), Path(args.file))
    print(f"Saved instruction file: {out}")
    return 0


def _creation_context(project_dir: Path, group_col: str | None, cfg: dict | None = None):
    cfg = cfg if cfg is not None else load_project(project_dir)
    dataset = load_sendable_dataset(project_dir, cfg)
    instructions = load_instructions(project_dir)
    prompts_dir = project_dir / (cfg.get("prompts_dir") or "prompts")  # init without --prompts stores None
    prompt = load_create_prompt(prompts_dir if prompts_dir.is_dir() else None, instructions=instructions)
    group_values = (
        load_column(Path(cfg["csv_path"]), cfg["message_col"], group_col) if group_col else None
    )
    return cfg, dataset, prompt, group_values


def cmd_create_plan(args) -> int:
    project_dir = Path(args.project_dir).resolve()
    _, dataset, prompt, group_values = _creation_context(project_dir, args.group_col)
    generation = resolve_generation(args.model, None, None, [], None) if args.model else None
    budget = args.max_input_tokens
    if budget is None:
        budget = input_budget(generation.model, generation.max_tokens) if generation else DEFAULT_MAX_INPUT_TOKENS
    plan = plan_chunks(dataset, prompt, max_input_tokens=budget, group_values=group_values)
    mode = "single-pass" if plan.single_pass else f"chunked ({len(plan.chunks)} chunks + 1 merge pass)"
    print(
        f"Creation plan: {plan.total_rows} rows, prompt ~{plan.est_prompt_tokens} tokens, "
        f"messages ~{plan.est_messages_tokens} tokens, max_input_tokens={plan.max_input_tokens} -> {mode}"
    )
    for ch in plan.chunks:
        ginfo = f", {len(ch.group_keys)} group(s)" if ch.group_keys else ""
        print(f"  chunk {ch.index + 1}: {len(ch.row_ids)} rows{ginfo}, ~{ch.est_tokens} tokens")
    if generation:
        print(estimate_creation(plan, prompt, generation).line())
    if args.write_chunks:
        out_dir = Path(args.write_chunks).resolve()
        paths = write_chunks(plan, prompt, out_dir)
        print(f"Wrote {len(paths)} files to {out_dir}")
    return 0


def cmd_create_run(args) -> int:
    if args.cap is not None and price_for(args.model, prices=PRICES) is None:
        raise SystemExit(f"--cap cannot be enforced: no price is known for model {args.model}.")
    if stale := stale_warning():
        print(stale, file=sys.stderr)
    project_dir = Path(args.project_dir).resolve()
    cfg = load_project(project_dir)
    _pii_gate(project_dir, cfg, args.accept_pii)  # before anything is read for sending (group values too)
    cfg, dataset, prompt, group_values = _creation_context(project_dir, args.group_col, cfg)
    temps = args.temp or []
    generation = resolve_generation(args.model, args.effort, args.thinking, temps, args.max_tokens)
    budget = args.max_input_tokens
    if budget is None:
        budget = input_budget(generation.model, generation.max_tokens)
    plan = plan_chunks(dataset, prompt, max_input_tokens=budget, group_values=group_values)
    est = estimate_creation(plan, prompt, generation, n_temps=len(temps) if temps else 1)
    print(est.line())  # shown before any call, and before the key is even read
    check_creation_estimate(est, args.cap, args.yes)
    provider_name = generation.spec.provider
    key = get_key(provider_name)
    live = make_provider(provider_name, key)
    try:
        res = create_categories(
            project_dir,
            dataset,
            prompt,
            generation,
            live,
            temperatures=temps or None,
            max_input_tokens=budget,
            group_values=group_values,
            group_col=args.group_col,
            overlap=args.overlap,
            cost_cap_usd=args.cap,
        )
    except FatalError as e:
        raise SystemExit(str(e))
    mode = "single-pass" if res.single_pass else f"{res.n_chunks} chunks + merge"
    notes = cost_notes(generation.model, batch=False)
    suffix = f" ({'; '.join(notes)})" if notes else ""
    csv_list = ", ".join(str(p) for p in res.csv_paths)
    print(
        f"{res.run_id} ({mode}): {len(res.codebook.categories)} categories -> "
        f"codebook v{res.codebook.version} at {res.codebook_path}; "
        f"CSV: {csv_list}; est. cost ${res.est_cost_usd:.4f}{suffix}"
    )
    return 0


def cmd_serve(args) -> int:
    from llmcoder.web import serve

    serve(Path(args.project_dir).resolve(), host="127.0.0.1", port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_review_prompt(args) -> int:
    if stale := model_guide_stale_warning():
        print(stale, file=sys.stderr)
    project_dir = Path(args.project_dir).resolve()
    cfg = load_project(project_dir)
    sections = load_project_sections(project_dir, cfg)
    from llmcoder.prompt import CODE_ORDER, MANUSCRIPT_ORDER, assemble_prompt

    order = CODE_ORDER if cfg.get("section_order", "code") == "code" else MANUSCRIPT_ORDER
    prompt_text = assemble_prompt(sections, args.strategy, order=order)
    cb = load_codebook(project_dir) if (project_dir / "codebook.yaml").exists() else None
    suggestions = review_prompt(prompt_text, model=args.model, strategy=args.strategy, codebook=cb,
                                sections=sections)
    accepted = list(getattr(args, "apply", None) or [])
    if accepted:
        version = apply_suggestions(project_dir, suggestions, accepted)
        print(f"Prompt version {version} saved; the original is in prompts_history/v{version - 1}/")
        return 0
    if not suggestions:
        print(f"No prompt issues detected for {args.model} ({args.strategy}).")
        return 0
    for s in suggestions:
        print(f"[{s.severity}] {s.rule_id}: {s.message}\n  -> {s.suggestion}")
        if s.before is not None and s.after is not None:
            print(f"  before ({s.section}):\n{textwrap.indent(s.before, '    | ')}\n"
                  f"  after:\n{textwrap.indent(s.after, '    | ')}\n"
                  f"  apply with: cheaptalk-coder prompt review {args.project_dir} --model {args.model} "
                  f"--apply {s.rule_id}")
    return 0


def cmd_suggest_effort(args) -> int:
    if stale := model_guide_stale_warning():
        print(stale, file=sys.stderr)
    sug = suggest_effort(args.model, args.difficulty, high_stakes=args.high_stakes)
    print(f"Model: {sug.model} ({sug.provider})")
    print(f"Suggested effort: {sug.effort or 'default'}{f', thinking: {sug.thinking}' if sug.thinking else ''}")
    if sug.pilot_levels:
        print(f"Pilot levels: {', '.join(sug.pilot_levels)}")
    print(f"Reason: {sug.reason}")
    return 0


def cmd_decide(args) -> int:
    out = record_decision(
        Path(args.project_dir).resolve(),
        DecisionEntry(question=args.question, answer=args.answer, setting=args.setting, source=args.source or ""),
    )
    print(f"Recorded decision in {out}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cheaptalk-coder")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create a project from a CSV and a prompt folder")
    s.add_argument("project_dir")
    s.add_argument("--csv", required=True)
    s.add_argument("--message-col", required=True)
    s.add_argument("--game-col")
    s.add_argument("--keep-col", action="append")
    s.add_argument("--prompts")
    s.add_argument("--section-order", choices=("code", "manuscript"), default="code")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--labels-from-paper", choices=sorted(PAPER_LABEL_KEYS))
    g.add_argument("--labels", help="comma-separated label keys")
    g.add_argument("--from-codebook", metavar="FILE", help="initialize labels and codebook.yaml from a YAML file")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("pii", help="scan or redact the texts that would be sent for personal data")
    s.add_argument("project_dir")
    s.add_argument("--mask", action="store_true", help="mask emails, phone numbers, and IDs in data/sendable.csv")
    s.add_argument("--exclude-row", type=int, action="append", metavar="ROW_ID",
                   help="exclude ROW_ID from data/sendable.csv (repeatable)")
    s.set_defaults(func=cmd_pii)

    s = sub.add_parser("keys", help="manage API keys")
    ks = s.add_subparsers(dest="keys_command", required=True)
    k = ks.add_parser("set", help="save a key in the OS keychain (read from a hidden prompt)")
    k.add_argument("provider", choices=PROVIDERS)
    k.set_defaults(func=cmd_keys_set)

    s = sub.add_parser("run", help="code the messages")
    s.add_argument("project_dir")
    s.add_argument("--model", required=True)
    s.add_argument("--strategy", required=True, choices=sorted(STRATEGY_FOLDERS))
    s.add_argument("--effort")
    s.add_argument("--thinking")
    s.add_argument("--max-tokens", type=int, metavar="N", help="output token limit per request (256 up to the "
                   "model's cap; thinking tokens count). Part of the run id. Default: the model's default")
    s.add_argument("--temp", type=_temp, nargs="+", help=f"temperatures (e.g. {TEMP_CHOICES})")
    s.add_argument("--runs", type=int, default=1)
    s.add_argument("--batch", action="store_true")
    s.add_argument("--structured", action="store_true")
    s.add_argument("--cap", type=float, help="USD cap for this command. Online: each run stops sending when its "
                   "estimated cost reaches it. With --batch: refuse to submit anything if the estimate "
                   "summed over all runs and temperatures exceeds it (and warn unless --yes when max exceeds it)")
    s.add_argument("--expected-output-tokens", type=int, metavar="N",
                   help="expected output tokens per row for batch cost estimation")
    s.add_argument("--yes", action="store_true",
                   help="confirm submitting a batch whose maximum possible cost exceeds --cap")
    s.add_argument("--foreground", action="store_true")
    s.add_argument("--accept-pii", action="store_true")
    s.add_argument("--use-existing-prompts", action="store_true",
                   help="run with prompts/ as they are even though codebook.yaml changed after they were "
                   "prepared (otherwise the run is refused as stale)")
    s.add_argument("--prompt-version", type=int, metavar="K",
                   help="run with saved prompt version K from prompts_history/vK/ instead of prompts/")
    s.add_argument("--rows", metavar="FILE", help="text or CSV file of row_ids to code")
    s.add_argument("--sample", type=int, metavar="N", help="sample N rows reproducibly")
    s.add_argument("--seed", type=int, default=42, help="random seed for --sample (default 42)")
    s.add_argument("--stratify", metavar="COL", help="CSV column to stratify --sample by")
    s.add_argument("--stratify-length", action="store_true",
                   help="also stratify --sample by message length (terciles); combines with --stratify")
    s.add_argument("--exclude-run", metavar="RUN_ID",
                   help="code all rows except those already coded in RUN_ID")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="show progress and pending batches")
    s.add_argument("project_dir")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("collect", help="collect ended batches")
    s.add_argument("project_dir")
    s.add_argument("--abandon", metavar="BATCH_ID", help="stop tracking a stuck batch (needs --yes)")
    s.add_argument("--yes", action="store_true", help="confirm --abandon")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("agree", help="inter-rater agreement across runs")
    s.add_argument("project_dir")
    s.add_argument("--runs", nargs="+", required=True)
    s.set_defaults(func=cmd_agree)

    s = sub.add_parser("export", help="copy results into the paper folder layout")
    s.add_argument("project_dir")
    s.add_argument("--run", required=True)
    s.add_argument("--paper-layout", required=True, metavar="RESULTS_ROOT")
    s.add_argument("--project-name", required=True)
    s.add_argument("--no-errors", action="store_true")
    s.add_argument("--paper", action="store_true",
                   help="leave out the keep columns, so files have exactly the paper's columns")
    s.add_argument("--overwrite", action="store_true",
                   help="replace destination files that do not come from this run")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("check-models", help="LIVE: tiny call per model; spends credits")
    s.add_argument("--model", nargs="+")
    s.set_defaults(func=cmd_check_models)

    s = sub.add_parser("codebook", help="validate, write, inspect, and check codebook.yaml")
    cb_sub = s.add_subparsers(dest="codebook_command", required=True)

    cw = cb_sub.add_parser("write", help="validate and atomically write project codebook.yaml")
    cw.add_argument("project_dir")
    cw.add_argument("--from", dest="from_file", required=True, metavar="FILE")
    cw.add_argument("--export-csv", metavar="PATH")
    cw.set_defaults(func=cmd_codebook_write)

    cv = cb_sub.add_parser("validate", help="validate a codebook YAML/JSON file")
    cv.add_argument("file")
    cv.set_defaults(func=cmd_codebook_validate)

    cs = cb_sub.add_parser("show", help="show current project codebook.yaml")
    cs.add_argument("project_dir")
    cs.set_defaults(func=cmd_codebook_show)

    ch = cb_sub.add_parser("history", help="list archived codebook versions")
    ch.add_argument("project_dir")
    ch.set_defaults(func=cmd_codebook_history)

    cc = cb_sub.add_parser("check", help="check coded result CSVs in a run against codebook rules")
    cc.add_argument("project_dir")
    cc.add_argument("--run", required=True)
    cc.set_defaults(func=cmd_codebook_check)

    s = sub.add_parser("instructions", help="manage experiment instruction files for category creation")
    inst_sub = s.add_subparsers(dest="instructions_command", required=True)
    ia = inst_sub.add_parser("add", help="copy a .txt, .md or .pdf instruction file into project/instructions/ (.pdf needs: pip install 'cheaptalk-coder[pdf]')")
    ia.add_argument("project_dir")
    ia.add_argument("file")
    ia.set_defaults(func=cmd_instructions_add)

    s = sub.add_parser("create", help="plan or run inductive category creation")
    cr_sub = s.add_subparsers(dest="create_command", required=True)

    cp = cr_sub.add_parser("plan", help="estimate token budget and chunking plan without API calls")
    cp.add_argument("project_dir")
    cp.add_argument("--max-input-tokens", type=int, default=None, metavar="N",
                    help="prompt-token budget per call (default: from the model's context size with --model, else 80000)")
    cp.add_argument("--group-col", metavar="COL", help="CSV column used to keep conversations/groups together")
    cp.add_argument("--model", help="also print a dollar estimate for this model (no call is made)")
    cp.add_argument("--write-chunks", metavar="DIR", help="export prompt.txt, chunk files, and plan.json")
    cp.set_defaults(func=cmd_create_plan)

    cr = cr_sub.add_parser("run", help="run inductive category creation via a provider API")
    cr.add_argument("project_dir")
    cr.add_argument("--model", required=True)
    cr.add_argument("--effort")
    cr.add_argument("--thinking")
    cr.add_argument("--max-tokens", type=int, metavar="N")
    cr.add_argument("--temp", type=_temp, nargs="+", help=f"temperatures (e.g. {TEMP_CHOICES})")
    cr.add_argument("--max-input-tokens", type=int, default=None, metavar="N",
                    help="prompt-token budget per call (default: 80%% of the model's context minus max tokens)")
    cr.add_argument("--group-col", metavar="COL", help="CSV column used to keep conversations/groups together")
    cr.add_argument("--overlap", choices=("multi_label", "single_label"), default="multi_label")
    cr.add_argument("--cap", type=float, help="USD cap; stops before submitting calls once reached")
    cr.add_argument("--accept-pii", action="store_true")
    cr.add_argument("--yes", action="store_true",
                    help="accept the up-front estimate when it exceeds --cap (or $1 with no cap); the cap is still checked "
                    "before every call against spend so far plus that call's worst case")
    cr.set_defaults(func=cmd_create_run)

    sv = sub.add_parser("serve", help="launch the local web workbench on 127.0.0.1")
    sv.add_argument("project_dir")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true")
    sv.set_defaults(func=cmd_serve)

    rp = sub.add_parser("review-prompt", help="check project prompts against model-family best practices")
    rp.add_argument("project_dir")
    rp.add_argument("--model", required=True)
    rp.add_argument("--strategy", default="zero-shot", choices=sorted(STRATEGY_FOLDERS))
    rp.set_defaults(func=cmd_review_prompt)

    pr = sub.add_parser("prompt", help="review the prompt and save edited versions")
    pr_sub = pr.add_subparsers(dest="prompt_command", required=True)
    prr = pr_sub.add_parser("review", help="show suggestions with before/after; --apply saves a new prompt version")
    prr.add_argument("project_dir")
    prr.add_argument("--model", required=True)
    prr.add_argument("--strategy", default="zero-shot", choices=sorted(STRATEGY_FOLDERS))
    prr.add_argument("--apply", nargs="+", metavar="RULE_ID",
                     help="apply these suggestions (the current prompts/ is saved first in prompts_history/)")
    prr.set_defaults(func=cmd_review_prompt)

    se = sub.add_parser("suggest-effort", help="suggest starting reasoning effort/thinking level for a model")
    se.add_argument("--model", required=True)
    se.add_argument("--difficulty", choices=("surface", "inductive", "conversational"), default="inductive")
    se.add_argument("--high-stakes", action="store_true")
    se.set_defaults(func=cmd_suggest_effort)

    dc = sub.add_parser("decide", help="append a setup decision row to project decisions.md")
    dc.add_argument("project_dir")
    dc.add_argument("--question", required=True)
    dc.add_argument("--answer", required=True)
    dc.add_argument("--setting", required=True)
    dc.add_argument("--source", default="")
    dc.set_defaults(func=cmd_decide)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyError as e:
        raise SystemExit(f"Error: {e.args[0]}")
    except _USER_ERRORS as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    sys.exit(main())
