"""`llmcoder` command line: argparse subcommands over the engine modules."""
import argparse
import dataclasses
import getpass
import json
import os
import sys
from datetime import date
from pathlib import Path

from llmcoder import check_models
from llmcoder.agreement import agreement_table, write_agreement
from llmcoder.batch import (BatchCollectError, BatchNotReadyError, BatchPendingError, abandon_batch,
                            collect_batch, estimate_batch, submit_batch)
from llmcoder.catalog import MODELS, GenerationConfig
from llmcoder.dataset import csv_columns, load_column, subset_dataset
from llmcoder.export import ExportConflictError, paper_layout
from llmcoder.keys import KeyMissingError, get_key, set_key
from llmcoder.parse import PAPER_ALIASES, PAPER_LABEL_KEYS
from llmcoder.prices import PRICES, cost_notes, price_for, stale_warning
from llmcoder.project import (init_project, load_project, load_project_dataset, load_project_sections,
                              save_project, scan_project)
from llmcoder.prompt import STRATEGY_FOLDERS
from llmcoder.providers import make_provider, sdk_client
from llmcoder.redact import redact
from llmcoder.run import (RunLockedError, RunSpec, acquire_lock, effective_temperatures, load_spec,
                          run_dir, run_id, run_online, save_spec, start_background, write_manifest)
from llmcoder.subset import coded_row_ids_for_exclude, load_row_ids_file, sample_row_ids

PROVIDERS = ("claude", "chatgpt", "gemini")
TEMP_CHOICES = "0, 0.1, 0.5, 1, 1.2"
PAPER1 = "managerial_leadership_Jordi_Cooper"  # Code/ always sends this paper's `game` column
_USER_ERRORS = (ValueError, FileNotFoundError, KeyMissingError, RunLockedError, BatchPendingError,
                BatchNotReadyError, BatchCollectError, ExportConflictError)


def resolve_generation(model: str, effort: str | None, thinking: str | None,
                       temps: list[float] | None, max_tokens: int | None = None) -> GenerationConfig:
    """Pick effort/thinking so the requested temperatures are allowed where the model can do so."""
    if model not in MODELS:
        raise SystemExit(f"Unknown model: {model}. Known models: {', '.join(MODELS)}")
    spec = MODELS[model]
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
    if args.labels_from_paper:
        keys, aliases = PAPER_LABEL_KEYS[args.labels_from_paper], PAPER_ALIASES.get(args.labels_from_paper)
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
    print(f"Project created: {path}\nNext: llmcoder pii {args.project_dir}")
    return 0


def cmd_pii(args) -> int:
    hits = scan_project(Path(args.project_dir))
    for h in hits:
        print(f"{h.row_id} {h.kind} {h.match}")
    if hits:
        print(f"{len(hits)} possible personal-data hit(s). Review them; to send anyway, pass "
              "--accept-pii to `llmcoder run`.")
    else:
        print("No personal-data hits. You can run `llmcoder run` now.")
    return 0


def cmd_keys_set(args) -> int:
    value = getpass.getpass(f"API key for {args.provider}: ").strip()
    if not value:
        raise SystemExit("Empty key; nothing saved.")
    set_key(args.provider, value)
    print(f"Key saved for {args.provider}.")
    return 0


def _pii_gate(project_dir: Path, cfg: dict, accept: bool) -> None:
    pii = cfg["pii"]
    if not pii["scanned"]:
        raise SystemExit(f"Personal-data scan not done. Run `llmcoder pii {project_dir}` first.")
    if accept and not pii["accepted"]:
        pii["accepted"] = True
        save_project(project_dir, cfg)
    if pii["hits"] and not pii["accepted"]:
        raise SystemExit(f"The scan found {pii['hits']} possible personal-data hit(s). Review them with "
                         f"`llmcoder pii {project_dir}`, then pass --accept-pii to send anyway.")


def _find_exclude_run(project_dir: Path, exclude_run: str, generation: GenerationConfig,
                      strategy: str, structured: bool, section_order: str, batch: bool,
                      temps: list, run_label: str, source_sha256: str, base_row_ids: list[int] | None):
    gen_d = dataclasses.asdict(generation)
    for d in _run_dirs(project_dir):
        sp = d / "spec.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        if (data.get("excluded_run") == exclude_run
                and data.get("base_row_ids") == base_row_ids
                and data.get("generation") == gen_d
                and data.get("strategy") == strategy
                and data.get("structured") == structured
                and data.get("section_order", "code") == section_order
                and data.get("batch") == batch
                and data.get("temperatures") == temps
                and data.get("run_label") == run_label
                and (data.get("dataset") or {}).get("source_sha256") == source_sha256):
            return d, data
    return None


def _select_subset(args, project_dir: Path, cfg: dict, dataset):
    if args.rows and args.sample is not None:
        raise SystemExit("--rows and --sample cannot be used together.")
    if args.stratify and args.sample is None:
        raise SystemExit("--stratify requires --sample.")
    if args.exclude_run and args.sample is not None:
        raise SystemExit("--exclude-run cannot be combined with --sample.")

    base_row_ids: list[int] | None = None
    chosen_ids: list[int] | None = None
    if args.rows:
        chosen_ids = load_row_ids_file(Path(args.rows))
        subset_dataset(dataset, chosen_ids)  # validate unknown row_ids early
        base_row_ids = list(chosen_ids)
    elif args.sample is not None:
        strata = load_column(Path(cfg["csv_path"]), cfg["message_col"], args.stratify) if args.stratify else None
        chosen_ids = sample_row_ids([r.row_id for r in dataset.rows], args.sample, args.seed, strata)

    if args.exclude_run:
        excl_dir = project_dir / "runs" / args.exclude_run
        excluded = coded_row_ids_for_exclude(excl_dir)
        print(f"Excluding {len(excluded)} rows already coded in {args.exclude_run}")
        base = chosen_ids if chosen_ids is not None else [r.row_id for r in dataset.rows]
        chosen_ids = sorted(rid for rid in base if rid not in excluded)
        if not chosen_ids:
            raise SystemExit(f"Nothing to code: every row was already coded in {args.exclude_run}.")
    return chosen_ids, base_row_ids


def cmd_run(args) -> int:
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")
    if args.expected_output_tokens is not None and args.expected_output_tokens < 1:
        raise SystemExit("--expected-output-tokens must be at least 1.")
    if args.cap is not None:  # refuse before anything is written or sent
        if price_for(args.model, prices=PRICES) is None:
            raise SystemExit(f"--cap cannot be enforced: no price is known for model {args.model}.")
    if stale := stale_warning():
        print(stale, file=sys.stderr)
    project_dir = Path(args.project_dir).resolve()
    cfg = load_project(project_dir)
    _pii_gate(project_dir, cfg, args.accept_pii)
    temps = args.temp or []
    generation = resolve_generation(args.model, args.effort, args.thinking, temps, args.max_tokens)
    provider = generation.spec.provider
    key = get_key(provider)
    dataset = load_project_dataset(cfg)
    chosen_ids, base_row_ids = _select_subset(args, project_dir, cfg, dataset)
    sections = load_project_sections(project_dir, cfg)
    section_order = cfg.get("section_order", "code")
    eff_temps = temps or [None]
    specs: list[RunSpec] = []
    for n in range(1, args.runs + 1):
        label = f"run-{n}"
        if args.exclude_run:
            existing = _find_exclude_run(project_dir, args.exclude_run, generation, args.strategy,
                                         args.structured, section_order, args.batch, eff_temps,
                                         label, dataset.source_sha256, base_row_ids)
            if existing is not None:
                ex_dir, ex_data = existing
                ex_ids = sorted(int(x) for x in (ex_data.get("row_ids") or []))
                if ex_ids != chosen_ids:
                    raise SystemExit(
                        f"Refusing to create a second run for --exclude-run {args.exclude_run}: "
                        f"existing run {ex_dir.name} already froze its row list with these settings. "
                        f"Resume or inspect {ex_dir.name} instead."
                    )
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
                             base_row_ids=base_row_ids))
    if args.batch:  # pre-submit estimate (always printed when priced) and cap gate
        if price_for(args.model, prices=PRICES) is not None:
            ests = [estimate_batch(spec, expected_output_tokens=args.expected_output_tokens) for spec in specs]
            est_total = sum(e.estimated_usd for e in ests)
            max_total = sum(e.max_usd for e in ests)
            notes = list(dict.fromkeys(n for e in ests for n in e.notes))
            extra = ("; " + "; ".join(notes)) if notes else ""
            print(f"Estimated cost: ${est_total:.4f} (output ~{ests[0].expected_output_tokens} tokens/row from "
                  f"{ests[0].output_source}; assumes no cache hits{extra})")
            print(f"Maximum possible: ${max_total:.4f} (every row at max_tokens={generation.max_tokens})")
            if args.cap is not None:
                if est_total > args.cap:
                    split = ", ".join(f"{s.run_label} ${e.estimated_usd:.4f}" for s, e in zip(specs, ests))
                    raise SystemExit(f"The batch estimate ${est_total:.4f} in total ({split}; 50% batch rate, every "
                                     f"unfinished row at every temperature, all runs) exceeds the cap ${args.cap}. "
                                     "Nothing was submitted. Raise --cap or code fewer rows.")
                if max_total > args.cap:
                    warn = (f"WARNING: maximum possible batch cost is ${max_total:.4f} (exceeds cap ${args.cap}) "
                            "and cannot be stopped once submitted.")
                    if args.yes:
                        print(warn)
                    else:
                        raise SystemExit(warn + " Pass --yes to submit anyway.")
    client = sdk_client(provider, key) if args.batch else None
    live = make_provider(provider, key) if args.foreground and not args.batch else None
    for spec in specs:
        directory = run_dir(spec)
        spec_path = directory / "spec.json"
        if not args.batch:
            with acquire_lock(directory):  # RunLockedError (names run.lock) if a run is already live
                pass
        save_spec(spec, spec_path)
        rid = run_id(spec)
        if args.batch:
            write_manifest(spec, directory)
            for t in effective_temperatures(spec):
                print(f"{rid} {spec.run_label}: batch {submit_batch(spec, t, client)} submitted "
                      f"(temperature {t if t is not None else 'default'}). Later: llmcoder collect")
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
            print(f"{rid} {spec.run_label}: started in background, PID {pid}. Check: llmcoder status "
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
        found = sorted((project_dir / "runs" / rid).glob("results_line*_modeuser.csv"))
        if not found:
            raise SystemExit(f"No result files for run {rid}.")
        files.update({f"{rid}/{f.name}": f for f in found})
    table = agreement_table(files, cfg["label_keys"])
    path = write_agreement(table, project_dir / "agreement")
    print(table.to_string(index=False))
    print(f"Saved: {path}")
    return 0


def cmd_export(args) -> int:
    d = Path(args.project_dir) / "runs" / args.run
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


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmcoder")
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
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("pii", help="scan the texts that would be sent for personal data")
    s.add_argument("project_dir")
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
    s.add_argument("--rows", metavar="FILE", help="text or CSV file of row_ids to code")
    s.add_argument("--sample", type=int, metavar="N", help="sample N rows reproducibly")
    s.add_argument("--seed", type=int, default=42, help="random seed for --sample (default 42)")
    s.add_argument("--stratify", metavar="COL", help="CSV column to stratify --sample by")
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
