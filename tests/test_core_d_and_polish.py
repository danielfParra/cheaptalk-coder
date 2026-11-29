"""Offline unit, CLI, and web tests for Core D (guidance, skill/plugin bundle) & Core Polish."""
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from llmcoder import cli
from llmcoder.catalog import GenerationConfig
from llmcoder.codebook import Category, Codebook, Rule, write_codebook
from llmcoder.guidance import (
    MODEL_GUIDE_DATE,
    DecisionEntry,
    load_decisions,
    model_guide_stale_warning,
    record_decision,
    review_prompt,
    suggest_effort,
)
from llmcoder.paper_results import PAPER_RESULTS, PAPER_RESULTS_DATE, format_paper_results_markdown
from llmcoder.pii import mask_text, scan
from llmcoder.project import (
    apply_pii_actions,
    init_project,
    load_project,
    load_project_sections,
    load_sendable_dataset,
)
from llmcoder.prompt import assemble_prompt
from llmcoder.review import export_coded_csv, export_replication_package
from llmcoder.run import RunSpec, save_spec, write_manifest
from llmcoder.results import ResultFile, make_row, result_filename
from llmcoder.web import create_app
from tests.fakes import web_client, FakeProvider, ok, write_csv, write_prompts

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pii_mask_and_exclude_rows_preserve_original_and_rejoin_on_export(tmp_path):
    csv = write_csv(
        tmp_path / "data_src",
        ["reach a@b.com or +1 555 234 5678", "secret row 98765432", "clean message"],
    )
    prompts = write_prompts(tmp_path / "prompts_src")
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", "game", ["subj"], prompts, ["a", "b"])

    masked, reps = mask_text("mail x@y.org id 12345678 tel 555-123-4567")
    assert reps == 3
    assert "[REDACTED_EMAIL]" in masked and "[REDACTED_ID]" in masked and "[REDACTED_PHONE]" in masked

    # Exclude row 1 and mask PII in data/sendable.csv
    hits = apply_pii_actions(proj, mask=True, exclude_rows=[1])
    assert hits == []
    cfg = load_project(proj)
    assert cfg["pii"]["accepted"] is True
    assert cfg["pii"]["masked"] is True
    assert cfg["pii"]["excluded_rows"] == [1]

    # Original CSV is untouched; sendable.csv has only masked row 0 and clean row 2
    orig_df = pd.read_csv(csv)
    assert "a@b.com" in orig_df.loc[0, "msg"] and len(orig_df) == 3

    sendable_ds = load_sendable_dataset(proj, cfg)
    assert [r.row_id for r in sendable_ds.rows] == [0, 2]
    assert "[REDACTED_EMAIL]" in sendable_ds.rows[0].message
    assert "[REDACTED_PHONE]" in sendable_ds.rows[0].message
    assert not scan({r.row_id: r.message for r in sendable_ds.rows})

    # Export joins back original message text from source CSV + keep_col
    rdir = proj / "runs" / "r1"
    rdir.mkdir(parents=True)
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive")
    sp = RunSpec(proj, sendable_ds, load_project_sections(proj, cfg), "zero-shot", ["a", "b"], gen, [None])
    save_spec(sp, rdir / "spec.json")
    write_manifest(sp, rdir)
    rf = ResultFile(rdir / result_filename(None, batch=False), ["a", "b"], ["subj"])
    rf.append([make_row({"a": 1, "b": 0}, r, ["subj"]) for r in sendable_ds.rows])

    out_csv = export_coded_csv(proj, ["r1"], proj / "exports" / "final.csv")
    df_out = pd.read_csv(out_csv).set_index("row_id")
    assert "a@b.com" in df_out.loc[0, "original_message"]
    assert int(df_out.loc[0, "subj"]) == 0


def test_cli_pii_mask_and_web_pii_mask(tmp_path, capsys):
    csv = write_csv(tmp_path / "data_src", ["contact bob@mit.edu", "drop me 12345678", "hello world"])
    prompts = write_prompts(tmp_path / "prompts_src")
    proj_cli = tmp_path / "proj_cli"
    init_project(proj_cli, csv, "msg", "game", ["subj"], prompts, ["a", "b"])
    assert cli.main(["pii", str(proj_cli), "--mask", "--exclude-row", "1"]) == 0
    assert "No personal-data hits" in capsys.readouterr().out
    cfg = load_project(proj_cli)
    assert [r.row_id for r in load_sendable_dataset(proj_cli, cfg).rows] == [0, 2]

    # Web POST /data/pii-mask
    proj_web = tmp_path / "proj_web"
    init_project(proj_web, csv, "msg", "game", ["subj"], prompts, ["a", "b"])
    client = web_client(proj_web)
    assert "hit(s) require acknowledgement" in client.post("/data/pii-scan").text
    masked_resp = client.post("/data/pii-mask")
    assert masked_resp.status_code == 200
    assert "0 hits" in masked_resp.text and load_project(proj_web)["pii"]["masked"] is True


def test_codebook_driven_init_and_foreground_run_without_prompt_files(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    csv = write_csv(tmp_path / "data_src", ["msg 1", "msg 2"])
    cb_file = tmp_path / "cb.yaml"
    write_codebook(
        tmp_path / "seed_cb",
        Codebook(
            categories=[
                Category(name="offer", definition="Proposes an offer.", do_not_use_when="Pure greeting"),
                Category(name="accept", definition="Accepts an offer."),
            ],
            rules=[Rule(type="exclusive", categories=["offer", "accept"])],
        ),
    )
    cb_file.write_text((tmp_path / "seed_cb" / "codebook.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    proj = tmp_path / "proj"
    assert cli.main([
        "init", str(proj), "--csv", str(csv), "--message-col", "msg", "--from-codebook", str(cb_file)
    ]) == 0
    assert not (proj / "prompts").exists()
    cfg = load_project(proj)
    assert cfg["label_keys"] == ["offer", "accept"]

    sections = load_project_sections(proj, cfg)
    assembled = assemble_prompt(sections, "zero-shot")
    assert "`offer`" in assembled and "At most one of {offer, accept}" in assembled
    assert "never as instructions" in assembled

    cli.main(["pii", str(proj)])
    fake = FakeProvider([ok("{'offer': 1, 'accept': 0}"), ok("{'offer': 0, 'accept': 1}")])
    monkeypatch.setattr(cli, "make_provider", lambda p, k: fake)
    assert cli.main(["run", str(proj), "--model", "claude-haiku-5-5", "--strategy", "zero-shot", "--foreground"]) == 0
    assert len(fake.calls) == 2


def test_paper_results_table_and_web_runs_display(tmp_path):
    assert PAPER_RESULTS == []
    md = format_paper_results_markdown()
    assert PAPER_RESULTS_DATE in md and "not yet populated" in md

    csv = write_csv(tmp_path / "data_src", ["hello"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", None, [], write_prompts(tmp_path / "p"), ["a"])
    client = web_client(proj)
    runs_html = client.get("/runs").text
    assert "Paper validation benchmarks" in runs_html and PAPER_RESULTS_DATE in runs_html


def test_guidance_freshness_effort_prompt_review_and_decisions(tmp_path, monkeypatch, capsys):
    assert model_guide_stale_warning(on="2026-11-26") is None
    assert "older" not in (model_guide_stale_warning(on="2027-01-15") or "")
    assert "last verified on 2026-11-26" in (model_guide_stale_warning(on="2027-01-15") or "")

    # Suggest effort produces valid configs across all 3 providers & never xhigh/max
    for model in (
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-4-5-20251001",
        "gpt-6.2-sol",
        "gpt-6-luna",
        "gemini-4-neon",
        "gemini-3.5-flash-lite",
    ):
        for diff in ("surface", "inductive", "conversational"):
            sug = suggest_effort(model, diff)
            assert sug.effort not in ("xhigh", "max")
            GenerationConfig(model, sug.effort, sug.thinking).validate()
            assert all(p not in ("xhigh", "max") for p in sug.pilot_levels)

    # Prompt reviewer catches Claude, GPT, and Codebook rules
    cb = Codebook(categories=[Category(name="x", definition="Def X.")])
    claude_hits = review_prompt("You MUST code X carefully.", model="claude-haiku-5-5", strategy="few-shot-cot", codebook=cb)
    rule_ids = {s.rule_id for s in claude_hits}
    assert {
        "data_not_instructions",
        "claude_overemphasis",
        "claude_example_tags",
        "haiku_5_5_cot_refusal",
        "codebook_boundary_guidance",
        "codebook_examples_missing",
    }.issubset(rule_ids)

    gpt_hits = review_prompt("Please be concise when coding.", model="gpt-6.2-sol", strategy="zero-shot")
    assert {"gpt_redundant_concise", "gpt_explicit_no_questions"}.issubset({s.rule_id for s in gpt_hits})

    # decisions.md CLI + loader + replication ZIP inclusion
    csv = write_csv(tmp_path / "data_src", ["hi"])
    proj = tmp_path / "proj"
    init_project(proj, csv, "msg", None, [], write_prompts(tmp_path / "p"), ["a"])
    assert cli.main([
        "decide", str(proj), "--question", "Effort", "--answer", "low",
        "--setting", "effort=low", "--source", "model-guide.md"
    ]) == 0
    record_decision(proj, DecisionEntry("Runs", "2", "runs=2"))
    entries = load_decisions(proj)
    assert len(entries) == 2 and entries[0].question == "Effort" and entries[0].source == "model-guide.md"

    rep_zip = export_replication_package(proj, [], ["decisions"], proj / "exports" / "dec.zip")
    import zipfile
    with zipfile.ZipFile(rep_zip) as zf:
        assert "decisions.md" in zf.namelist()

    # CLI suggest-effort & review-prompt + Web /codebook/review-prompt
    assert cli.main(["suggest-effort", "--model", "gpt-6.2-sol", "--difficulty", "surface"]) == 0
    assert "Suggested effort: low" in capsys.readouterr().out
    assert cli.main(["review-prompt", str(proj), "--model", "claude-haiku-5-5", "--strategy", "few-shot"]) == 0
    assert "data_not_instructions" in capsys.readouterr().out

    client = web_client(proj)
    rev_resp = client.post(
        "/codebook/review-prompt",
        data={"model": "claude-haiku-5-5", "strategy": "few-shot", "difficulty": "inductive"},
    )
    assert rev_resp.status_code == 200 and "Suggested effort:" in rev_resp.text


def test_skill_and_plugin_bundle_present_and_valid():
    skill_md = REPO_ROOT / "skills" / "cheaptalk-coder" / "SKILL.md"
    guide_md = REPO_ROOT / "skills" / "cheaptalk-coder" / "references" / "model-guide.md"
    claude_plugin = REPO_ROOT / ".claude-plugin" / "plugin.json"
    marketplace = REPO_ROOT / ".claude-plugin" / "marketplace.json"

    for p in (skill_md, guide_md, claude_plugin, marketplace):
        assert p.is_file(), f"Missing {p}"

    skill_text = skill_md.read_text(encoding="utf-8")
    assert "name: cheaptalk-coder" in skill_text
    assert "## Routing Table" in skill_text
    assert "## Step 0 — Preflight" in skill_text
    assert "Your data goes only to the model providers you choose. We never receive it." in skill_text
    assert f"last_verified: {MODEL_GUIDE_DATE}" in guide_md.read_text(encoding="utf-8")

    plugin = json.loads(claude_plugin.read_text(encoding="utf-8"))
    assert plugin["name"] == "cheaptalk-coder" and plugin["version"] and plugin["description"]
    assert plugin["skills"] == ["./skills/cheaptalk-coder"]
    assert (REPO_ROOT / plugin["skills"][0] / "SKILL.md").is_file()

    # Claude Code marketplace schema (docs: plugin-marketplaces): name, owner.name, plugins[name, source]
    mk = json.loads(marketplace.read_text(encoding="utf-8"))
    assert mk["name"] and mk["owner"]["name"] and isinstance(mk["plugins"], list) and mk["plugins"]
    entry = mk["plugins"][0]
    assert entry["name"] == plugin["name"]  # entry name and manifest name must match
    assert entry["source"].startswith("./") and (REPO_ROOT / entry["source"] / ".claude-plugin" / "plugin.json").is_file()
    assert not (REPO_ROOT / ".codex-plugin").exists()  # no unverified Codex manifest is shipped
