"""Offline unit and CLI tests for Core C category creation (`llmcoder.create`)."""
import dataclasses
import json

import pandas as pd
import pytest

from llmcoder import cli, prices
from llmcoder.catalog import MODELS, GenerationConfig
from llmcoder.codebook import Category, Codebook, load_codebook, write_codebook
from llmcoder.create import (
    DATA_NOT_INSTRUCTIONS_NOTE,
    add_instruction,
    create_categories,
    estimate_tokens,
    estimate_creation,
    input_budget,
    load_create_prompt,
    load_instructions,
    parse_categories_response,
    plan_chunks,
    write_chunks,
)
from llmcoder.dataset import load_column, load_dataset
from llmcoder.parse import ParseError
from llmcoder.providers import Completion, FatalError
from tests.fakes import FakeProvider, ok, write_csv, write_prompts


def test_estimate_tokens_ceil_chars_half():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("ab") == 1
    assert estimate_tokens("abc") == 2
    assert estimate_tokens("abcd") == 2


def test_instructions_add_and_load_sorted_and_filtered(tmp_path):
    proj = tmp_path / "proj"
    src = tmp_path / "src"
    src.mkdir()
    b_file = src / "02_second.md"
    a_file = src / "01_first.txt"
    b_file.write_text("Beta instructions.", encoding="utf-8")
    a_file.write_text("Alpha instructions.", encoding="utf-8")
    docx = src / "notes.docx"
    docx.write_bytes(b"PK")

    p1 = add_instruction(proj, b_file)
    p2 = add_instruction(proj, a_file)
    assert p1.exists() and p2.exists()
    # Adding already-installed file in place is a no-op
    assert add_instruction(proj, p1) == p1

    # Non-txt/md files placed in instructions/ are ignored by load_instructions
    (proj / "instructions" / "ignored.json").write_text("{}", encoding="utf-8")
    loaded = load_instructions(proj)
    assert "--- 01_first.txt ---\nAlpha instructions." in loaded
    assert "--- 02_second.md ---\nBeta instructions." in loaded
    assert loaded.index("01_first.txt") < loaded.index("02_second.md")
    assert "ignored.json" not in loaded

    with pytest.raises(ValueError, match="\\.txt, \\.md and \\.pdf"):
        add_instruction(proj, docx)
    with pytest.raises(FileNotFoundError):
        add_instruction(proj, src / "missing.txt")
    assert load_instructions(tmp_path / "empty_proj") == ""


def test_load_create_prompt_ci_fallbacks_and_instructions(tmp_path):
    pdir = tmp_path / "prompts"
    pdir.mkdir()
    (pdir / "ROLE.TXT").write_text("Researcher role.", encoding="utf-8")
    (pdir / "Context.txt").write_text("Bargaining experiment.", encoding="utf-8")
    (pdir / "CLASSIFICATIONTASKCAT.TXT").write_text("Custom create task.", encoding="utf-8")
    (pdir / "constraints.txt").write_text("Keep categories mutually distinct.", encoding="utf-8")
    (pdir / "FORMATCAT.txt").write_text("Return {'k': 'def'}.", encoding="utf-8")

    prompt = load_create_prompt(pdir, instructions="Participants earn points.")
    assert "Role: Researcher role." in prompt
    assert "Context: Bargaining experiment." in prompt
    assert "Create categories task: Custom create task." in prompt
    assert "Constraints: Keep categories mutually distinct." in prompt
    assert "Format: Return {'k': 'def'}." in prompt
    assert "Experiment instructions:\nParticipants earn points." in prompt
    assert DATA_NOT_INSTRUCTIONS_NOTE in prompt

    # Fallback when *Cat.txt files are omitted
    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "role.txt").write_text("Analyst", encoding="utf-8")
    fallback = load_create_prompt(minimal)
    assert "Role: Analyst" in fallback
    assert "Create categories task:" in fallback
    assert "Format:" in fallback
    assert DATA_NOT_INSTRUCTIONS_NOTE in fallback


def _make_grouped_dataset(tmp_path):
    data_dir = tmp_path / "data_src"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "chat.csv"
    rows = [
        {"msg": "grp1 message one " + ("x" * 60), "game": "1", "conv": "c1"},
        {"msg": "grp1 message two " + ("x" * 60), "game": "1", "conv": "c1"},
        {"msg": "grp2 message one " + ("y" * 60), "game": "2", "conv": "c2"},
        {"msg": "grp2 message two " + ("y" * 60), "game": "2", "conv": "c2"},
        {"msg": "grp3 message one " + ("z" * 60), "game": "3", "conv": "c3"},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    ds = load_dataset(csv_path, "msg", "game", [])
    groups = load_column(csv_path, "msg", "conv")
    return ds, groups


def test_plan_chunks_single_pass_vs_ungrouped_and_grouped(tmp_path):
    ds, groups = _make_grouped_dataset(tmp_path)
    prompt = "Prompt header."

    # Single-pass fits comfortably
    p_single = plan_chunks(ds, prompt, max_input_tokens=10_000, group_values=groups)
    assert p_single.single_pass is True
    assert len(p_single.chunks) == 1
    assert p_single.chunks[0].row_ids == [0, 1, 2, 3, 4]
    assert p_single.chunks[0].group_keys == ["1", "2", "3"]

    # Ungrouped multi-chunk splits rows with zero dropped rows
    p_ungrouped = plan_chunks(ds, prompt, max_input_tokens=180, group_values=None)
    assert p_ungrouped.single_pass is False
    assert len(p_ungrouped.chunks) >= 2
    seen_ids = [rid for ch in p_ungrouped.chunks for rid in ch.row_ids]
    assert sorted(seen_ids) == [0, 1, 2, 3, 4]
    for ch in p_ungrouped.chunks:
        assert p_ungrouped.est_prompt_tokens + ch.est_tokens <= 180

    # Grouped multi-chunk keeps c1=(0,1) and c2=(2,3) intact within chunks
    p_grouped = plan_chunks(ds, prompt, max_input_tokens=200, group_values=groups)
    assert p_grouped.single_pass is False
    assert len(p_grouped.chunks) >= 2
    seen_grouped_ids = [rid for ch in p_grouped.chunks for rid in ch.row_ids]
    assert sorted(seen_grouped_ids) == [0, 1, 2, 3, 4]
    for ch in p_grouped.chunks:
        assert p_grouped.est_prompt_tokens + ch.est_tokens <= 200
        if 0 in ch.row_ids or 1 in ch.row_ids:
            assert 0 in ch.row_ids and 1 in ch.row_ids
        if 2 in ch.row_ids or 3 in ch.row_ids:
            assert 2 in ch.row_ids and 3 in ch.row_ids


def test_plan_chunks_oversized_group_splits_contiguously_and_budget_errors(tmp_path):
    data_dir = tmp_path / "big_grp"
    data_dir.mkdir()
    csv_path = data_dir / "g.csv"
    rows = [
        {"msg": f"turn {i} " + ("a" * 90), "conv": "giant"} for i in range(4)
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    ds = load_dataset(csv_path, "msg", None, [])
    groups = load_column(csv_path, "msg", "conv")

    # Tight budget fits 2 rows per chunk, forcing split of the single oversized group
    plan = plan_chunks(ds, "Short prompt.", max_input_tokens=170, group_values=groups)
    assert plan.single_pass is False
    assert len(plan.chunks) >= 2
    assert [rid for ch in plan.chunks for rid in ch.row_ids] == [0, 1, 2, 3]
    assert all(ch.group_keys == ["1"] for ch in plan.chunks)

    # Budget too small for prompt
    with pytest.raises(ValueError, match="Prompt alone"):
        plan_chunks(ds, "P" * 400, max_input_tokens=220)

    # Budget too small for a single row
    one_dir = tmp_path / "one_big"
    one_dir.mkdir()
    one_csv = one_dir / "one.csv"
    pd.DataFrame([{"msg": "a" * 250}]).to_csv(one_csv, index=False, encoding="utf-8")
    ds_one = load_dataset(one_csv, "msg", None, [])
    with pytest.raises(ValueError, match="Row 0 alone exceeds"):
        plan_chunks(ds_one, "P", max_input_tokens=110)


def test_write_chunks_outputs_all_files(tmp_path):
    ds, groups = _make_grouped_dataset(tmp_path)
    prompt = "System instructions."
    plan = plan_chunks(ds, prompt, max_input_tokens=200, group_values=groups)
    out_dir = tmp_path / "chunks_out"
    files = write_chunks(plan, prompt, out_dir)
    assert (out_dir / "prompt.txt").read_text(encoding="utf-8") == prompt
    assert (out_dir / "chunk_001.txt").exists()
    meta = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert meta["total_rows"] == 5
    assert meta["single_pass"] is False
    assert [rid for c in meta["chunks"] for rid in c["row_ids"]] == [0, 1, 2, 3, 4]
    assert len(files) == len(plan.chunks) + 2


def test_parse_categories_response_variants_and_errors():
    # Legacy Python dict in prose + code fence + non-snake keys + colliding normalization
    raw = (
        "Here are the categories:\n```python\n"
        "{'Fair Split': 'Proposes an equal split.', 'fair_split': 'Second fair notion.', "
        "'1st_offer': 'Initial numerical offer.'}\n```"
    )
    cats = parse_categories_response(raw)
    assert [c.name for c in cats] == ["fair_split", "fair_split_2", "cat_1st_offer"]
    assert cats[0].definition == "Proposes an equal split."

    # Rich structured JSON payload
    rich = json.dumps({
        "categories": [
            {
                "name": "AppealToFairness",
                "definition": "Invokes equal sharing.",
                "use_when": "Explicit mention of fairness",
                "do_not_use_when": "Pure calculation",
                "examples": [{"text": "Let's split 50/50", "row_id": 2}],
                "values": [0, 1, 2],
            }
        ]
    })
    rich_cats = parse_categories_response(rich)
    assert len(rich_cats) == 1
    assert rich_cats[0].name == "appealtofairness"
    assert rich_cats[0].values == [0, 1, 2]
    assert rich_cats[0].examples[0].row_id == 2

    # Failure cases
    for bad in ("no braces here", "{}", '{"a": ""}', "{'a': 123}", ""):
        with pytest.raises(ParseError):
            parse_categories_response(bad)


def test_create_categories_single_pass_caching_and_versioning(tmp_path):
    csv_path = write_csv(tmp_path / "src_data", ["msg one", "msg two", "msg three"])
    ds = load_dataset(csv_path, "msg", "game", ["subj"])
    proj = tmp_path / "proj"
    prompt = load_create_prompt(None)
    gen = GenerationConfig("claude-sonnet-4-6", "low", "disabled")

    # Multi-temp triggers cache_user_message=True and exports CSV per temperature
    prov = FakeProvider([
        Completion("{'fairness': 'Mentions fairness.'}", 200, 0, 30, "stop", "claude-sonnet-4-6"),
        Completion("{'fairness': 'Fairness appeal.', 'threat': 'Coercive statement.'}", 200, 180, 40,
                   "stop", "claude-sonnet-4-6"),
    ])
    res = create_categories(proj, ds, prompt, gen, prov, temperatures=[0.0, 0.5])
    assert res.single_pass is True
    assert res.n_chunks == 1
    assert len(prov.calls) == 2
    assert prov.calls[0]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert len(res.csv_paths) == 2
    assert res.codebook_path == proj / "codebook.yaml"
    cb1 = load_codebook(proj)
    assert cb1.version == 1 and cb1.created_by == "api" and cb1.model == "claude-sonnet-4-6"
    assert [c.name for c in cb1.categories] == ["fairness"]

    manifest = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    usage = json.loads((res.run_dir / "usage.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "create" and manifest["single_pass"] is True
    assert usage["calls"] == 2 and usage["coded_rows"] == 0 and usage["cached_tokens"] == 180

    # Second run archives v1 -> codebook_history/codebook_v1.yaml and bumps version to 2
    prov2 = FakeProvider([ok("{'coordination': 'Coordinates strategy.'}")])
    res2 = create_categories(proj, ds, prompt, gen, prov2)
    assert res2.codebook.version == 2
    assert (proj / "codebook_history" / "codebook_v1.yaml").exists()
    assert load_codebook(proj).version == 2


def test_create_categories_chunked_merge_covers_every_row(tmp_path):
    ds, groups = _make_grouped_dataset(tmp_path)
    proj = tmp_path / "proj"
    prompt = "Prompt."
    plan = plan_chunks(ds, prompt, max_input_tokens=200, group_values=groups)
    n = len(plan.chunks)
    assert not plan.single_pass and n >= 2

    responses = [ok(json.dumps({f"chunk_{i}_cat": f"Theme from chunk {i}."})) for i in range(n)]
    responses.append(ok("{'merged_theme': 'Unified theme across all chunks.', 'secondary': 'Other theme.'}"))
    prov = FakeProvider(responses)
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive")

    res = create_categories(proj, ds, prompt, gen, prov, max_input_tokens=200, group_values=groups, group_col="conv")
    assert res.single_pass is False
    assert res.n_chunks == n
    assert len(prov.calls) == n + 1

    # Verify every dataset message was sent across the chunk calls, and last call is the merge pass
    chunk_texts = "\n".join(c["messages"][0]["content"] for c in prov.calls[:n])
    for r in ds.rows:
        assert r.message in chunk_texts
    merge_sys = prov.calls[-1]["system"][0]["text"]
    merge_user = prov.calls[-1]["messages"][0]["content"]
    assert "Consolidation task" in merge_sys
    assert "Chunk 1" in merge_user and f"Chunk {n}" in merge_user
    assert [c.name for c in load_codebook(proj).categories] == ["merged_theme", "secondary"]


def test_create_categories_cost_cap_and_unpriced_model_guards(tmp_path, monkeypatch):
    from llmcoder.prices import PRICES
    monkeypatch.delitem(PRICES, "gpt-5.6-sol")  # stands in for a model with no published price
    ds, groups = _make_grouped_dataset(tmp_path)
    proj = tmp_path / "proj"
    # Seed an existing v1 codebook to confirm cap interruption does not overwrite it
    write_codebook(proj, Codebook(categories=[Category(name="existing", definition="Pre-existing.")]))

    # Unpriced model refuses cap before calling provider
    unpriced = GenerationConfig("gpt-5.6-sol", "none", "")
    prov_never = FakeProvider([])
    with pytest.raises(ValueError, match="no price is known"):
        create_categories(proj, ds, "Prompt.", unpriced, prov_never, cost_cap_usd=1.0)
    assert not prov_never.calls

    # Cap exceeded mid-chunked run stops before next chunk and preserves existing codebook.yaml
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive")
    expensive = Completion("{'a': 'Def A.'}", 1_000_000, 0, 100_000, "stop", "claude-haiku-5-5")
    prov = FakeProvider([expensive, ok("{'b': 'Def B.'}")])
    with pytest.raises(ValueError, match="Cost cap"):
        create_categories(proj, ds, "Prompt.", gen, prov, max_input_tokens=200, group_values=groups, cost_cap_usd=0.05)
    assert len(prov.calls) == 1
    assert [c.name for c in load_codebook(proj).categories] == ["existing"]


def test_cli_instructions_add_create_plan_and_create_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMCODER_KEY_CLAUDE", "sk-test-secret")
    ds, _ = _make_grouped_dataset(tmp_path)
    prompts = write_prompts(tmp_path / "prompts_src")
    (prompts / "classificationTaskCat.txt").write_text("Find strategies.", encoding="utf-8")
    (prompts / "formatCat.txt").write_text("Return {'k': 'def'}.", encoding="utf-8")

    proj = tmp_path / "proj"
    assert cli.main([
        "init", str(proj), "--csv", str(ds.source_path), "--message-col", "msg",
        "--game-col", "game", "--prompts", str(prompts), "--labels", "a,b"
    ]) == 0

    inst = tmp_path / "exp_notes.md"
    inst.write_text("Subjects play two rounds.", encoding="utf-8")
    assert cli.main(["instructions", "add", str(proj), str(inst)]) == 0
    assert (proj / "instructions" / "exp_notes.md").exists()

    # create plan --write-chunks works offline with no API calls
    chunks_dir = tmp_path / "chunks_export"
    assert cli.main([
        "create", "plan", str(proj), "--max-input-tokens", "340", "--group-col", "conv",
        "--write-chunks", str(chunks_dir)
    ]) == 0
    plan_out = capsys.readouterr().out
    assert "chunked" in plan_out and "merge pass" in plan_out
    assert (chunks_dir / "prompt.txt").exists() and (chunks_dir / "plan.json").exists()
    assert "Subjects play two rounds." in (chunks_dir / "prompt.txt").read_text(encoding="utf-8")

    # create run requires PII scan & ack
    with pytest.raises(SystemExit, match="cheaptalk-coder pii"):
        cli.main(["create", "run", str(proj), "--model", "claude-haiku-5-5"])

    assert cli.main(["pii", str(proj)]) == 0
    fake_prov = FakeProvider([ok("{'offer': 'Numerical proposal.', 'justify': 'Gives a reason.'}")])
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: fake_prov)

    assert cli.main(["create", "run", str(proj), "--model", "claude-haiku-5-5", "--overlap", "single_label"]) == 0
    out = capsys.readouterr().out
    assert "sk-test-secret" not in out
    assert "2 categories -> codebook v1" in out
    cb = load_codebook(proj)
    assert cb.overlap == "single_label"
    assert [c.name for c in cb.categories] == ["offer", "justify"]
    assert list(proj.glob("runs/create_*/categories_tempdefault.csv"))

    # FatalError from provider cleanly surfaces as SystemExit
    monkeypatch.setattr(cli, "make_provider", lambda provider, key: FakeProvider([FatalError("rate blocked")]))
    with pytest.raises(SystemExit, match="rate blocked"):
        cli.main(["create", "run", str(proj), "--model", "claude-haiku-5-5"])
    # Unreferenced `prices` import check (no-op safety)
    assert prices.PRICES


# ---------------------------------------------------------------- Task 3: model budget and PDF instructions
def _make_pdf(path, text):
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    w = pypdf.PdfWriter()
    page = w.add_blank_page(width=300, height=300)
    if text:
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 150 Td ({text}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = w._add_object(stream)
    with open(path, "wb") as fh:
        w.write(fh)
    return path


def test_every_model_has_context_tokens():
    for name, spec in MODELS.items():
        assert isinstance(spec.context_tokens, int) and spec.context_tokens > 0, name


def test_input_budget_haiku():
    assert MODELS["claude-haiku-5-5"].context_tokens == 1_000_000
    assert input_budget("claude-haiku-5-5", 8192) == int((1_000_000 - 8192) * 0.8)
    assert input_budget("gpt-5.4-mini", 8192) == int((400_000 - 8192) * 0.8)


def test_create_uses_model_budget(tmp_path, monkeypatch, capsys):
    ds, _ = _make_grouped_dataset(tmp_path)
    prompts = write_prompts(tmp_path / "prompts_src")
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--csv", str(ds.source_path), "--message-col", "msg", "--game-col", "game",
                     "--prompts", str(prompts), "--labels", "a,b"]) == 0
    capsys.readouterr()
    spec = MODELS["claude-haiku-5-5"]
    # a context that leaves an input budget of about 450 tokens after the default 8192 output tokens
    monkeypatch.setitem(MODELS, "claude-haiku-5-5", dataclasses.replace(spec, context_tokens=8192 + 563))
    assert cli.main(["create", "plan", str(proj), "--model", "claude-haiku-5-5"]) == 0
    out = capsys.readouterr().out
    assert "max_input_tokens=450" in out and "chunked" in out
    # an explicit --max-input-tokens overrides the model budget
    assert cli.main(["create", "plan", str(proj), "--model", "claude-haiku-5-5", "--max-input-tokens", "50000"]) == 0
    out = capsys.readouterr().out
    assert "max_input_tokens=50000" in out and "single-pass" in out


def test_haiku_long_prompt_priced_per_call_with_one_line():
    from llmcoder.create import CreationPlan, MessageChunk
    gen = GenerationConfig("claude-haiku-5-5", "low", "adaptive", 1000)
    def plan(*sizes):
        chunks = [MessageChunk(i, [i], [], "x" * (2 * n), n) for i, n in enumerate(sizes)]
        return CreationPlan(len(chunks), 0, sum(sizes), 10**7, False, chunks)
    line = "Some calls exceed 100K prompt tokens and are billed at the higher Haiku 5.5 rate; the estimate uses it."
    small = estimate_creation(plan(1000, 2000), "", gen)
    assert line not in small.line()
    big = estimate_creation(plan(150_000), "", gen)  # chunk 150K + merge call
    assert big.line().count(line) == 1
    assert big.per_call_usd[0] == pytest.approx((150_000 * 0.50 + 1000 * 2.50) / 1e6)
    assert big.per_call_usd[1] == pytest.approx((4000 * 0.10 + 1000 * 0.50) / 1e6)


def test_pdf_instruction_extracted(tmp_path):
    pytest.importorskip("pypdf")
    proj = tmp_path / "proj"
    pdf = _make_pdf(tmp_path / "Protocol.pdf", "Subjects bargain over ten points")
    out = add_instruction(proj, pdf)
    assert out == proj / "instructions" / "Protocol.pdf" and out.exists()
    txt = proj / "instructions" / "Protocol.txt"
    assert "Subjects bargain over ten points" in txt.read_text(encoding="utf-8")
    loaded = load_instructions(proj)
    assert "--- Protocol.txt ---" in loaded and "Subjects bargain over ten points" in loaded
    assert "Protocol.pdf" not in loaded


def test_pdf_without_text_refused(tmp_path):
    pytest.importorskip("pypdf")
    proj = tmp_path / "proj"
    pdf = _make_pdf(tmp_path / "scan.pdf", "")
    with pytest.raises(ValueError, match=r"No text found in scan\.pdf \(is it a scanned image\?\)\. "
                                          r"Save the instructions as \.txt instead\."):
        add_instruction(proj, pdf)
    assert not (proj / "instructions").exists() or not list((proj / "instructions").iterdir())


def test_pdf_missing_dependency_message(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "pypdf" or name.startswith("pypdf."):
            raise ImportError("no pypdf")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(ImportError, match=r"PDF instructions need: pip install 'cheaptalk-coder\[pdf\]'"):
        add_instruction(tmp_path / "proj", pdf)


def test_pdf_does_not_overwrite_existing_txt(tmp_path):
    pytest.importorskip("pypdf")
    proj = tmp_path / "proj"
    inst = proj / "instructions"
    inst.mkdir(parents=True)
    (inst / "Protocol.txt").write_text("My own notes.", encoding="utf-8")
    pdf = _make_pdf(tmp_path / "Protocol.pdf", "From the pdf")
    with pytest.raises(ValueError, match=r"Protocol\.txt already exists"):
        add_instruction(proj, pdf)
    assert (inst / "Protocol.txt").read_text(encoding="utf-8") == "My own notes."
    assert not (inst / "Protocol.pdf").exists()
    # an existing PDF of the same name is refused too, and nothing else is written
    (inst / "Protocol.txt").unlink()
    (inst / "Protocol.pdf").write_bytes(b"old")
    with pytest.raises(ValueError, match=r"Protocol\.pdf already exists"):
        add_instruction(proj, pdf)
    assert (inst / "Protocol.pdf").read_bytes() == b"old" and not (inst / "Protocol.txt").exists()
    assert not [p for p in inst.iterdir() if p.name.endswith(".tmp")]
