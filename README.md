# cheaptalk-coder

**Local, agent-native LLM text coding engine and workbench for researchers** — code open-ended lab and survey chat with Claude, OpenAI, and Gemini.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Providers](https://img.shields.io/badge/providers-Claude%20%7C%20OpenAI%20%7C%20Gemini-1a4be0)
![Workbench](https://img.shields.io/badge/workbench-localhost%20127.0.0.1-155c37)
![Agent Skills](https://img.shields.io/badge/agent%20skills-Claude%20Code%20%7C%20Codex%20%7C%20Antigravity-111111)
![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)

[Features](#features) · [Workbench](#local-web-workbench-cheaptalk-coder-serve) · [Privacy & Security](#privacy--security-architecture) · [Installation](#installation) · [Quickstart](#quickstart) · [CLI Reference](#cli-reference) · [Development & Testing](#development--offline-testing) · [Citation](#citation) · [License](#license)

![cheaptalk-coder local workbench preview](https://raw.githubusercontent.com/danielfParra/cheaptalk-coder/main/site/media/demo-poster.png)

> [!NOTE]
> **Your data goes only to the model providers you choose. We never receive it.**
> `cheaptalk-coder` has no hosted backend or telemetry server. Requests go directly from your machine to Anthropic, OpenAI, or Google using your own API keys and each provider's API data-usage terms.

---

## Features

- **Multi-provider coding catalog (`Claude`, `OpenAI`, `Gemini`)** — Validated model specs for effort levels, thinking modes, temperature legality checks, context budgets, and structured JSON outputs (`--structured`). See [`skills/cheaptalk-coder/references/model-guide.md`](https://github.com/danielfParra/cheaptalk-coder/blob/main/skills/cheaptalk-coder/references/model-guide.md).
- **Local PII guard** — `cheaptalk-coder pii` scans participant messages for emails, phone numbers, and ID-like digit runs. Pass `--mask` or `--exclude-row` to write a sanitized `data/sendable.csv` while keeping your original CSV untouched; unreviewed PII blocks `run` via a pre-run gate.
- **Versioned `codebook.yaml` & inductive category creation** — Validate and version codebooks (`codebook write`, `codebook validate`, `codebook history`), enforce logical category rules (`codebook check`), and draft categories from `.txt`, `.md`, or `.pdf` experiment instructions via full-dataset chunking (`create plan` / `create run`) with zero silent sampling.
- **Cost transparency & 50% Batch API mode** — Prints token and dollar estimates up front, enforces hard USD spending caps (`--cap`), models provider prompt-caching pricing, and supports asynchronous batch submission and collection (`--batch`, `collect`, `--abandon`).
- **Reproducible pilot-first workflow** — Draw deterministic stratified samples (`--sample`, `--seed`, `--stratify`, `--stratify-length`), code remaining rows after a pilot (`--exclude-run`), track versioned prompt edits (`prompts_history/vK/`, `--prompt-version`), and freeze content-hashed run IDs, `spec.json`, `manifest.json`, and `raw_responses.jsonl`.
- **Safe reruns** — A hand edit to `prompts/` after a run becomes a new prompt version, so `--prompt-version N` always gives back the text that was billed. Retired models are refused from their shutdown date, so a run is never silently answered by a different model.
- **Inter-rater agreement & human review** — Compute nominal Krippendorff's alpha across runs or models (`agree`), export `disagreements.csv`, and inspect flagged rows side by side in the local workbench with human overrides logged to `review.jsonl`.
- **Selective replication exports & paper-pipeline parity** — Export paper-layout CSVs (`export --paper-layout ... --paper`) with `.llmcoder_export.json` provenance protection, build selective replication ZIP bundles from the workbench (omitting participant messages unless explicitly opted in), and maintain documented parity with the paper's original coding pipeline ([`docs/parity.md`](https://github.com/danielfParra/cheaptalk-coder/blob/main/docs/parity.md)).

---

## Local Web Workbench (`cheaptalk-coder serve`)

Launch the local FastAPI + Jinja2 + vendored HTMX workbench with:

```bash
cheaptalk-coder serve study --port 8765
```

The server binds strictly to `127.0.0.1`, loads zero remote CDNs, and enforces origin/CSRF checks on every state-changing request across six screens:

| Screen | What it does |
|---|---|
| **1. Data & PII** | Inspect dataset summary, scan for PII, and mask or exclude rows into `data/sendable.csv`. |
| **2. Codebook** | View and edit `codebook.yaml`, manage instructions, and review prompt versions. |
| **3. Runs** | Preview dry-run cost estimates, set `--cap` limits, launch online/batch runs, and collect batches. |
| **4. Agreement** | Compute nominal Krippendorff's alpha across runs and inspect per-category disagreements. |
| **5. Review** | Filter flagged rows and rule violations, compare rater outputs, and save overrides to `review.jsonl`. |
| **6. Export** | Download coded CSVs or build a selective replication ZIP package. |

---

## Privacy & Security Architecture

| Boundary | Behavior |
|---|---|
| **Server binding** | Loopback `127.0.0.1` only (`cheaptalk-coder serve`). |
| **API key storage** | OS keychain via Python `keyring` (macOS Keychain, Windows Credential Manager, Linux Secret Service); never written to YAML or ZIP exports. |
| **Pre-flight PII guard** | Regex scan and local redaction into `data/sendable.csv`; original CSV stays outside sent payloads. |
| **Pre-run data-flow panel** | Prints exact columns sent, local-only kept-column notices, cloud-sync folder warnings (Dropbox, OneDrive, Google Drive), and agent conversation log notices in skill mode. |
| **Workbench assets** | Vendored HTMX and local static assets with zero external CDNs. |
| **Coded CSV download** | Optional Excel-safe mode (on by default in the workbench) prefixes `'` to text starting with `= + - @`, so a spreadsheet will not run it as a formula. |
| **Replication ZIPs** | Raw participant messages (`data/sendable.csv` and `original_message`) are excluded by default unless explicitly checked. |

---

## Installation

**Requirements:** Python `3.11+` on Windows (PowerShell), macOS, or Linux. Add the `[pdf]` extra if you want to ingest `.pdf` experiment instructions (`pip install "cheaptalk-coder[pdf]"`, or `pip install -e ".[pdf]"` from a local clone).

### Python CLI (direct workflow)

```bash
pip install cheaptalk-coder
```

### Claude Code

```text
# 1. In Claude Code: add the marketplace and install the plugin
/plugin marketplace add https://github.com/danielfParra/cheaptalk-coder.git
/plugin install cheaptalk-coder@cheaptalk-coder

# 2. In your terminal: install the Python package it drives
pip install cheaptalk-coder

# 3. Start the skill: type /cheaptalk-coder:cheaptalk-coder (or say "use cheaptalk-coder")
```

### Codex

> Untested: the skill folder below follows Codex's skills convention but has not been verified with a Codex install yet.

```bash
# 1. Clone and install the package
git clone https://github.com/danielfParra/cheaptalk-coder.git cheaptalk-coder
pip install ./cheaptalk-coder

# 2. Copy the skill (macOS / Linux)
cp -r cheaptalk-coder/skills/cheaptalk-coder ~/.codex/skills/cheaptalk-coder
```

```powershell
# 2. Copy the skill (Windows PowerShell)
Copy-Item -Recurse ./cheaptalk-coder/skills/cheaptalk-coder "$HOME\.codex\skills\cheaptalk-coder"
```

Then start the skill by typing `/cheaptalk-coder` (or saying `"use cheaptalk-coder"`).

### Antigravity

> Untested: the skill folder below follows Antigravity's agent skills convention but has not been verified with an Antigravity install yet.

```bash
# 1. Clone and install the package
git clone https://github.com/danielfParra/cheaptalk-coder.git cheaptalk-coder
pip install ./cheaptalk-coder

# 2. Copy the skill (macOS / Linux)
cp -r cheaptalk-coder/skills/cheaptalk-coder ~/.agents/skills/cheaptalk-coder
```

```powershell
# 2. Copy the skill (Windows PowerShell)
Copy-Item -Recurse ./cheaptalk-coder/skills/cheaptalk-coder "$HOME\.agents\skills\cheaptalk-coder"
```

Then invoke `/cheaptalk-coder` (or say `"use cheaptalk-coder"`) inside your project workspace.

---

## Quickstart

Run a reproducible pilot, inspect agreement and flagged rows, and complete the remaining dataset in 50% batch mode. The prompt is built from a `codebook.yaml`; a minimal one looks like this:

```yaml
categories:
  - name: cooperation
    definition: Proposes or agrees to a joint plan that benefits both players.
  - name: threat
    definition: Warns of a costly action if the other player does not comply.
```

No codebook yet? Init with `--labels` (any starting names), then draft one from your data and experiment instructions with `create plan` and `create run`. The project's labels follow the drafted codebook. To use your own prompt files instead, init with `--labels cooperation,threat --prompts <folder>`, where the folder holds `role.txt`, `context.txt`, `classificationTask.txt`, `constraints.txt` and `format.txt`.

```bash
# 1. Store your provider API key in the OS keychain (hidden prompt)
cheaptalk-coder keys set claude

# 2. Initialize a study project from a CSV and the codebook
cheaptalk-coder init study --csv chat.csv --message-col message --from-codebook codebook.yaml

# 3. Scan for personal data and mask hits into data/sendable.csv
cheaptalk-coder pii study --mask

# 4. Pick starting effort/thinking settings and review prompts for your model
cheaptalk-coder suggest-effort --model claude-haiku-5-5 --difficulty inductive
cheaptalk-coder review-prompt study --model claude-haiku-5-5 --strategy zero-shot

# 5. Run a reproducible 50-row pilot across 2 repeated runs under a $2.00 cap
cheaptalk-coder run study --model claude-haiku-5-5 --strategy zero-shot --sample 50 --seed 42 --stratify-length --runs 2 --cap 2.00

# 6. Check progress, compute inter-rater agreement, and review flagged rows in the local UI
cheaptalk-coder status study
cheaptalk-coder agree study --runs <run_id_1> <run_id_2>
cheaptalk-coder serve study --port 8765

# 7. Code the remaining rows in 50% batch mode, collect results, and export
cheaptalk-coder run study --model claude-haiku-5-5 --strategy zero-shot --batch --exclude-run <pilot_run_id> --cap 10.00
cheaptalk-coder collect study
cheaptalk-coder export study --run <run_id> --paper-layout results --project-name study --paper
```

> **Note:** The legacy `llmcoder` CLI command alias remains available for existing projects.

---

## CLI Reference

| Command | Purpose |
|---|---|
| `cheaptalk-coder init <dir> --csv <file> --message-col <col> (--from-codebook FILE \| --labels ... \| --labels-from-paper ...) [--prompts DIR]` | Create a project from a CSV and a codebook or prompt folder (`--labels` needs `--prompts`). |
| `cheaptalk-coder pii <dir> [--mask] [--exclude-row ROW_ID]` | Scan or redact personal data into `data/sendable.csv`. |
| `cheaptalk-coder keys set <claude\|chatgpt\|gemini>` | Save a provider API key in the OS keychain. |
| `cheaptalk-coder instructions add <dir> <file>` | Copy `.txt`, `.md`, or `.pdf` instructions into `instructions/`. |
| `cheaptalk-coder create plan <dir> [--group-col COL] [--model MODEL] [--write-chunks DIR]` | Estimate token budget and chunking plan for inductive category creation without API calls. |
| `cheaptalk-coder create run <dir> --model <model> [--cap USD] [--yes]` | Run inductive category creation via a provider API. |
| `cheaptalk-coder codebook write <dir> --from <file>`, `codebook validate <file>`, `codebook show\|history <dir>` | Write (validated and archived), validate, inspect, and list versions of `codebook.yaml`. |
| `cheaptalk-coder codebook check <dir> --run <run_id>` | Check a run's outputs against the codebook's category rules. |
| `cheaptalk-coder suggest-effort --model <model> [--difficulty surface\|inductive\|conversational]` | Suggest starting reasoning effort / thinking settings for a model. |
| `cheaptalk-coder review-prompt <dir> --model <model> [--strategy ...]` | Check project prompts against model-family best practices. |
| `cheaptalk-coder prompt review <dir> --model <model> [--apply RULE_ID ...]` | Show before/after prompt suggestions and save versioned edits to `prompts_history/`. |
| `cheaptalk-coder decide <dir> --question ... --answer ... --setting ...` | Append a setup decision entry to `decisions.md`. |
| `cheaptalk-coder run <dir> --model <model> --strategy <strategy> [options]` | Run online or `--batch` coding with `--cap`, `--sample`, `--rows`, `--exclude-run`, `--runs`, and `--structured`. |
| `cheaptalk-coder status <dir>` | Show run progress, cap status, and pending batches. |
| `cheaptalk-coder collect <dir> [--abandon BATCH_ID --yes]` | Collect completed batch results or abandon a stuck batch. |
| `cheaptalk-coder agree <dir> --runs <run_id> ...` | Compute nominal Krippendorff's alpha and write `disagreements.csv`. |
| `cheaptalk-coder serve <dir> [--port 8765] [--no-browser]` | Launch the local `127.0.0.1` web workbench. |
| `cheaptalk-coder export <dir> --run <run_id> --paper-layout <root> --project-name <name> [--paper]` | Copy results into the paper folder layout with `.llmcoder_export.json` provenance checks. |
| `cheaptalk-coder check-models [--model ...]` | **Live (spends credits):** probe model capability acceptance against provider APIs. |

---

## Repository Layout

```text
cheaptalk-coder/
├── llmcoder/                        # Core Python package, CLI, and FastAPI workbench
├── skills/cheaptalk-coder/          # Guided research coding skill & dated model-guide.md
├── .claude-plugin/                  # Claude Code plugin and marketplace manifests
├── docs/parity.md                   # Parity notes against the paper's original coding pipeline
├── site/                            # Static project landing page & demo preview assets
├── tests/                           # Offline unit/parity tests + guarded live tests
└── pyproject.toml                   # Package metadata and dependencies
```

---

## Development & Offline Testing

Install editable dependencies with dev and PDF extras:

```bash
pip install -e ".[dev,pdf]"
```

Run the offline test suite (makes **zero** provider API calls and spends **zero** credits):

```bash
pytest -m "not live"
```

For paper-pipeline parity details and model capability notes, see [`docs/parity.md`](https://github.com/danielfParra/cheaptalk-coder/blob/main/docs/parity.md) and [`skills/cheaptalk-coder/references/model-guide.md`](https://github.com/danielfParra/cheaptalk-coder/blob/main/skills/cheaptalk-coder/references/model-guide.md).

---

## Contact

For questions or feedback, please contact:

- **Daniel Parra** — [daniel.parra.carreno@gmail.com](mailto:daniel.parra.carreno@gmail.com)

## License

Copyright (C) 2026 Daniel Parra and Sophia Aristizabal

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

## Citation

[You are ethically obliged to cite specialist software used to create research outputs.](https://peerj.com/articles/cs-86/) Please cite the following paper:
```bibtex
@unpublished{parra_aristizabal_2026,
  author  = {Parra, Daniel and Aristizabal, Sophia},
  title   = {Coding open-ended responses with large language models: Evidence from three economic experiments},
  year    = {2026},
  month   = {5},
  note    = {Available at SSRN: \url{https://ssrn.com/abstract=6805398}},
}
```
