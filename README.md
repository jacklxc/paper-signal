# paper-signal

🌐 **English** | [中文](README.zh.md) | [日本語](README.ja.md)

An **attention-first** literature discovery pipeline and local web dashboard for researchers. Instead of dumping dozens of keyword-matched papers into your inbox every day, `paper-signal` separates **topic relevance** from **true read value** — surfacing at most **0–3 `must_read` papers** plus concise cross-paper **macro learnings**, while archiving everything else cleanly in SQLite.

Decoupled from any single LLM vendor or agent framework: run it with a local model (llama.cpp / NInfer / Ollama / vLLM), automatic cloud fallback (e.g. Meta Muse Ember via Responses API), plain `cron`/`launchd`, or an agent orchestrator.

## Key Features

- **3 Discovery Axes + Living Dossiers**
  - `daily` — **Frontier Radar**: recent preprints & newly published conference/journal papers via **arXiv + OpenAlex** (+ optional Semantic Scholar).
  - `expand` — **Citation Graph Expansion**: backward references (foundational context) & forward citations (follow-ups across different terminology).
  - `backfill` — **Historical & Venue Backfill**: top-cited landmark papers and surveys across all venues and past years.
  - `brief` — **Living Topic Dossier**: synthesizes a topic's `Foundational → Evolution → Frontier → Open Gaps` brief from your local DB.
- **Read-Value Triage (Attention Scarcity)**
  - Stage 1 strict rule screening with word-boundary matching and negative venue filtering (`avoid_venues`, e.g. `Zenodo`).
  - Stage 2 low-token batched relevance scoring (`quick_score_batch`).
  - Stage 2.5 selective **Read-Value** verdict (`must_read` / `skim` / `skip`), 1-line `learning`, 1-line blunt rationale, and cross-paper `macro_learnings`.
  - Exports a compact **Review Packet** (`.md`/`.json`) so any stronger model can review candidates and write verdicts back via `apply-verdicts` or `POST /api/verdicts`.
- **Two-Level Topic Tree Dashboard (`Research Signal Cockpit`)**
  - Collapsible hierarchy (`pillar → sub-topic`) with live rolled-up counts, `must_read` badges, 1-click feedback (`read` / `seed` / `skip`), `Learnings` tab, `Library` search, and `Idea Board`.
  - Paused topics stay in SQLite untouched (never deleted) and are hidden by default.
- **Token-Efficient & Agent-Optional**
  - One deterministic CLI replaces multi-turn agent scripts (tested in daily use with **1 tool call** and **<25K input tokens** per run).

## Quick Start

```bash
# 1. Install
git clone https://github.com/jacklxc/paper-signal.git
cd paper-signal
pip install -e ".[all]"   # installs requests + flask + pymupdf/pypdf

# 2. Configure (all personal settings stay outside the repo)
cp .env.example .env
paper-signal-profile init

# 3. Run your first discovery cycle
paper-signal daily --days 7 --max-push 3 --skip-deep-read

# 4. Launch the Research Signal Cockpit dashboard
paper-signal-dashboard --host 127.0.0.1 --port 8080
# Use --host 0.0.0.0 on a trusted LAN if you want to browse from another device.
```

> **Storage Tip (macOS):** Keep `LRA_STORAGE` on your internal APFS disk (default: `~/LiteratureReview`). Avoid placing SQLite WAL databases on external exFAT drives — macOS TCC may block background cron jobs and WAL locking is unreliable on exFAT.

## CLI Reference

```bash
# Frontier radar (daily incremental)
paper-signal daily --days 7 --sources arxiv,openalex --max-push 3 --max-deep-read 2

# Backfill foundational & survey papers across all venues for a topic
paper-signal backfill --topic coding_agent_safety --min-citations 10 --limit 25

# Expand citation graph from seed / high-score papers (backward refs + forward cites)
paper-signal expand --min-score 4 --limit-seeds 10

# Generate a living topic dossier from your local DB
paper-signal brief --topic rl_coding_agent --output ./rl_brief.md

# Import verdicts from an external/stronger LLM Review Packet
paper-signal apply-verdicts --file ./verdicts.json --source external_brain

# Database stats & quick checks
paper-signal-db stats
```

## Personalization (`~/LiteratureReview/profile/interest_profile.json`)

Every personal setting lives outside the codebase (environment variables override JSON):

```json
{
  "display_name": "Your Name",
  "role": "Applied Scientist",
  "author_aliases": ["Your Name"],
  "s2_author_ids": [],
  "paused_topics": [],
  "avoid_venues": ["Zenodo"],
  "dashboard_url": "http://localhost:8080"
}
```

## LLM Configuration

All calls route through a single OpenAI-compatible client (`paper_signal/deepseek_client.py`):

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` / `LLM_URL` | `http://127.0.0.1:5010/v1` | Primary endpoint (auto-appends `/chat/completions`) |
| `LLM_MODEL` | `qwen` | Primary model ID |
| `LLM_API_KEY` | `dummy` | Primary API key |
| `LLM_FALLBACK_BASE_URL` | `https://api.meta.ai/v1` | Fallback endpoint when primary is unreachable |
| `LLM_FALLBACK_MODEL` | `muse-ember-1.1` | Fallback model ID |
| `LLM_FALLBACK_API_MODE` | `responses` | `responses` or `chat_completions` |
| `LLM_FALLBACK_API_KEY` | *(unset)* | Fallback API key (`META_MODEL_API_KEY` also accepted) |

Legacy `DEEPSEEK_URL` / `DEEPSEEK_MODEL` / `DEEPSEEK_API_KEY` env vars remain supported as fallbacks.

## Scheduled Runs (Zero-Token Cron or Agent-Driven)

- **Zero-token (`cron` / `launchd`)**: run `paper-signal daily --days 7 --max-push 3 --slack-webhook "$LRA_SLACK_WEBHOOK"`.
- **Agent-driven**: run `paper-signal daily --skip-triage` as a pre-run script so only the compact Review Packet enters the agent's context, then let the agent judge `must_read`/`skim`/`skip` and `POST http://127.0.0.1:8080/api/verdicts`.

## License

MIT — see [LICENSE](LICENSE).
