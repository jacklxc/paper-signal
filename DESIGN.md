# Design: Hermes Paper Discovery Agent

> A continuously-running research strategist built on Hermes Agent.
> 4-stage agentic pipeline: search → rough-screen → deep-read → cross-reference → generate ideas.
> Pushes structured digests to Slack at 6am daily.

---

## 1. Architecture

```
┌─────────────────────────────────────────────────────┐
│  Hermes Agent (DeepSeek V4, 1M context)              │
│                                                     │
│  Skill: paper-discovery (v2.0)  ← 4-stage workflow  │
│                                                     │
│  Reasoning: score papers, extract insights,          │
│             cross-reference, generate ideas           │
└──────────────┬──────────────────────────────────────┘
               │ calls CLI tools via terminal()
               ▼
┌──────────────────────────────────────────────────────┐
│  literature_review_assistant/hermes/                  │
│                                                      │
│  config.py            Shared path + env var config    │
│  arxiv_search.py      arXiv API (internal)            │
│  semantic_scholar.py  S2 API (retry + backoff)       │
│  arxiv.py             CLI: arxiv search / get         │
│  scholar.py           CLI: scholar search / citations │
│  db.py                SQLite: 12 tables, 25+ commands │
│  ideas.py             Research idea pipeline          │
│  profile.py           Interest profile init / show    │
└──────────────┬───────────────────────────────────────┘
               │ reads/writes
               ▼
┌──────────────────────────────────────────────────────┐
│  ~/LiteratureReview/          │
│  ├── database/papers.db     SQLite (all metadata)     │
│  ├── papers/arxiv/          Downloaded PDFs           │
│  ├── profile/interest_profile.json                   │
│  ├── exports/digests/       Generated digests         │
│  └── notes/                 Agent notes              │
└──────────────────────────────────────────────────────┘
```

**Principle**: Agent is scientist. Python layer is pure I/O.

---

## 2. Data Model (12 tables)

### 2.1 `papers` — paper catalog

```sql
CREATE TABLE papers (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,            -- arxiv | semantic_scholar
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',
    abstract TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    published_date TEXT,
    categories TEXT NOT NULL DEFAULT '[]',
    local_path TEXT,                 -- PDF path on disk
    full_text TEXT DEFAULT '',       -- extracted full paper text
    fetched_at TEXT NOT NULL
);
```

### 2.2 `connections` — knowledge graph

```sql
CREATE TABLE connections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_a TEXT NOT NULL REFERENCES papers(id),
    paper_b TEXT NOT NULL REFERENCES papers(id),
    relation_type TEXT NOT NULL,     -- extends | contradicts | shared_method | competing_approach | same_lab | cites
    source TEXT NOT NULL,            -- s2_api | agent_synthesis
    agent_note TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(paper_a, paper_b, relation_type)
);
```

### 2.3 `assessments` — relevance scoring

```sql
CREATE TABLE assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id),
    run_id INTEGER REFERENCES runs(id),
    relevance_score INTEGER CHECK(0-5),
    relevance_rationale TEXT,
    assessed_at TEXT NOT NULL,
    UNIQUE(paper_id, run_id)
);
```

Scoring rubric (agent-internal):
- 0-1: irrelevant → skip
- 2: tangential → store, no deep-read
- 3: possibly relevant → queue deep-read
- 4: directly relevant → must deep-read
- 5: breakthrough → immediate idea generation

### 2.4 `research_ideas` — idea pipeline

```sql
CREATE TABLE research_ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'backlog',
    priority INTEGER DEFAULT 0,
    confidence TEXT DEFAULT '',
    source_paper_ids TEXT NOT NULL DEFAULT '[]',
    cross_ref_note_ids TEXT NOT NULL DEFAULT '[]',
    action_items TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

Status pipeline:
```
backlog → investigating → validated → active
              ↓              ↓
          abandoned      on_hold → abandoned
                         published
```

### 2.5-2.12 Supporting tables

- **threads** — research topic grouping (name, description, status, nesting)
- **thread_papers** — M:N link between threads and papers
- **notes** — agent memory (deep_read, cross_ref, synthesis)
- **note_papers** — papers referenced by a note
- **note_children** — tree structure for notes
- **feedback** — user signals (like, dislike, read, star)
- **runs** — per-tick audit trail

---

## 3. Agent Workflow (per cron tick)

### Stage 0: Search & Deduplicate (~30s)

```
1. Compose 3 keyword combos from profile keywords
2. Run arxiv_search for each combo (max 20 each)
3. Run scholar search (semantic, max 20)
4. For each result: paper_exists() → skip or upsert
```

### Stage 1: Rough Screening (~60s per 20 papers)

```
1. Read title + abstract of each unassessed paper
2. Score 0-5 against interest profile
3. Save assessment with 1-sentence rationale
4. Score >= 3 → queue for Stage 2
```

### Stage 2: Deep Reading (~120s per paper)

```
1. Download PDF from arXiv (curl)
2. Extract full text (pdftotext or pypdf fallback)
3. Store in papers.full_text
4. Analyze: core contribution, methodology, findings, weaknesses, relevance
5. Create note of type 'deep_read' linked to the paper
```

### Stage 3: Cross-Reference (~45s)

```
1. Load existing papers with score >= 3 and active notes
2. For each new deep-read paper, find relationships:
   - Same method, different domain → shared_method
   - Same problem, different approach → competing_approach
   - Builds on / extends → extends
   - Contradicts → contradicts
3. Create connections with agent_note
4. Create cross_ref notes where new paper interacts with existing notes
```

### Stage 4: Research Idea Pipeline (~60s)

```
1. From deep-read insights, identify new research ideas
2. Create ideas with source papers, priority, action items
3. Review existing ideas (backlog/investigating):
   - New paper validates → update to 'validated'
   - New paper contradicts → update to 'abandoned'
   - New paper extends → link + update description
4. Update action items for active ideas
```

### Delivery (~30s)

```
Compose structured markdown digest → push to Slack
```

---

## 4. Context Management

- **Compression via notes**: deep_read notes replace raw full_text for future runs
- **Smart loading**: only load last 3 runs, active threads, recent notes
- **Thread archiving**: threads with no new papers in 90 days → archived
- **Idea pipeline**: abandoned/published ideas excluded from todo list

---

## 5. Storage Layout

```
~/LiteratureReview/
├── database/
│   └── papers.db
├── papers/
│   ├── arxiv/<id>.pdf
│   └── s2/<id>.pdf
├── profile/
│   └── interest_profile.json
├── exports/
│   └── digests/<date>-digest.md
└── notes/
    ├── ideas/
    ├── threads/
    └── reviews/
```

Path resolution (from `config.py`):
1. `LRA_STORAGE` env var
2. `~/LiteratureReview` if directory exists
3. `/mnt/e/LiteratureReview` (WSL)
4. `~/LiteratureReview` (macOS fallback)

---

## 6. Cron & Delivery

```
Schedule: 0 6 * * * (daily 6am Pacific)
Skill:    paper-discovery
Workdir:  ~/LiteratureReviewAssistant
Deliver:  Slack (optional webhook / bot channel)
```

---

## 7. v2 Architecture: First-Principles, Decoupled, Multi-Venue

**Goal:** For every topic of interest, cover **all relevant work, ongoing progress, and foundational background** — across arXiv, major CS/AI/SE conferences, and domain journals (e.g., *Nuclear Fusion*, *Physics of Plasmas*) — while decoupling discovery & storage from both the LLM backend and any agent framework.

### 7.1 Decoupled LLM Endpoint
All LLM calls route through one generic OpenAI-compatible config in `config.py` / `deepseek_client.py` (default matches Hermes's local proxy):
- `LLM_BASE_URL` / `LLM_URL` (default: `http://127.0.0.1:5010/v1`)
- `LLM_MODEL` (default: `qwen`)
- `LLM_API_KEY` (default: `dummy`)
- Legacy `DEEPSEEK_*` env vars remain supported as fallback. No hardcoded secrets.

### 7.2 Three Discovery Axes (`daily_pipeline.py`)

| Axis | Command | Sources | Purpose |
|------|---------|---------|---------|
| **Frontier Radar** | `daily` | arXiv + OpenAlex (+ optional S2) | Recent preprints & newly published conference/journal papers |
| **Citation Graph** | `expand` | OpenAlex backward refs + forward cites | Trace foundational predecessors and newer follow-ups (terminology-agnostic) |
| **Historical Backfill** | `backfill` | OpenAlex (`cited_by_count:desc`) | Landmark papers & surveys from past years and non-arXiv venues |
| **Living Dossier** | `brief` | Local SQLite DB + generic LLM | Foundational → Evolution → Frontier → Open Gaps brief per topic |

### 7.3 Token & Cost Optimization
- Deterministic Python CLI (`daily_pipeline.py`) replaces ad-hoc agent-written `/tmp/stage*.py` scripts (eliminates ~50–90 tool-call loops per run).
- Tightened Stage 1 rule filter (`rules.screen_paper(..., min_score=2)`) with word-boundary matching and noisy generic keywords removed.
- Lightweight batched Stage 2 scorer (`quick_score_batch` / `quick_score_paper`) before escalating top candidates to `deep_read_agent`.
- Compact projection passed into `deep_read_agent` Step 2 instead of re-sending the entire Step 1 JSON.

### 7.4 Topic Hierarchy (`topic_map.TOPIC_TREE`)

- **Coding Agents & RL** (`pillar_coding_agents`)
  - `rl_coding_agent` · `code_intelligence` · `coding_agent_safety` · `computer_use_rl`
- **LLM Training & Eval** (`pillar_llm_core`)
  - `llm_training` · `llm_evaluation` · `nlp_representation`
- **Scientific NLP & RAG** (`pillar_sci_rag`)
  - `scientific_nlp` · `retrieval_rag` · `nlp_generation`
- **Personal & Archive** (`pillar_meta`)
  - `my_own_papers` · `ai_fusion` *(paused)* · `other_nlp_ml`
