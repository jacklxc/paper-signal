"""Deep Read Agent — multi-step paper analysis.

Replaces single-shot DeepSeek with a structured 5-step agent:
  1. Extract: core contribution, methodology, key findings
  2. Score: per-topic relevance against all 8 research threads
  3. Compare: cross-reference with existing papers in DB
  4. Ideate: generate new research ideas from this paper
  5. Store: write structured data + deep_read note to DB

Each step gets the previous step's output as context.
"""

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from . import db as _db
from . import rules
from . import ideas as _ideas
from . import topic_map as _topic_map
from . import deepseek_client as _llm


def _call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 2048) -> dict:
    """Single LLM call — delegates to unified client."""
    return _llm.call_llm(system_prompt, user_prompt, max_tokens)


# ── Step 1: Extract ──────────────────────────────────────────────────────────

STEP1_SYSTEM = """You are a research paper analyst. Extract structured information from this paper.
Score relevance against ALL active topics in the schema. Return ONLY valid JSON, no explanation."""

STEP1_PROMPT = """Read this paper and extract:

{
  "title": "exact paper title",
  "authors": ["Name1", "Name2", ...],
  "year": "2024",
  "core_contribution": "the SINGLE most important novel contribution (2-3 sentences). What problem does it solve and how?",
  "methodology": "detailed description of the method/approach/training pipeline (3-5 sentences)",
  "key_findings": ["finding 1 with specific numbers/results", "finding 2", "finding 3"],
  "keywords": ["keyword1", "keyword2", ...],
  "models_used": ["GPT-4", "BERT", ...],
  "methods_used": ["RLHF", "GRPO", "SFT", ...],
  "datasets_used": ["SWE-bench", "MMLU", ...],
  "strengths": ["what's well done"],
  "weaknesses": ["what's missing or could be better"],
  "abstract_short": "1-sentence elevator pitch",
  "topic_scores": {
    "scientific_nlp": 0-5,
    "rl_coding_agent": 0-5,
    "llm_training": 0-5,
    "code_intelligence": 0-5,
    "retrieval_rag": 0-5,
    "llm_evaluation": 0-5,
    "nlp_generation": 0-5,
    "nlp_representation": 0-5,
    "ai_fusion": 0-5
  },
  "primary_topic": "best matching topic key",
  "primary_score": 0-5,
  "relevance_rationale": "why this matters to the researcher (2-3 sentences)"
}

IMPORTANT:
- Be specific. "Uses transformer architecture with GRPO training on SWE-bench to achieve 45.6% pass@1" not "improves code generation"
- key_findings MUST include numbers/results where available
- models_used = specific LM names (GPT-4, LLaMA-3, DeepSeek-V3, etc.)
- methods_used = specific techniques (GRPO, PPO, DPO, SFT, retrieval, etc.)
- datasets_used = specific benchmark names
- Score honestly per topic. A summarization paper = 4-5 scientific_nlp, 0 rl_coding_agent. Don't inflate.

Paper text:"""


# ── Step 2: Score ────────────────────────────────────────────────────────────

STEP2_SYSTEM = """You score a paper's relevance to the researcher's research.
the researcher works on: (1) scientific document NLP, (2) RL for coding agents,
(3) LLM training/alignment, (4) code intelligence, (5) RAG/retrieval,
(6) LLM evaluation, (7) NLP generation, (8) NLP representation,
(9) AI for magnetic confinement fusion (plasma, tokamak, fusion).
Return ONLY valid JSON."""

STEP2_PROMPT = """Given this paper analysis, score relevance 0-5 for EACH topic.

Paper analysis:
{extraction}

Return:
{{
  "topic_scores": {{
    "scientific_nlp": 0-5,
    "rl_coding_agent": 0-5,
    "llm_training": 0-5,
    "code_intelligence": 0-5,
    "retrieval_rag": 0-5,
    "llm_evaluation": 0-5,
    "nlp_generation": 0-5,
    "nlp_representation": 0-5,
    "ai_fusion": 0-5
  }},
  "primary_topic": "best matching topic key",
  "primary_score": 0-5,
  "relevance_rationale": "why this matters to the researcher (2-3 sentences, considering ALL his topics)"
}}

Scoring guide:
5 = directly about this topic, core contribution IS this topic
4 = highly relevant, major component
3 = tangentially relevant
2 = mentions but not focus
1 = barely related
0 = completely unrelated

IMPORTANT: A paper about scientific summarization should be 4-5 for scientific_nlp and 0 for rl_coding_agent. Don't inflate scores for unrelated topics."""


# ── Step 3: Compare ──────────────────────────────────────────────────────────

STEP3_SYSTEM = """You are comparing a new paper against existing papers in a research database.
Find connections: shared methods, competing approaches, extensions, contradictions.
Return ONLY valid JSON."""

STEP3_PROMPT = """New paper:
{extraction}
Primary topic: {primary_topic}

Existing papers in the database (top matches by topic):
{existing_papers}

Find relationships between the new paper and these existing papers. For each relationship, specify:
- paper_id of the existing paper
- relation_type: one of [extends, contradicts, shared_method, competing_approach, same_lab]
- note: 1 sentence explaining the connection

Return:
{{
  "connections": [
    {{"existing_paper_id": "2607.12345", "relation_type": "extends", "note": "Builds on the reward modeling approach from this paper"}},
    ...
  ],
  "synthesis": "2-3 sentence synthesis of how this paper fits into the existing literature"
}}

Only include connections you're confident about. If no clear connection, return empty list."""


# ── Step 4: Ideate ───────────────────────────────────────────────────────────

STEP4_SYSTEM = """You generate research ideas inspired by a paper.
the researcher is an NLP researcher working on RL for coding agents
and scientific document NLP. Return ONLY valid JSON."""

STEP4_PROMPT = """Paper:
{extraction}

Relevance: {rationale}

Existing research ideas in the researcher's pipeline:
{existing_ideas}

Generate 1-3 concrete research ideas inspired by this paper. Each idea should be:
- Specific and actionable ("Build X using Y to achieve Z")
- Grounded in this paper's findings
- Novel relative to existing ideas

Return:
{{
  "ideas": [
    {{
      "title": "Build X using Y for Z",
      "description": "2-3 sentence description of what to do and why",
      "priority": 1-5 (how promising),
      "confidence": "low/medium/high",
      "action_items": ["specific action 1", "specific action 2"]
    }}
  ]
}}

If this paper doesn't inspire any new ideas, return empty ideas array."""


# ── Step 5: Store ────────────────────────────────────────────────────────────

# (writes to DB — no LLM call needed)


# ── Agent runner ──────────────────────────────────────────────────────────────

def deep_read(paper_text: str, s2_data: Optional[dict] = None, conn=None, is_seed: int = 0) -> dict:
    """Run the full deep read agent on a paper.

    Args:
        paper_text: full PDF text
        s2_data: S2 metadata dict (from get_s2_structured)
        conn: existing DB connection (optional)
        is_seed: 1 if seed paper, 0 if discovered

    Returns:
        dict with all analysis results + paper_id
    """
    if not _llm.DEEPSEEK_API_KEY:
        return {"error": "DEEPSEEK_API_KEY not set"}

    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    try:
        # ── T3: Pre-spend dedup — check if we already deep-read this paper ──
        # NOTE: Only skip if the existing entry was already fully analyzed
        # (deep_read_agent / seed_import / non-stage2 metadata). Stage 2 quick-score
        # entries (pipeline_stage='stage2_quick_score') must NOT block Stage 3 deep
        # reads — the deep read upgrades the same entry with notes/ideas/connections.
        def _should_skip(pid):
            row = conn.execute("SELECT source, metadata FROM papers WHERE id = ?", (pid,)).fetchone()
            if not row:
                return False
            if row["source"] in ("deep_read_agent", "seed_import"):
                return True
            try:
                meta = json.loads(row["metadata"] or "{}")
            except Exception:
                meta = {}
            return meta.get("pipeline_stage") != "stage2_quick_score"

        if s2_data:
            arxiv_id = s2_data.get("arxiv_id")
            if arxiv_id and _db.paper_exists(conn, arxiv_id) and _should_skip(arxiv_id):
                print(f"[Agent] ⊘ Already deep-read as {arxiv_id}, skipping", file=sys.stderr)
                return {"paper_id": arxiv_id, "score": 0, "topic": "", "ideas": 0, "dedup": True}
            s2_id = s2_data.get("s2_id")
            if s2_id and _db.paper_exists(conn, s2_id) and _should_skip(s2_id):
                print(f"[Agent] ⊘ Already deep-read as {s2_id}, skipping", file=sys.stderr)
                return {"paper_id": s2_id, "score": 0, "topic": "", "ideas": 0, "dedup": True}
        # Title-based dedup before spending
        title_from_s2 = s2_data.get("title", "") if s2_data else ""
        title_for_dedup = title_from_s2 or paper_text[:200]
        existing = rules.dedup_lookup(conn, title=title_for_dedup[:200])
        if existing and _should_skip(existing):
            print(f"[Agent] ⊘ Title-match dedup → {existing}, skipping deep read", file=sys.stderr)
            return {"paper_id": existing, "score": 0, "topic": "", "ideas": 0, "dedup": True}

        # ── T1: Feed key sections, not full text ──
        from .import_seed import extract_key_sections
        paper_text_trunc = extract_key_sections(paper_text, 8000)

        # ── Step 1: Extract + Score (merged — T2 optimization) ──
        print("[Agent] Step 1/4: Extract & Score...", file=sys.stderr)
        extraction = _call_llm(STEP1_SYSTEM, STEP1_PROMPT + "\n\n" + paper_text_trunc, max_tokens=2560)

        # Merge with S2 for factual fields
        if s2_data:
            extraction["title"] = s2_data.get("title") or extraction.get("title", "")
            extraction["authors"] = s2_data.get("authors") or extraction.get("authors", [])
            extraction["year"] = s2_data.get("year") or extraction.get("year", "")

        # Score within the same extraction call by asking the model for topic_scores inline
        # The prompt already asks for topic_scores — ensure the model returns them
        scoring = extraction  # extraction dict now doubles as scoring dict (topic_scores etc.)

        # ── Step 2: Compare + Ideate (merged — T2 optimization, compact projection) ──
        print("[Agent] Step 2/4: Compare & Ideate...", file=sys.stderr)
        existing = _get_existing_papers(conn, scoring.get("primary_topic", ""))
        existing_ideas = _get_existing_ideas(conn)

        compact_extraction = {
            "title": extraction.get("title", ""),
            "core_contribution": extraction.get("core_contribution", ""),
            "methodology": extraction.get("methodology", ""),
            "key_findings": (extraction.get("key_findings") or [])[:4],
            "methods_used": extraction.get("methods_used", []),
            "datasets_used": extraction.get("datasets_used", []),
            "keywords": (extraction.get("keywords") or [])[:8],
        }

        # Merged compare+ideate prompt
        cmp_ideate_prompt = f"""Given this paper analysis, do TWO things:
1. Compare against existing papers
2. Generate research ideas

Paper analysis:
{json.dumps(compact_extraction, ensure_ascii=False)}

Primary topic: {scoring.get("primary_topic", "")}
Relevance rationale: {scoring.get("relevance_rationale", "")}

Existing papers in the database (top matches by topic):
{existing or '(none)'}

Existing research ideas (don't duplicate):
{existing_ideas}

Return JSON:
{{
  "connections": [
    {{"existing_paper_id": "2607.12345", "relation_type": "extends", "note": "Builds on..."}}
  ],
  "synthesis": "2-3 sentence synthesis of how this paper fits into existing literature",
  "ideas": [
    {{
      "title": "Build X using Y for Z",
      "description": "2-3 sentences",
      "priority": 1-5,
      "confidence": "low/medium/high",
      "action_items": ["step 1", "step 2"]
    }}
  ]
}}

Connection types: extends, contradicts, shared_method, competing_approach, same_lab.
Only include confident connections. Empty list if none.
If no novel ideas, return empty ideas array."""

        cmp_ideate = _call_llm(
            "You compare a new paper against existing ones and generate research ideas. Return ONLY valid JSON.",
            cmp_ideate_prompt,
            max_tokens=2048,
        )
        comparison = {"connections": cmp_ideate.get("connections", []),
                       "synthesis": cmp_ideate.get("synthesis", "")}
        ideation = {"ideas": cmp_ideate.get("ideas", [])}

        # ── Step 3/4: Store ──
        print("[Agent] Step 3/4: Storing...", file=sys.stderr)
        result = _store_results(conn, extraction, scoring, comparison, ideation, s2_data, is_seed)

        if own_conn:
            conn.commit()
            conn.close()

        print(f"[Agent] Done — score: {scoring.get('primary_score', 0)}, ideas: {len(ideation.get('ideas', []))}", file=sys.stderr)
        return result

    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(f"[Agent] Error: {e}", file=sys.stderr)
        if own_conn and conn:
            try:
                conn.rollback()
                conn.close()
            except Exception:
                pass
        return {"error": str(e)}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_existing_papers(conn, primary_topic: str, limit: int = 15) -> str:
    """Get relevant existing papers for comparison."""
    thread_name = _topic_map.topic_key_to_name(primary_topic)
    rows = conn.execute("""
        SELECT p.id, p.title,
               json_extract(p.metadata, '$.core_contribution') as contribution
        FROM papers p
        JOIN thread_papers tp ON p.id = tp.paper_id
        JOIN threads t ON t.id = tp.thread_id
        WHERE t.name = ?
        ORDER BY p.fetched_at DESC
        LIMIT ?
    """, (thread_name, limit)).fetchall()

    if not rows:
        return ""

    lines = []
    for r in rows:
        contrib = r["contribution"] or ""
        lines.append(f"  [{r['id']}] {r['title']}\n    {contrib[:200]}")
    return "\n".join(lines)


def _get_existing_ideas(conn, limit: int = 10) -> str:
    """Get existing research ideas."""
    rows = conn.execute(
        "SELECT title, description, status, priority FROM research_ideas WHERE status NOT IN ('abandoned', 'published') ORDER BY priority DESC LIMIT ?",
        (limit,),
    ).fetchall()
    if not rows:
        return "(none)"

    lines = []
    for r in rows:
        lines.append(f"  [{r['status']}] P{r['priority']} {r['title']}: {r['description'][:150]}")
    return "\n".join(lines)


def _store_results(conn, extraction: dict, scoring: dict, comparison: dict,
                   ideation: dict, s2_data: Optional[dict] = None,
                   is_seed: int = 0) -> dict:
    """Store all agent results to DB. Returns paper_id."""
    title = extraction.get("title", "")
    authors = extraction.get("authors", [])
    year = extraction.get("year", "")

    # Generate paper_id from arXiv or hash
    arxiv_id = s2_data.get("arxiv_id") if s2_data else None
    arxiv_from_title = rules.canonical_arxiv_id(title)
    if arxiv_from_title and _db.paper_exists(conn, arxiv_from_title):
        paper_id = arxiv_from_title
    else:
        paper_id = arxiv_id or f"seed-{hashlib.sha1(title.strip().lower().encode()).hexdigest()[:12]}"

    # Upsert paper
    from . import semantic_scholar
    paper = {
        "id": paper_id,
        "source": "deep_read_agent",
        "title": title,
        "authors": authors,
        "abstract": extraction.get("abstract_short", "")[:2000],
        "url": s2_data.get("url", "") if s2_data else "",
        "published_date": s2_data.get("published_date") if s2_data else (f"{year}-01-01" if year else None),
        "categories": extraction.get("keywords", []),
        "full_text": "",
        "metadata": json.dumps({
            "core_contribution": extraction.get("core_contribution", ""),
            "methodology": extraction.get("methodology", ""),
            "key_findings": extraction.get("key_findings", []),
            "strengths": extraction.get("strengths", []),
            "weaknesses": extraction.get("weaknesses", []),
            "connections_to_own_work": scoring.get("relevance_rationale", ""),
            "abstract_short": extraction.get("abstract_short", ""),
            "is_own_paper": rules.is_own_paper(authors),
            
            "arxiv_id": arxiv_id,
            "year": year,
            "s2_citations": s2_data.get("citation_count", 0) if s2_data else 0,
            "s2_venue": s2_data.get("venue", "") if s2_data else "",
            "synthesis": comparison.get("synthesis", ""),
        }),
        "is_seed": is_seed,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    if not _db.paper_exists(conn, paper_id):
        _db.upsert_paper(conn, paper)

    # Per-topic scores (canonical scoring — paper_topic_scores is the sole scoring table)
    topic_scores = scoring.get("topic_scores", {})
    if topic_scores:
        _db.save_topic_scores(conn, paper_id, topic_scores)

    # Authors
    _db.save_authors(conn, paper_id, authors)

    # Tags
    _db.save_tags(conn, paper_id, {
        "model": extraction.get("models_used", []),
        "method": extraction.get("methods_used", []),
        "dataset": extraction.get("datasets_used", []),
    })

    # Deep read note
    note = f"""## Deep Read Analysis: {title}

**Primary Topic:** {scoring.get('primary_topic', '').replace('_', ' ').title()} (score: {scoring.get('primary_score', 0)})

**Core Contribution:**
{extraction.get('core_contribution', '')}

**Methodology:**
{extraction.get('methodology', '')}

**Key Findings:**
{chr(10).join(f'- {f}' for f in extraction.get('key_findings', []))}

**Per-Topic Scores:**
{chr(10).join(f'  - {k}: {v}' for k, v in (topic_scores or {}).items() if v)}

**Relevance Rationale:**
{scoring.get('relevance_rationale', '')}

**Synthesis (vs existing papers):**
{comparison.get('synthesis', '')}

**Strengths:**
{chr(10).join(f'- {s}' for s in extraction.get('strengths', []))}

**Weaknesses:**
{chr(10).join(f'- {w}' for w in extraction.get('weaknesses', []))}
"""
    _db.create_note(conn, "deep_read", note, "final")
    note_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    _db.link_note_paper(conn, note_id, paper_id)

    # Connections
    for c in comparison.get("connections", []):
        try:
            _db.add_connection(conn, paper_id, c["existing_paper_id"],
                              c["relation_type"], "agent", c.get("note", ""))
        except Exception as exc:
            print(f"[Agent] Connection save failed: {exc}", file=sys.stderr)

    # Threads
    thread_keys = rules.classify_threads(
        f"{title} {' '.join(extraction.get('keywords', []))} {extraction.get('methodology', '')}"
    )
    for tk in thread_keys:
        try:
            thread_name = rules.THREAD_TAXONOMY.get(tk, rules.THREAD_TAXONOMY["other_nlp_ml"])["name"]
            row = conn.execute("SELECT id FROM threads WHERE name = ?", (thread_name,)).fetchone()
            if not row:
                now = datetime.now(timezone.utc).isoformat()
                cursor = conn.execute(
                    "INSERT INTO threads (name, description, status, created_at, updated_at) VALUES (?, ?, 'active', ?, ?)",
                    (thread_name, rules.THREAD_TAXONOMY.get(tk, {}).get("description", ""), now, now),
                )
                thread_id = cursor.lastrowid
            else:
                thread_id = row["id"]
            _db.link_thread(conn, thread_id, paper_id)
        except Exception as exc:
            print(f"[Agent] Thread link failed: {exc}", file=sys.stderr)

    # Research ideas
    for idea in ideation.get("ideas", []):
        try:
            _ideas.create_idea(
                title=idea["title"],
                description=idea.get("description", ""),
                status="backlog",
                priority=idea.get("priority", 3),
                confidence=idea.get("confidence", "medium"),
                source_paper_ids=[paper_id],
                action_items=idea.get("action_items", []),
                conn=conn,
            )
        except Exception as exc:
            print(f"[Agent] Idea creation failed: {exc}", file=sys.stderr)

    return {"paper_id": paper_id, "score": scoring.get("primary_score", 0),
            "topic": scoring.get("primary_topic", ""), "ideas": len(ideation.get("ideas", []))}
