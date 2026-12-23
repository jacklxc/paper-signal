"""Seed paper import — scan Google Drive directories, extract text, analyze via DeepSeek.

Bulk imports every PDF from the user's paper collections as seed papers.
Each paper gets: full text extraction → DeepSeek V4 Flash analysis → stored in DB.
Papers are auto-categorized into research threads (threads) based on topic.

Also provides a file watcher for the papers/ directory.

Usage:
    python -m paper_signal.import_seed scan --source phd       # PhD Research
    python -m paper_signal.import_seed scan --source papers    # papers/
    python -m paper_signal.import_seed watch                   # file watcher
"""

import json
import os
import re
import sys
import time
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
from pypdf import PdfReader

from . import db as _db
from . import config as _config
from . import rules  # deterministic classification, no LLM needed

# ── Paths ─────────────────────────────────────────────────────────────────────

_DEFAULT_SEED_DIR = os.path.expanduser("~/Papers")
SOURCE_DIRS = {
    "phd": os.environ.get("LRA_SEED_PHD_DIR", os.path.join(_DEFAULT_SEED_DIR, "phd")),
    "papers": os.environ.get("LRA_SEED_PAPERS_DIR", _DEFAULT_SEED_DIR),
}

# ── Research Thread Taxonomy ─────────────────────────────────────────────────

# Now in rules.py — use rules.classify_threads, rules.extract_known_tags, etc.
RESEARCH_THREADS = rules.THREAD_TAXONOMY
extract_arxiv_id = rules.extract_arxiv_id


def _match_paper_to_threads(analysis: dict, paper_text: str) -> list[str]:
    """Wrapper: combine analysis signals into text for rule-based classification."""
    signals = f"{analysis.get('title','')} {' '.join(analysis.get('keywords',[]))} "
    signals += f"{analysis.get('methodology','')} {analysis.get('suggested_thread','')} "
    signals += paper_text[:3000]
    return rules.classify_threads(signals)

def _ensure_thread(conn, thread_key: str) -> int:
    """Get or create a research thread by key. Returns thread_id."""
    thread_info = RESEARCH_THREADS.get(thread_key, RESEARCH_THREADS["other_nlp_ml"])
    name = thread_info["name"]

    row = conn.execute(
        "SELECT id FROM threads WHERE name = ?", (name,)
    ).fetchone()
    if row:
        return row["id"]

    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """INSERT INTO threads (name, description, status, created_at, updated_at)
           VALUES (?, ?, 'active', ?, ?)""",
        (name, thread_info["description"], now, now),
    )
    return cursor.lastrowid

from . import deepseek_client as _llm


def _call_deepseek(text: str, max_tokens: int = 1536) -> dict:
    """Call DeepSeek API — delegates to unified client.
    Default max_tokens=1536 for low-signal papers (was 4096)."""
    return _llm.analyze_paper(text, max_tokens=max_tokens)


# ── PDF extraction ────────────────────────────────────────────────────────────

def extract_pdf_text(filepath: str) -> Optional[str]:
    """Extract full text from a PDF. Uses pymupdf (fitz) which handles scanned PDFs.
    Falls back to pypdf for compatibility. Returns None on failure."""
    # Primary: pymupdf — handles text + image-based PDFs
    try:
        import fitz
        doc = fitz.open(filepath)
        text_parts = []
        for page in doc:
            t = page.get_text()
            if t and t.strip():
                text_parts.append(t)
        doc.close()
        text = "\n\n".join(text_parts).strip()
        if len(text) > 100:
            return text
        # pymupdf got text but very little — might be image-heavy, try OCR?
    except Exception:
        pass

    # Fallback: pypdf
    try:
        reader = PdfReader(filepath)
        text_parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
        text = "\n\n".join(text_parts).strip()
        if len(text) > 100:
            return text
    except Exception:
        pass

    print(f"[PDF] Failed to extract text: {filepath}", file=sys.stderr)
    return None


def extract_key_sections(full_text: str, max_chars: int = 8000) -> str:
    """Extract key sections (abstract + intro + conclusion) to reduce DeepSeek tokens.
    Falls back to first + last chunks if sections can't be identified.
    """
    text = full_text.strip()
    if len(text) <= max_chars:
        return text

    # Try to find abstract, introduction, conclusion
    result_parts = []
    lower = text.lower()

    # Abstract
    for marker in ["abstract", "a b s t r a c t"]:
        idx = lower.find(marker)
        if idx >= 0:
            # Take ~2000 chars after abstract
            end = min(idx + 2000, len(text))
            result_parts.append(text[idx:end])
            break

    # Introduction
    for marker in ["\n1. introduction", "\n1 introduction", "\ni. introduction",
                   "\nintroduction\n", "\n1. intro"]:
        idx = lower.find(marker)
        if idx >= 0:
            end = min(idx + 3000, len(text))
            result_parts.append(text[idx:end])
            break

    # Conclusion
    for marker in ["\nconclusion", "\nconclusions", "\n6. conclusion",
                   "\n7. conclusion", "\n8. conclusion", "\n5. conclusion",
                   "\nsummary", "\nfinal remarks"]:
        idx = lower.rfind(marker)
        if idx >= 0:
            end = min(idx + 2000, len(text))
            result_parts.append(text[idx:end])
            break

    if not result_parts:
        # Fallback: first 4000 + last 3000 chars
        result_parts.append(text[:4000])
        result_parts.append(text[-3000:])

    return "\n\n...\n\n".join(result_parts)[:max_chars]


def extract_arxiv_id(text: str, filename: str) -> Optional[str]:
    """Try to find an arXiv ID in filename or text. Delegates to rules.canonical_arxiv_id."""
    aid = rules.canonical_arxiv_id(filename)
    if aid:
        return aid
    return rules.canonical_arxiv_id(text[:2000])


# ── Import logic ──────────────────────────────────────────────────────────────

def _file_hash(filepath: str) -> str:
    """SHA256 of file for deduplication. Falls back to filename hash if file is a Google Drive placeholder."""
    h = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError as e:
        # Google Drive Files On-Demand placeholders return EAGAIN on read
        print(f"    ⚠ File read error ({e}), using filename-based hash", file=sys.stderr)
        h.update(os.path.basename(filepath).encode())
        h.update(str(os.path.getmtime(filepath)).encode())
        return h.hexdigest()


def import_paper(filepath: str, source_dir: str, conn=None) -> Optional[str]:
    """Import a single PDF: extract → analyze → store. Returns paper_id or None."""
    if conn is None:
        conn = _db.get_connection()
        own_conn = True
    else:
        own_conn = False

    try:
        filename = os.path.basename(filepath)
        print(f"  [{source_dir[:6]}] {filename[:60]}", file=sys.stderr)

        # ── Fast dedup BEFORE any heavy work ──
        fhash = _file_hash(filepath)

        # SHA256 check
        existing = conn.execute(
            "SELECT id FROM papers WHERE json_extract(metadata, '$.file_hash') = ?", (fhash,)
        ).fetchone()
        if existing:
            print(f"    ⊘ Already imported (file hash match: {existing['id']})", file=sys.stderr)
            return existing["id"]

        # arXiv ID from filename (no text extraction needed)
        arxiv_id = re.search(r"(\d{4}\.\d{4,5})", filename)
        if arxiv_id:
            arxiv_id = arxiv_id.group(1)
            if _db.paper_exists(conn, arxiv_id):
                print(f"    ⊘ Already in DB as {arxiv_id}", file=sys.stderr)
                return arxiv_id

        # Title-based dedup: S6 fix — require full normalized-title match + check arXiv ID.
        # Never let a title-prefix collision suppress a paper with a different arXiv ID.
        clean_name = re.sub(r'\.pdf$', '', filename, flags=re.I)
        clean_name = re.sub(r'[_\-\d]+$', '', clean_name).strip()
        if len(clean_name) > 15:
            norm = rules._normalize_title(clean_name)
            if len(norm) > 15:
                titles = conn.execute(
                    "SELECT id, title FROM papers WHERE LENGTH(title) > 10"
                ).fetchall()
                for t in titles:
                    norm_title = rules._normalize_title(t["title"] or "")
                    if norm and norm_title and norm == norm_title:
                        # S6: Check arXiv ID — if we have one and it differs, don't suppress
                        existing_arxiv = rules.canonical_arxiv_id(t["id"])
                        if arxiv_id and existing_arxiv and arxiv_id != existing_arxiv:
                            continue
                        print(f"    ⊘ Title match: {t['id']} ({t['title'][:40]})", file=sys.stderr)
                        return t["id"]

        # ── Only now: extract text ──
        text = extract_pdf_text(filepath)
        if not text:
            print(f"    ✗ No text extracted", file=sys.stderr)
            return None

        print(f"    ✓ Text: {len(text)} chars", file=sys.stderr)

        # ── S2 structured metadata ──
        s2_data = None
        if arxiv_id:
            try:
                from . import semantic_scholar as s2
                s2_data = s2.get_s2_structured(arxiv_id)
                if s2_data and s2_data.get("title"):
                    print(f"    S2: ✓ Found (citations: {s2_data.get('citation_count', 0)})", file=sys.stderr)
            except Exception as e:
                print(f"    S2: ✗ {e}", file=sys.stderr)

        # Merge S2 data
        s2_title = s2_data.get("title", "") if s2_data else ""
        s2_authors = s2_data.get("authors", []) if s2_data else []
        s2_year = s2_data.get("year", "") if s2_data else ""
        s2_abstract = s2_data.get("abstract", "") if s2_data else ""
        s2_url = s2_data.get("url", "") if s2_data else ""

        # ── DeepSeek analysis ── (only if needed)
        # Pre-score: if NO rule signals match, skip DeepSeek to save tokens
        rule_scores = rules.estimate_topic_scores(text[:10000])
        max_rule_score = max(rule_scores.values()) if rule_scores else 0
        rule_tags = rules.extract_known_tags(text)

        if max_rule_score >= 1 or len(text) < 500:
            paper_id_fallback = arxiv_id or f"seed-{fhash[:12]}"
            if max_rule_score >= 3:
                print(f"    → Deep Read Agent ({len(text)} chars, rule score {max_rule_score})...", file=sys.stderr)
                from . import deep_read_agent
                result = deep_read_agent.deep_read(text, s2_data, conn)
                if "error" in result:
                    print(f"    ✗ Agent: {result['error']}", file=sys.stderr)
                    return None
                pid = result.get("paper_id", paper_id_fallback)
                conn.commit()  # deep_read doesn't commit when conn is passed in
                print(f"    ✓ Agent: score {result.get('score','?')}, {result.get('ideas',0)} ideas", file=sys.stderr)
                return pid
            else:
                print(f"    → Single-shot (rule score {max_rule_score})...", file=sys.stderr)
                # T4: Use key sections (8K chars) instead of raw 30K, lower max_tokens to 1536
                key_text = extract_key_sections(text, 8000)
                analysis = _call_deepseek(key_text, max_tokens=1536)
                if "error" not in analysis:
                    _store_single_shot(conn, analysis, text, s2_data, filepath, fhash, arxiv_id)
                return None
        elif s2_data and s2_data.get("published_date"):
            # S3: Recency bypass — recently published papers get single-shot scoring
            # even if rule-score is zero (new terminology/kimi-k3 problem)
            pub_date = s2_data["published_date"]
            try:
                pub_dt = datetime.fromisoformat(pub_date.replace("Z", "+00:00"))
                from datetime import timedelta
                cutoff = datetime.now(timezone.utc) - timedelta(days=90)
                if pub_dt >= cutoff:
                    print(f"    → Recency bypass (published {pub_date}, rule score {max_rule_score})...", file=sys.stderr)
                    key_text = extract_key_sections(text, 8000)
                    analysis = _call_deepseek(key_text, max_tokens=1536)
                    if "error" not in analysis:
                        _store_single_shot(conn, analysis, text, s2_data, filepath, fhash, arxiv_id)
                    return None
            except (ValueError, TypeError):
                pass
            # Fall through to rules-only
            print(f"    → Rules-only (no topic keywords, skipping DeepSeek)", file=sys.stderr)
            # ... rest of rules-only path
            analysis = {
                "title": s2_title or filename,
                "authors": s2_authors,
                "year": s2_year,
                "keywords": [],
                "core_contribution": "",
                "methodology": "",
                "key_findings": [],
                "strengths": [],
                "weaknesses": [],
                "relevance_rationale": f"Rule-based: max score {max_rule_score}",
                "topic_scores": rule_scores,
                "primary_topic": max(rule_scores, key=rule_scores.get) if rule_scores else "other_nlp_ml",
                "primary_topic_score": max_rule_score,
                "models_used": rule_tags.get("model", []),
                "methods_used": rule_tags.get("method", []),
                "datasets_used": rule_tags.get("dataset", []),
                "is_own_paper": False,
                "connections_to_own_work": "",
                "suggested_thread": "",
                "abstract_short": text[:200],
            }
        if "error" in analysis:
            print(f"    ✗ API error: {analysis['error']}", file=sys.stderr)
            return None

        title = analysis.get("title", filename)
        paper_id = arxiv_id or analysis.get("arxiv_id") or f"seed-{fhash[:12]}"

        # Prefer S2 for factual metadata; DeepSeek for analysis
        final_title = s2_title or title
        final_authors = s2_authors or analysis.get("authors", [])
        final_year = s2_year or analysis.get("year", "")
        final_abstract = s2_abstract or text[:2000]
        final_url = s2_url or (f"https://arxiv.org/abs/{paper_id}" if arxiv_id else "")

        # Check existence — multi-level dedup
        if _db.paper_exists(conn, paper_id):
            print(f"    ⊘ Already in DB as {paper_id}", file=sys.stderr)
            return paper_id

        # SHA256 dedup: same file already imported?
        existing = conn.execute(
            "SELECT id FROM papers WHERE json_extract(metadata, '$.file_hash') = ?", (fhash,)
        ).fetchone()
        if existing:
            print(f"    ⊘ Same file already as {existing['id']}", file=sys.stderr)
            return existing["id"]

        # Title dedup: S6 fix — require full normalized-title match + check arXiv ID before collapsing.
        # Never let a title-prefix collision suppress a paper with a different arXiv ID.
        if final_title:
            norm_new = rules._normalize_title(final_title)
            if len(norm_new) > 15:
                titles = conn.execute(
                    "SELECT id, title FROM papers WHERE LENGTH(title) > 10"
                ).fetchall()
                for t in titles:
                    norm_existing = rules._normalize_title(t["title"] or "")
                    if norm_new == norm_existing:
                        # S6: Check arXiv ID — if different, DON'T suppress
                        existing_arxiv = rules.canonical_arxiv_id(t["id"])
                        if arxiv_id and existing_arxiv and arxiv_id != existing_arxiv:
                            continue  # Different arXiv ID — don't suppress
                        print(f"    ⊘ Title match: {t['id']} ({t['title'][:40]})", file=sys.stderr)
                        return t["id"]

        # Use S2's real publication date if available, otherwise fall back to year string
        published_date = s2_data.get("published_date") if s2_data else None
        if not published_date:
            published_date = final_year if final_year else None

        # Insert paper
        paper = {
            "id": paper_id,
            "source": "seed_import",
            "title": final_title,
            "authors": final_authors,
            "abstract": final_abstract,
            "url": final_url,
            "published_date": published_date,
            "categories": analysis.get("keywords", []),
            "local_path": filepath,
            "full_text": text,
            "metadata": json.dumps({
                "core_contribution": analysis.get("core_contribution", ""),
                "methodology": analysis.get("methodology", ""),
                "key_findings": analysis.get("key_findings", []),
                "strengths": analysis.get("strengths", []),
                "weaknesses": analysis.get("weaknesses", []),
                "connections_to_own_work": analysis.get("connections_to_own_work", ""),
                "abstract_short": analysis.get("abstract_short", ""),
                "suggested_thread": analysis.get("suggested_thread", ""),
                "is_own_paper": analysis.get("is_own_paper", False),
                "arxiv_id": analysis.get("arxiv_id"),
                "year": analysis.get("year"),
                "s2_citations": s2_data.get("citation_count", 0) if s2_data else 0,
                "s2_venue": s2_data.get("venue", "") if s2_data else "",
                "s2_fields": s2_data.get("fields_of_study", []) if s2_data else [],
                "file_hash": fhash,
            }),
            "is_seed": 1,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        _db.upsert_paper(conn, paper)

        # Score — use primary_topic_score
        topic_scores = analysis.get("topic_scores", {})
        primary_topic = analysis.get("primary_topic", "other_nlp_ml")
        primary_score = analysis.get("primary_topic_score", 0)
        # Also store the old single score for backward compat
        score = primary_score

        # Store per-topic scores in assessment rationale for later retrieval
        score_detail = json.dumps(topic_scores) if topic_scores else "{}"
        rationale_full = f"[topic: {primary_topic}] {analysis.get('relevance_rationale', '')}\n{score_detail}"
        _db.save_assessment(conn, paper_id, score, rationale_full[:500])

        # Deep read note
        note_content = f"""## Deep Read Analysis: {title}

**Primary Topic:** {primary_topic.replace('_', ' ').title()} (score: {primary_score})

**Core Contribution:** {analysis.get('core_contribution', '')}

**Methodology:** {analysis.get('methodology', '')}

**Key Findings:**
{chr(10).join(f'- {f}' for f in analysis.get('key_findings', []))}

**Relevance:** {analysis.get('relevance_rationale', '')}

**Connection to the researcher's Work:** {analysis.get('connections_to_own_work', '')}

**Per-Topic Scores:**
{chr(10).join(f'  - {k}: {v}' for k, v in (topic_scores or {}).items() if v is not None)}

**Strengths:**
{chr(10).join(f'- {s}' for s in analysis.get('strengths', []))}

**Weaknesses:**
{chr(10).join(f'- {w}' for w in analysis.get('weaknesses', []))}

**Suggested Thread:** {analysis.get('suggested_thread', '')}

**the researcher's Paper:** {'YES' if analysis.get('is_own_paper') else 'No'}
"""
        _db.create_note(conn, "deep_read", note_content, "final")
        note_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        _db.link_note_paper(conn, note_id, paper_id)

        conn.commit()
        print(f"    ✓ Imported as {paper_id} (score: {score})", file=sys.stderr)

        # ── Thread matching ──
        thread_keys = _match_paper_to_threads(analysis, text)
        for tk in thread_keys:
            thread_id = _ensure_thread(conn, tk)
            _db.link_thread(conn, thread_id, paper_id)
            thread_name = RESEARCH_THREADS[tk]["name"]
            print(f"    → Thread: {thread_name}", file=sys.stderr)

        # ── Store per-topic scores ──
        if topic_scores:
            _db.save_topic_scores(conn, paper_id, topic_scores)

        # ── Store structured authors ──
        _db.save_authors(conn, paper_id, analysis.get("authors", []))

        # ── Detect the researcher from S2 authors ──
        is_own = analysis.get("is_own_paper", False)
        if not is_own and s2_authors:
            is_own = rules.is_own_paper(s2_authors)
            if is_own:
                print(f"    🎓 the researcher paper (S2 verified)", file=sys.stderr)

        # ── Store structured tags ── (rule-based + DeepSeek)
        ds_tags = {
            "model": analysis.get("models_used", []),
            "method": analysis.get("methods_used", []),
            "dataset": analysis.get("datasets_used", []),
        }
        rule_tags = rules.extract_known_tags(text)
        _db.save_tags(conn, paper_id, {
            "model": list(set(ds_tags["model"] + rule_tags["model"])),
            "method": list(set(ds_tags["method"] + rule_tags["method"])),
            "dataset": list(set(ds_tags["dataset"] + rule_tags["dataset"])),
        })
        return paper_id

    except Exception as e:
        import traceback
        print(f"    \u2717 Error: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return None
    finally:
        if own_conn and conn:
            try:
                conn.close()
            except Exception:
                pass


def _store_single_shot(conn, analysis: dict, text: str, s2_data, filepath: str, fhash: str, arxiv_id) -> Optional[str]:
    """Store a single-shot DeepSeek analysis (rule score 1-2 tier)."""
    filename = os.path.basename(filepath)
    title = analysis.get("title", filename)
    paper_id = arxiv_id or analysis.get("arxiv_id") or f"seed-{fhash[:12]}"
    s2_title = s2_data.get("title", "") if s2_data else ""
    s2_authors = s2_data.get("authors", []) if s2_data else []
    s2_year = s2_data.get("year", "") if s2_data else ""
    s2_abstract = s2_data.get("abstract", "") if s2_data else ""
    s2_url = s2_data.get("url", "") if s2_data else ""
    final_title = s2_title or title
    final_authors = s2_authors or analysis.get("authors", [])
    final_year = s2_year or analysis.get("year", "")
    final_abstract = s2_abstract or text[:2000]
    final_url = s2_url or (f"https://arxiv.org/abs/{paper_id}" if arxiv_id else "")
    if _db.paper_exists(conn, paper_id):
        return paper_id
    topic_scores = analysis.get("topic_scores", {})
    primary_topic = analysis.get("primary_topic", "other_nlp_ml")
    primary_score = analysis.get("primary_topic_score", 0)
    published_date = s2_data.get("published_date") if s2_data else None
    if not published_date:
        published_date = final_year if final_year else None
    paper = {
        "id": paper_id, "source": "seed_import", "title": final_title,
        "authors": final_authors, "abstract": final_abstract, "url": final_url,
        "published_date": published_date, "categories": analysis.get("keywords", []),
        "local_path": filepath, "full_text": text,
        "metadata": json.dumps({
            "core_contribution": analysis.get("core_contribution", ""),
            "methodology": analysis.get("methodology", ""),
            "key_findings": analysis.get("key_findings", []),
            "strengths": analysis.get("strengths", []),
            "weaknesses": analysis.get("weaknesses", []),
            "connections_to_own_work": analysis.get("connections_to_own_work", ""),
            "abstract_short": analysis.get("abstract_short", ""),
            "suggested_thread": analysis.get("suggested_thread", ""),
            "is_own_paper": analysis.get("is_own_paper", False),
            "arxiv_id": analysis.get("arxiv_id"), "year": analysis.get("year"),
            "s2_citations": s2_data.get("citation_count", 0) if s2_data else 0,
            "s2_venue": s2_data.get("venue", "") if s2_data else "",
            "s2_fields": s2_data.get("fields_of_study", []) if s2_data else [],
            "file_hash": fhash,
        }),
        "is_seed": 1,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    _db.upsert_paper(conn, paper)
    if topic_scores:
        _db.save_topic_scores(conn, paper_id, topic_scores)
    score_detail = json.dumps(topic_scores) if topic_scores else "{}"
    rationale_full = f"[topic: {primary_topic}] {analysis.get('relevance_rationale', '')}\n{score_detail}"
    _db.save_assessment(conn, paper_id, primary_score, rationale_full[:500])
    _db.save_authors(conn, paper_id, final_authors)
    rule_tags = rules.extract_known_tags(text)
    ds_tags = {"model": analysis.get("models_used", []), "method": analysis.get("methods_used", []), "dataset": analysis.get("datasets_used", [])}
    _db.save_tags(conn, paper_id, {"model": list(set(ds_tags["model"] + rule_tags["model"])), "method": list(set(ds_tags["method"] + rule_tags["method"])), "dataset": list(set(ds_tags["dataset"] + rule_tags["dataset"]))})
    thread_keys = _match_paper_to_threads(analysis, text)
    for tk in thread_keys:
        thread_id = _ensure_thread(conn, tk)
        _db.link_thread(conn, thread_id, paper_id)
    conn.commit()
    print(f"    \u2713 Single-shot imported as {paper_id} (score: {primary_score})", file=sys.stderr)
    return paper_id


def scan_directory(source_key: str, limit: Optional[int] = None):
    """Scan a source directory and import all PDFs."""
    if source_key not in SOURCE_DIRS:
        print(f"Unknown source: {source_key}. Options: {list(SOURCE_DIRS.keys())}", file=sys.stderr)
        return

    source_dir = SOURCE_DIRS[source_key]
    if not os.path.isdir(source_dir):
        print(f"Directory not found: {source_dir}", file=sys.stderr)
        return

    # Find all PDFs
    pdfs = []
    for root, _, files in os.walk(source_dir):
        for f in files:
            if f.lower().endswith(".pdf"):
                pdfs.append(os.path.join(root, f))

    print(f"\nFound {len(pdfs)} PDFs in {source_dir}", file=sys.stderr)

    if limit:
        pdfs = pdfs[:limit]

    conn = _db.get_connection()
    imported = 0
    failed = 0
    skipped = 0

    for i, pdf_path in enumerate(pdfs, 1):
        print(f"\n[{i}/{len(pdfs)}]", file=sys.stderr)
        result = import_paper(pdf_path, source_key, conn)
        if result:
            if result.startswith("seed-"):
                imported += 1
            else:
                skipped += 1
        else:
            failed += 1

        # Rate limit: ~1 req/s for DeepSeek
        time.sleep(1.5)

    conn.close()
    print(f"\nDone: {imported} imported, {skipped} skipped, {failed} failed", file=sys.stderr)


# ── Retroactive tagging ───────────────────────────────────────────────────────

def retag_all():
    """Re-process imported papers to fill missing structured fields. Incremental — skips what's already done."""
    conn = _db.get_connection()
    # Only get papers missing metadata OR authors OR topic_scores
    rows = conn.execute("""
        SELECT p.id, p.title, p.full_text, p.abstract,
               CASE WHEN p.metadata IS NULL OR p.metadata = '{}' THEN 1 ELSE 0 END as need_meta,
               CASE WHEN p.id NOT IN (SELECT DISTINCT paper_id FROM paper_authors) THEN 1 ELSE 0 END as need_authors,
               CASE WHEN p.id NOT IN (SELECT DISTINCT paper_id FROM paper_topic_scores) THEN 1 ELSE 0 END as need_topics,
               CASE WHEN p.id NOT IN (SELECT DISTINCT paper_id FROM paper_tags) THEN 1 ELSE 0 END as need_tags
        FROM papers p
        WHERE p.source = 'seed_import'
          AND (
            p.metadata IS NULL OR p.metadata = '{}'
            OR p.id NOT IN (SELECT DISTINCT paper_id FROM paper_authors)
            OR p.id NOT IN (SELECT DISTINCT paper_id FROM paper_topic_scores)
            OR p.id NOT IN (SELECT DISTINCT paper_id FROM paper_tags)
          )
        ORDER BY p.fetched_at
    """).fetchall()

    print(f"\nRetagging {len(rows)} unthreaded papers...\n", file=sys.stderr)

    for i, row in enumerate(rows, 1):
        paper_id = row["id"]
        title = row["title"]
        text_to_use = row["full_text"] or row["abstract"] or ""

        print(f"[{i}/{len(rows)}] {paper_id}: {title[:60]}", file=sys.stderr)

        # Try S2 for structured data (only for arxiv IDs)
        s2_data = None
        if re.match(r'^\d{4}\.\d{4,5}', paper_id):
            try:
                from . import semantic_scholar as s2
                s2_data = s2.get_s2_structured(paper_id)
            except: pass

        # If we have S2 authors and just need to fill authors/tags, skip DeepSeek
        needs_analysis = bool(row["need_meta"] or row["need_topics"])
        if not needs_analysis and s2_data:
            # Just fill authors from S2, skip DeepSeek
            _db.save_authors(conn, paper_id, s2_data.get("authors", []))
            conn.commit()
            print(f"  S2-only: {len(s2_data.get('authors', []))} authors", file=sys.stderr)
            continue

        # Need DeepSeek for metadata/topic_scores
        if text_to_use and len(text_to_use) > 500:
            # T5: Use key sections to reduce token spend
            retag_text = extract_key_sections(text_to_use, 8000) if len(text_to_use) > 8000 else text_to_use
            analysis = _call_deepseek(retag_text, max_tokens=1536)
            if "error" not in analysis:
                thread_keys = _match_paper_to_threads(analysis, text_to_use)

                # Store metadata
                meta = {
                    "core_contribution": analysis.get("core_contribution", ""),
                    "methodology": analysis.get("methodology", ""),
                    "key_findings": analysis.get("key_findings", []),
                    "strengths": analysis.get("strengths", []),
                    "weaknesses": analysis.get("weaknesses", []),
                    "connections_to_own_work": analysis.get("connections_to_own_work", ""),
                    "abstract_short": analysis.get("abstract_short", ""),
                    "suggested_thread": analysis.get("suggested_thread", ""),
                    "is_own_paper": analysis.get("is_own_paper", False),
                    "arxiv_id": analysis.get("arxiv_id"),
                    "year": analysis.get("year"),
                    "s2_citations": s2_data.get("citation_count", 0) if s2_data else 0,
                    "s2_venue": s2_data.get("venue", "") if s2_data else "",
                    "s2_fields": s2_data.get("fields_of_study", []) if s2_data else [],
                }
                _db.save_metadata(conn, paper_id, meta)

                # Store topic scores
                topic_scores = analysis.get("topic_scores", {})
                if topic_scores:
                    _db.save_topic_scores(conn, paper_id, topic_scores)

                # Store structured authors and tags
                _db.save_authors(conn, paper_id, analysis.get("authors", []))
                ds_tags = {
                    "model": analysis.get("models_used", []),
                    "method": analysis.get("methods_used", []),
                    "dataset": analysis.get("datasets_used", []),
                }
                rule_tags = rules.extract_known_tags(text_to_use)
                _db.save_tags(conn, paper_id, {
                    "model": list(set(ds_tags["model"] + rule_tags["model"])),
                    "method": list(set(ds_tags["method"] + rule_tags["method"])),
                    "dataset": list(set(ds_tags["dataset"] + rule_tags["dataset"])),
                })

                # S2-based the researcher detection
                if not analysis.get("is_own_paper") and s2_data:
                    s2_authors_retag = s2_data.get("authors", [])
                    if rules.is_own_paper(s2_authors_retag):
                        meta["is_own_paper"] = True
                        _db.save_metadata(conn, paper_id, meta)
                        print(f"    🎓 the researcher paper (S2)", file=sys.stderr)
            else:
                thread_keys = ["other_nlp_ml"]
        else:
            thread_keys = ["other_nlp_ml"]

        for tk in thread_keys:
            thread_id = _ensure_thread(conn, tk)
            _db.link_thread(conn, thread_id, paper_id)
            thread_name = RESEARCH_THREADS[tk]["name"]
            print(f"  → {thread_name}", file=sys.stderr)

        conn.commit()
        time.sleep(0.3)  # light rate limit for re-analysis

    conn.close()
    print(f"\nRetagged {len(rows)} papers", file=sys.stderr)


# ── File watcher ──────────────────────────────────────────────────────────────

def watch_directory():
    """Watch the papers/ directory for new or changed PDFs."""
    import hashlib
    from pathlib import Path

    source_dir = SOURCE_DIRS["papers"]
    watched = {}

    print(f"Watching: {source_dir}", file=sys.stderr)
    print(f"Press Ctrl+C to stop", file=sys.stderr)

    while True:
        current = {}
        for root, _, files in os.walk(source_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    fpath = os.path.join(root, f)
                    try:
                        current[fpath] = os.path.getmtime(fpath)
                    except OSError:
                        continue

        # New or modified files
        new_files = set(current.keys()) - set(watched.keys())
        modified = {k for k in current if k in watched and current[k] > watched[k]}

        for fpath in sorted(new_files | modified):
            print(f"\n[WATCH] Processing: {os.path.basename(fpath)}", file=sys.stderr)
            import_paper(fpath, "papers")

        watched = current.copy()
        time.sleep(30)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_dispatch():
    parser = argparse.ArgumentParser(description="Seed paper import & watcher")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("scan", help="Scan and import PDFs from a source directory")
    sp.add_argument("--source", required=True, choices=list(SOURCE_DIRS.keys()))
    sp.add_argument("--limit", type=int, help="Max papers to import (for testing)")

    sp = sub.add_parser("watch", help="Watch papers/ directory for changes")

    sp = sub.add_parser("retag", help="Retroactively tag all unthreaded imported papers")

    args = parser.parse_args()

    if args.command == "scan":
        scan_directory(args.source, args.limit)
    elif args.command == "watch":
        watch_directory()
    elif args.command == "retag":
        retag_all()


if __name__ == "__main__":
    _cli_dispatch()
