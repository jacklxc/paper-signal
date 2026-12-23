"""Deterministic Literature Discovery Pipeline CLI.

Replaces ad-hoc agent-written /tmp/stage*.py scripts with one repeatable,
low-token command that runs independently of Hermes or any specific LLM vendor
(uses generic OpenAI-compatible endpoint from config.py — default local Qwen).

Subcommands (3 first-principles discovery axes + synthesis):
  daily     Frontier Radar: arXiv + OpenAlex (+ optional S2) for recent papers
            → Stage 1 strict rules filter
            → Stage 2 lightweight batched LLM quick-score
            → Stage 3 optional deep_read_agent on curated arXiv HTML candidates
            → Stage 4 score-5-only digest (+ optional Slack webhook)
  expand    Citation Graph Expansion: backward references (foundational) +
            forward citations (follow-ups) from seed/high-score DB papers
  backfill  Historical/Venue Backfill: landmark papers & surveys across all
            venues and past years per topic
  brief     Living Topic Dossier: foundational → evolution → frontier markdown
            brief generated from DB papers for one topic

Usage:
  python -m paper_signal.daily_pipeline daily --days 7
  python -m paper_signal.daily_pipeline daily --sources arxiv,openalex --max-deep-read 5
  python -m paper_signal.daily_pipeline expand --min-score 4 --limit 10
  python -m paper_signal.daily_pipeline backfill --topic ai_fusion --min-citations 20
  python -m paper_signal.daily_pipeline brief --topic rl_coding_agent
"""

import argparse
import html as _html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from . import arxiv_search
from . import config as _config
from . import db as _db
from . import deep_read_agent
from . import deepseek_client as _llm
from . import openalex
from . import rules
from . import semantic_scholar as s2
from . import topic_map as _topic_map


# ── Per-topic search specs (consolidated queries — minimizes API calls) ───────

TOPIC_SEARCH_SPECS = {
    "scientific_nlp": {
        "arxiv_keywords": ["scientific summarization", "citation recommendation"],
        "arxiv_cats": ["cs.CL"],
        "query": "scientific document summarization citation generation related work",
        "foundational_query": "scientific document summarization citation recommendation survey",
    },
    "rl_coding_agent": {
        "arxiv_keywords": ["reinforcement learning", "coding agent"],
        "arxiv_cats": ["cs.AI", "cs.LG", "cs.SE"],
        "query": "reinforcement learning coding agent SWE-bench post-training",
        "foundational_query": "LLM coding agent software engineering SWE-bench reinforcement learning",
    },
    "llm_training": {
        "arxiv_keywords": ["post-training", "RLHF"],
        "arxiv_cats": ["cs.LG", "cs.CL"],
        "query": "LLM post-training GRPO DPO RLHF verifiable reward alignment",
        "foundational_query": "RLHF DPO preference optimization LLM post-training survey",
    },
    "code_intelligence": {
        "arxiv_keywords": ["code generation", "program repair"],
        "arxiv_cats": ["cs.SE", "cs.CL"],
        "query": "repository-level code generation automated program repair LLM",
        "foundational_query": "large language models code generation software engineering survey",
    },
    "retrieval_rag": {
        "arxiv_keywords": ["retrieval-augmented", "dense retrieval"],
        "arxiv_cats": ["cs.IR", "cs.CL"],
        "query": "agentic retrieval-augmented generation dense retrieval reranking",
        "foundational_query": "retrieval-augmented generation dense passage retrieval survey",
    },
    "llm_evaluation": {
        "arxiv_keywords": ["benchmark", "llm-as-a-judge"],
        "arxiv_cats": ["cs.CL", "cs.AI"],
        "query": "LLM agent benchmark evaluation methodology contamination",
        "foundational_query": "large language model evaluation benchmark survey",
    },
    "nlp_generation": {
        "arxiv_keywords": ["summarization", "faithfulness"],
        "arxiv_cats": ["cs.CL"],
        "query": "long-form abstractive summarization hallucination faithfulness",
        "foundational_query": "abstractive summarization faithfulness hallucination survey",
    },
    "nlp_representation": {
        "arxiv_keywords": ["long-context", "sparse attention"],
        "arxiv_cats": ["cs.CL", "cs.LG"],
        "query": "long-context sparse linear attention state space language model",
        "foundational_query": "efficient long-context transformer attention survey",
    },
    "coding_agent_safety": {
        "arxiv_keywords": ["prompt injection", "coding agent"],
        "arxiv_cats": ["cs.CR", "cs.SE", "cs.AI"],
        "query": "coding agent AI safety prompt injection sandbox escape reward hacking guardrail",
        "foundational_query": "LLM coding agent safety security prompt injection reward hacking survey",
    },
    "computer_use_rl": {
        "arxiv_keywords": ["computer use", "reinforcement learning"],
        "arxiv_cats": ["cs.AI", "cs.LG", "cs.CV"],
        "query": "computer use agent GUI OSWorld WebArena reinforcement learning environment",
        "foundational_query": "computer use GUI web agent reinforcement learning environment OSWorld WebArena survey",
    },
    "ai_fusion": {
        "arxiv_keywords": ["tokamak", "plasma"],
        "arxiv_cats": ["physics.plasm-ph", "cs.LG"],
        "query": "machine learning tokamak plasma control disruption prediction fusion",
        "foundational_query": "deep learning reinforcement learning tokamak plasma control nuclear fusion",
    },
}


# ── Helpers: dates, dedup, HTML text, Slack ───────────────────────────────────

def _parse_date_prefix(pub_date: Optional[str]) -> str:
    """Return YYYY-MM-DD if available, else YYYY or ''."""
    if not pub_date:
        return ""
    s = str(pub_date).strip()
    if len(s) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return s[:10]
    if len(s) >= 4 and re.match(r"^\d{4}", s):
        return s[:4]
    return ""


def filter_by_window(
    papers: list[dict],
    days: int,
    today: Optional[datetime] = None,
    keep_dateless: bool = False,
) -> list[dict]:
    """Filter papers to [today - days, today], excluding future-dated upstream noise."""
    ref = (today or datetime.now(timezone.utc)).date()
    cutoff = (ref - timedelta(days=days)).isoformat()
    today_s = ref.isoformat()

    kept = []
    for p in papers:
        pd = _parse_date_prefix(p.get("published_date"))
        if not pd:
            if keep_dateless:
                kept.append(p)
            continue
        if len(pd) == 4:
            # Year-only dates are too coarse for strict short windows unless same year and keep_dateless
            if keep_dateless and pd == today_s[:4]:
                kept.append(p)
            continue
        if pd > today_s:
            continue
        if pd >= cutoff:
            kept.append(p)
    return kept


def _plausible_author_list(authors: list) -> bool:
    """Reject corrupted upstream records (e.g. merged 200-author lists or year suffixes)."""
    if not authors:
        return True
    if len(authors) > 120:
        return False
    for a in authors[:5]:
        if isinstance(a, str) and re.search(r"\b(19|20)\d{2}\b", a):
            return False
    return True


def _load_dedup_sets(conn) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    titles: set[str] = set()
    for row in conn.execute("SELECT id, title FROM papers").fetchall():
        ids.add(row["id"])
        norm = rules._normalize_title(row["title"] or "")
        if len(norm) > 12:
            titles.add(norm)
    return ids, titles


def deduplicate_papers(
    papers: list[dict],
    existing_ids: set[str],
    existing_titles: set[str],
) -> list[dict]:
    """3-level dedup: canonical PK / arXiv external ID / normalized title."""
    seen_ids = set(existing_ids)
    seen_titles = set(existing_titles)
    unique = []

    for p in papers:
        if not _plausible_author_list(p.get("authors") or []):
            continue
        raw = p.get("_raw") or {}
        arxiv_ext = (
            raw.get("arxiv_id")
            or (raw.get("externalIds") or {}).get("ArXiv")
            or rules.canonical_arxiv_id(p.get("id") or "")
            or ""
        )
        pid = arxiv_ext or p.get("id") or ""
        if not pid:
            continue
        if pid in seen_ids or (p.get("id") and p["id"] in seen_ids):
            continue

        norm_title = rules._normalize_title(p.get("title") or "")
        if len(norm_title) > 12 and norm_title in seen_titles:
            continue

        # Prefer canonical arXiv ID as PK when available
        p_copy = dict(p)
        p_copy["id"] = pid
        if arxiv_ext:
            p_copy["url"] = p_copy.get("url") or f"https://arxiv.org/abs/{arxiv_ext}"
        unique.append(p_copy)
        seen_ids.add(pid)
        if p.get("id"):
            seen_ids.add(p["id"])
        if len(norm_title) > 12:
            seen_titles.add(norm_title)

    return unique


def _max_valid_score(topic_scores: Optional[dict]) -> int:
    if not isinstance(topic_scores, dict):
        return 0
    vals = [int(v) for v in topic_scores.values() if isinstance(v, (int, float))]
    return max(vals) if vals else 0


def _ensure_thread(conn, thread_key: str) -> int:
    info = rules.THREAD_TAXONOMY.get(thread_key, rules.THREAD_TAXONOMY["other_nlp_ml"])
    name = info["name"]
    row = conn.execute("SELECT id FROM threads WHERE name = ?", (name,)).fetchone()
    if row:
        return row["id"]
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        "INSERT INTO threads (name, description, status, created_at, updated_at) VALUES (?, ?, 'active', ?, ?)",
        (name, info.get("description", ""), now, now),
    )
    return cur.lastrowid


def fetch_arxiv_html_text(arxiv_id: str, timeout: int = 15) -> Optional[str]:
    """Fetch and strip text from arXiv HTML endpoint (returns None if 404/unavailable)."""
    aid = rules.canonical_arxiv_id(arxiv_id)
    if not aid:
        return None
    url = f"https://arxiv.org/html/{aid}"
    try:
        resp = requests.get(url, headers={"User-Agent": "LiteratureReviewAssistant/2.0"}, timeout=timeout)
        if resp.status_code != 200:
            return None
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", resp.text, flags=re.DOTALL | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = _html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text if len(text) > 1000 else None
    except requests.RequestException:
        return None


def _store_scored_paper(
    conn,
    paper: dict,
    scoring: dict,
    pipeline_stage: str = "stage2_quick_score",
) -> str:
    """Persist a Stage 2 scored paper and return its canonical paper_id."""
    pid = paper["id"]
    raw = paper.get("_raw") or {}
    authors = paper.get("authors") or []
    is_own = rules.is_own_paper(authors)
    topic_scores = dict(scoring.get("topic_scores") or {})
    if is_own:
        topic_scores["my_own_papers"] = 5

    meta = {
        "venue": raw.get("venue") or "",
        "s2_venue": raw.get("venue") or "",
        "s2_citations": raw.get("citationCount") or 0,
        "doi": raw.get("doi") or "",
        "openalex_id": raw.get("openalex_id") or "",
        "oa_url": raw.get("oa_url") or "",
        "arxiv_id": rules.canonical_arxiv_id(pid) or raw.get("arxiv_id") or "",
        "abstract_short": scoring.get("abstract_short") or "",
        "relevance_rationale": scoring.get("relevance_rationale") or "",
        "primary_topic": scoring.get("primary_topic") or "",
        "primary_score": _max_valid_score(topic_scores),
        "is_own_paper": is_own,
          # backward-compat for existing DB queries
        "pipeline_stage": pipeline_stage,
    }

    _db.upsert_paper(conn, {
        "id": pid,
        "source": paper.get("source") or "discovery",
        "title": paper.get("title") or "",
        "authors": authors,
        "abstract": paper.get("abstract") or "",
        "url": paper.get("url") or "",
        "published_date": paper.get("published_date") or "",
        "categories": paper.get("categories") or [],
        "full_text": "",
        "metadata": json.dumps(meta, ensure_ascii=False),
        "is_seed": 1 if is_own else 0,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    })
    if topic_scores:
        _db.save_topic_scores(conn, pid, topic_scores)
    if authors:
        _db.save_authors(conn, pid, authors)

    tags = rules.extract_known_tags(f"{paper.get('title', '')} {paper.get('abstract', '')}")
    if any(tags.values()):
        _db.save_tags(conn, pid, tags)

    primary_topic = scoring.get("primary_topic")
    thread_keys = [primary_topic] if primary_topic in rules.THREAD_TAXONOMY else rules.classify_threads(
        f"{paper.get('title', '')} {paper.get('abstract', '')}"
    )
    if is_own and "my_own_papers" not in thread_keys:
        thread_keys.append("my_own_papers")
    for tk in thread_keys:
        tid = _ensure_thread(conn, tk)
        _db.link_thread(conn, tid, pid)

    return pid


def _build_paper_links(p: dict) -> str:
    raw = p.get("_raw") or {}
    links = []
    aid = rules.canonical_arxiv_id(p.get("id") or "") or raw.get("arxiv_id")
    if aid:
        links.append(f"[arXiv](https://arxiv.org/abs/{aid})")
    s2_id = raw.get("s2_id") or (p["id"] if p.get("source") == "semantic_scholar" else "")
    if s2_id and not str(s2_id).startswith("oa-"):
        links.append(f"[S2](https://www.semanticscholar.org/paper/{s2_id})")
    doi = raw.get("doi") or ""
    if doi and not links:
        doi_url = doi if doi.startswith("http") else f"https://doi.org/{doi}"
        links.append(f"[DOI]({doi_url})")
    if not links and p.get("url"):
        links.append(f"[link]({p['url']})")
    return " · ".join(links)


def _active_topic_keys(requested: Optional[list[str]] = None) -> list[str]:
    if requested:
        return requested
    paused = _topic_map.get_paused_topics()
    return [k for k in TOPIC_SEARCH_SPECS.keys() if k not in paused]


def _apply_verdicts_to_db(conn, verdicts_payload: dict, source_label: str = "triage_llm") -> dict:
    """Persist read_value verdicts & macro_learnings into papers.metadata and notes."""
    applied = 0
    for v in verdicts_payload.get("verdicts") or []:
        pid = str(v.get("id") or "").strip()
        if not pid:
            continue
        row = conn.execute("SELECT metadata FROM papers WHERE id = ?", (pid,)).fetchone()
        if not row:
            continue
        try:
            meta = json.loads(row["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        try:
            rv = int(v.get("read_value", 0))
        except (ValueError, TypeError):
            rv = 0
        tier = str(v.get("tier") or "skim").strip().lower()
        if tier not in ("must_read", "skim", "skip"):
            tier = "must_read" if rv >= 4 else ("skim" if rv >= 2 else "skip")
        meta.update({
            "read_value": max(0, min(5, rv)),
            "triage_tier": tier,
            "learning": str(v.get("learning") or "").strip(),
            "why_read_or_skip": str(v.get("why_read_or_skip") or "").strip(),
            "triage_by": source_label,
            "triaged_at": datetime.now(timezone.utc).isoformat(),
        })
        _db.save_metadata(conn, pid, meta)
        applied += 1

    learnings = [str(x).strip() for x in (verdicts_payload.get("macro_learnings") or []) if str(x).strip()]
    if learnings:
        today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        content = (
            f"## 宏观洞察 ({today_s} · {source_label})\n\n"
            + "\n".join(f"- {l}" for l in learnings)
        )
        _db.create_note(conn, "macro_learning", content, "final")
    return {"applied": applied, "macro_learnings": len(learnings)}


def _export_review_packet(candidates: list[dict], output_dir: Optional[str] = None) -> tuple[str, str]:
    """Export compact JSON + Markdown Review Packet for stronger-brain review (e.g. AGY Gemini)."""
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = output_dir or os.path.join(_config.EXPORTS_DIR, "review_packets")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{today_s}-packet.json")
    md_path = os.path.join(out_dir, f"{today_s}-packet.md")

    packet = {
        "date": today_s,
        "instructions": (
            f"Judge true READ VALUE (not just topic relevance) for {_config.get_researcher_name()}. "
            "Write verdicts JSON with {macro_learnings: [...], verdicts: [{id, read_value (0-5), "
            "tier ('must_read'|'skim'|'skip'), learning, why_read_or_skip}], reading_order: [<=3 ids]} "
            "and import via: lra-pipeline apply-verdicts --file <verdicts.json>"
        ),
        "candidates": candidates,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2, ensure_ascii=False)

    md_lines = [
        f"# Review Packet — {today_s} ({len(candidates)} candidates)",
        "",
        "请用更强大脑（如 AGY Gemini）判断每篇是否**真的值得读**（非单纯相关性），并给出 2-4 条宏观 learnings。",
        "",
    ]
    for i, c in enumerate(candidates, 1):
        md_lines.append(
            f"### [{i}] `{c['id']}` {c['title']}\n"
            f"- Topic: `{c.get('primary_topic','')}` (rel={c.get('relevance_score',0)}) · "
            f"{c.get('venue','') or 'arXiv'} · {c.get('published_date','')[:10]} · cites={c.get('citation_count',0)}\n"
            f"- Abstract: {(c.get('abstract') or '')[:600]}\n"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    return json_path, md_path


def render_digest(
    scored_items: list[dict],
    deep_results: dict[str, dict],
    days: int,
    stats: dict,
    triage: Optional[dict] = None,
    max_push: int = 3,
) -> str:
    """Render attention-scarce markdown digest: Macro learnings + ≤max_push must-read papers."""
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    by_id = {it["paper"]["id"]: it for it in scored_items}

    verdict_map: dict[str, dict] = {}
    macro_learnings: list[str] = []
    reading_order: list[str] = []
    if triage and "error" not in triage:
        macro_learnings = [str(x).strip() for x in (triage.get("macro_learnings") or []) if str(x).strip()]
        reading_order = [str(x) for x in (triage.get("reading_order") or [])]
        for v in triage.get("verdicts") or []:
            if isinstance(v, dict) and v.get("id"):
                verdict_map[str(v["id"])] = v

    must_read_items: list[tuple[dict, dict]] = []
    skim_count = 0
    skip_count = 0

    if verdict_map:
        ordered_ids = reading_order + [
            pid for pid, v in sorted(
                verdict_map.items(),
                key=lambda kv: int(kv[1].get("read_value", 0) or 0),
                reverse=True,
            )
            if pid not in reading_order
        ]
        for pid in ordered_ids:
            v = verdict_map.get(pid)
            it = by_id.get(pid)
            if not v or not it:
                continue
            tier = str(v.get("tier") or "skim").lower()
            if tier == "must_read" and len(must_read_items) < max_push:
                must_read_items.append((it, v))
            elif tier == "must_read" or tier == "skim":
                skim_count += 1
            else:
                skip_count += 1
    else:
        # Fallback when triage was skipped: strictly cap at max_push score-5 items
        def eff_score(item: dict) -> int:
            pid = item["paper"]["id"]
            if pid in deep_results and deep_results[pid].get("score") is not None:
                return int(deep_results[pid]["score"])
            return _max_valid_score(item["scoring"].get("topic_scores"))

        for it in scored_items:
            sc = eff_score(it)
            if sc >= 5 and len(must_read_items) < max_push:
                must_read_items.append((it, {
                    "read_value": sc,
                    "tier": "must_read",
                    "learning": it["scoring"].get("relevance_rationale") or "",
                    "why_read_or_skip": "",
                }))
            elif sc >= 4:
                skim_count += 1
            else:
                skip_count += 1

    lines = [
        f"# Daily Research Signal — {today_s} (last {days}d)",
        f"",
    ]

    if macro_learnings:
        lines.append("## 宏观判断 / Macro Learnings")
        for l in macro_learnings[:4]:
            lines.append(f"- {l}")
        lines.append("")

    lines.append(f"## 值得读 / Must Read (上限 {max_push} 篇)")
    if not must_read_items:
        lines.append("今日无真正值得停下来精读的论文，省下时间。")
    else:
        for i, (item, v) in enumerate(must_read_items, 1):
            p = item["paper"]
            sc = item["scoring"]
            topic = (sc.get("primary_topic") or "").replace("_", " ")
            venue = (p.get("_raw") or {}).get("venue") or ""
            venue_s = f" · {venue}" if venue else ""
            rv = v.get("read_value", "?")
            links = _build_paper_links(p)
            lines.append(f"{i}. **[{rv}/5] {p.get('title', '')}** — *{topic}*{venue_s} | {links}")
            if v.get("learning"):
                lines.append(f"   - **Learning:** {v['learning']}")
            if v.get("why_read_or_skip"):
                lines.append(f"   - **理由:** {v['why_read_or_skip']}")

    lines.append("")
    if stats.get("engine"):
        engine_str = stats["engine"]
    else:
        prov, model = _llm.get_last_provider()
        engine_str = f"{prov}:{model}"
    lines.append(
        f"**其余已静默入库 Dashboard (`{_config.get_dashboard_url()}`):** 略读×{skim_count} · 跳过×{skip_count} · "
        f"扫描 {stats.get('raw', 0)}→{len(scored_items)} · 引擎 `{engine_str}`"
    )
    if stats.get("packet_md"):
        lines.append(f"**AGY Gemini 复核包:** `{stats['packet_md']}`")

    return "\n".join(lines)


def post_slack_webhook(webhook_url: str, markdown_text: str) -> bool:
    if not webhook_url:
        return False
    try:
        resp = requests.post(webhook_url, json={"text": markdown_text[:39000]}, timeout=20)
        return 200 <= resp.status_code < 300
    except requests.RequestException as e:
        print(f"[Slack] Webhook failed: {e}", file=sys.stderr)
        return False


# ── Subcommand 1: Daily Frontier Radar ────────────────────────────────────────

def run_daily(
    topics: Optional[list[str]] = None,
    sources: Optional[list[str]] = None,
    days: int = 7,
    min_rule_score: int = 2,
    batch_size: int = 6,
    max_deep_read: int = 2,
    max_push: int = 3,
    triage_min_rel: int = 4,
    skip_llm: bool = False,
    skip_deep_read: bool = False,
    skip_triage: bool = False,
    export_packet: bool = True,
    dry_run: bool = False,
    output_path: Optional[str] = None,
    slack_webhook: Optional[str] = None,
    conn=None,
) -> dict:
    """Execute deterministic Stage 0–4 daily discovery pipeline."""
    selected_topics = _active_topic_keys(topics)
    selected_sources = set(sources or ["arxiv", "openalex"])

    own_conn = conn is None and not dry_run
    if conn is None and not dry_run:
        conn = _db.get_connection()

    run_id = _db.start_run(conn) if conn is not None else None
    _llm.reset_spend()

    try:
        # ── Stage 0: Multi-source search & dedup ──
        raw_papers: list[dict] = []
        for tk in selected_topics:
            spec = TOPIC_SEARCH_SPECS.get(tk)
            if not spec:
                continue
            if "arxiv" in selected_sources:
                try:
                    found = arxiv_search.search_by_keywords(
                        keywords=spec["arxiv_keywords"],
                        categories=spec["arxiv_cats"],
                        max_results=20,
                    )
                    raw_papers.extend(found)
                except Exception as e:
                    print(f"[Stage0][arXiv] {tk}: {e}", file=sys.stderr)
            if "openalex" in selected_sources:
                try:
                    found = openalex.search_recent(spec["query"], days=days, limit=20)
                    raw_papers.extend(found)
                except Exception as e:
                    print(f"[Stage0][OpenAlex] {tk}: {e}", file=sys.stderr)
            if "s2" in selected_sources:
                try:
                    year_now = datetime.now(timezone.utc).year
                    found = s2.search(spec["query"], limit=15, year_from=year_now)
                    raw_papers.extend(found)
                except Exception as e:
                    print(f"[Stage0][S2] {tk}: {e}", file=sys.stderr)

        in_window = filter_by_window(raw_papers, days=days, keep_dateless=False)
        existing_ids, existing_titles = _load_dedup_sets(conn) if conn is not None else (set(), set())
        unique_papers = deduplicate_papers(in_window, existing_ids, existing_titles)

        # ── Stage 1: Strict rule screening (+ negative venue filter) ──
        screened: list[tuple[dict, int, dict]] = []
        for p in unique_papers:
            venue = (p.get("_raw") or {}).get("venue") or ""
            is_own = rules.is_own_paper(p.get("authors") or [])
            if not is_own and rules.is_avoided_venue(venue):
                continue
            text = f"Title: {p.get('title', '')}\nAbstract: {p.get('abstract') or ''}"
            passed, r_score, r_scores, _ = rules.screen_paper(text, min_score=min_rule_score)
            if passed or is_own:
                screened.append((p, r_score, r_scores))

        # ── Stage 2: Low-token batched LLM quick-score ──
        scored_items: list[dict] = []
        if skip_llm:
            for p, r_score, r_scores in screened:
                scored_items.append({
                    "paper": p,
                    "scoring": {
                        "topic_scores": r_scores,
                        "primary_topic": max(r_scores, key=r_scores.get) if r_scores else "other_nlp_ml",
                        "primary_score": r_score,
                        "relevance_rationale": f"rules-only (score={r_score})",
                    },
                })
        else:
            papers_only = [p for p, _, _ in screened]
            for i in range(0, len(papers_only), max(batch_size, 1)):
                chunk = papers_only[i:i + max(batch_size, 1)]
                batch_in = [
                    {
                        "id": p["id"],
                        "title": p.get("title", ""),
                        "abstract": p.get("abstract") or "",
                        "venue": (p.get("_raw") or {}).get("venue", ""),
                        "published_date": p.get("published_date", ""),
                    }
                    for p in chunk
                ]
                batch_out = _llm.quick_score_batch(batch_in)
                for p in chunk:
                    sc = batch_out.get(p["id"])
                    if not sc:
                        sc = _llm.quick_score_paper(
                            title=p.get("title", ""),
                            abstract=p.get("abstract") or "",
                            venue=(p.get("_raw") or {}).get("venue", ""),
                            year=_parse_date_prefix(p.get("published_date"))[:4],
                        )
                    if "error" not in sc and isinstance(sc.get("topic_scores"), dict):
                        scored_items.append({"paper": p, "scoring": sc})

        if conn is not None and not dry_run:
            for item in scored_items:
                _store_scored_paper(conn, item["paper"], item["scoring"])
            conn.commit()

        # ── Stage 2.5: Attention-scarcity triage (read_value + macro learnings) ──
        triage_candidates = sorted(
            [
                {
                    "id": it["paper"]["id"],
                    "title": it["paper"].get("title", ""),
                    "abstract": (it["paper"].get("abstract") or "")[:900],
                    "venue": (it["paper"].get("_raw") or {}).get("venue", ""),
                    "published_date": it["paper"].get("published_date", ""),
                    "citation_count": (it["paper"].get("_raw") or {}).get("citationCount", 0),
                    "primary_topic": it["scoring"].get("primary_topic", ""),
                    "relevance_score": _max_valid_score(it["scoring"].get("topic_scores")),
                }
                for it in scored_items
                if _max_valid_score(it["scoring"].get("topic_scores")) >= triage_min_rel
            ],
            key=lambda c: (c["relevance_score"], c["citation_count"], c["published_date"]),
            reverse=True,
        )[:20]

        packet_json = ""
        packet_md = ""
        if export_packet and triage_candidates and not dry_run:
            packet_json, packet_md = _export_review_packet(triage_candidates)

        triage_result: Optional[dict] = None
        if not skip_llm and not skip_triage and triage_candidates:
            triage_result = _llm.triage_papers_with_learnings(triage_candidates)
            if conn is not None and not dry_run and "error" not in triage_result:
                prov, model = _llm.get_last_provider()
                _apply_verdicts_to_db(conn, triage_result, source_label=f"{prov}:{model}")
                conn.commit()

        # ── Stage 3: Curated deep_read_agent (only top must_read/high-value) ──
        deep_results: dict[str, dict] = {}
        if not skip_llm and not skip_deep_read and max_deep_read > 0 and conn is not None and not dry_run:
            must_ids = {
                str(v.get("id"))
                for v in ((triage_result or {}).get("verdicts") or [])
                if isinstance(v, dict) and str(v.get("tier", "")).lower() == "must_read"
            }
            pool = [
                it for it in scored_items
                if (it["paper"]["id"] in must_ids)
                or (not must_ids and _max_valid_score(it["scoring"].get("topic_scores")) >= 5)
            ]
            candidates = sorted(
                pool,
                key=lambda it: (
                    1 if rules.canonical_arxiv_id(it["paper"]["id"]) else 0,
                    _max_valid_score(it["scoring"].get("topic_scores")),
                ),
                reverse=True,
            )
            for item in candidates:
                if len(deep_results) >= max_deep_read:
                    break
                p = item["paper"]
                pid = p["id"]
                aid = rules.canonical_arxiv_id(pid)
                full_text = fetch_arxiv_html_text(aid) if aid else None
                if not full_text:
                    full_text = f"{p.get('title', '')}\n\n{p.get('abstract') or ''}"

                s2_data = {
                    "title": p.get("title", ""),
                    "authors": p.get("authors") or [],
                    "year": _parse_date_prefix(p.get("published_date"))[:4],
                    "published_date": p.get("published_date", ""),
                    "abstract": p.get("abstract") or "",
                    "url": p.get("url", ""),
                    "venue": (p.get("_raw") or {}).get("venue", ""),
                    "citation_count": (p.get("_raw") or {}).get("citationCount", 0),
                    "arxiv_id": aid or "",
                    "s2_id": (p.get("_raw") or {}).get("s2_id", ""),
                }
                is_seed = 1 if rules.is_own_paper(p.get("authors") or []) else 0
                res = deep_read_agent.deep_read(full_text, s2_data=s2_data, conn=conn, is_seed=is_seed)
                conn.commit()
                if "error" not in res and not res.get("dedup"):
                    deep_results[pid] = res

        # ── Stage 4: Render ultra-lean digest & optional export/webhook ──
        stats = {
            "raw": len(raw_papers),
            "in_window": len(in_window),
            "unique": len(unique_papers),
            "screened": len(screened),
            "scored": len(scored_items),
            "deep_read": len(deep_results),
            "spend_usd": _llm.get_spend(),
            "packet_json": packet_json,
            "packet_md": packet_md,
            "engine": "rules-only" if skip_llm else "",
        }
        digest = render_digest(
            scored_items,
            deep_results,
            days=days,
            stats=stats,
            triage=triage_result,
            max_push=max_push,
        )

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(digest)
        elif not dry_run:
            digest_dir = os.path.join(_config.EXPORTS_DIR, "digests")
            os.makedirs(digest_dir, exist_ok=True)
            default_out = os.path.join(digest_dir, f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}-digest.md")
            with open(default_out, "w", encoding="utf-8") as f:
                f.write(digest)
            stats["digest_path"] = default_out

        if slack_webhook and not dry_run:
            stats["slack_sent"] = post_slack_webhook(slack_webhook, digest)

        if conn is not None and run_id is not None:
            _db.update_run(
                conn,
                run_id,
                status="success",
                papers_discovered=len(unique_papers),
                papers_assessed=len(scored_items),
                notes_written=len(deep_results),
                summary=digest[:2000],
            )
            conn.commit()

        stats["digest"] = digest
        return stats
    finally:
        if own_conn and conn is not None:
            conn.close()


# ── Subcommand 2: Citation Graph Expansion (backward + forward) ───────────────

def run_expand(
    min_score: int = 4,
    limit_seeds: int = 10,
    per_paper_limit: int = 15,
    skip_llm: bool = False,
    dry_run: bool = False,
    conn=None,
) -> dict:
    """Expand high-score/seed papers via OpenAlex backward refs + forward citations."""
    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    try:
        rows = conn.execute(
            """SELECT DISTINCT p.id, p.title, p.metadata, p.is_seed,
                      COALESCE((SELECT MAX(score) FROM paper_topic_scores WHERE paper_id = p.id), 0) AS max_score
               FROM papers p
               WHERE p.is_seed = 1
                  OR p.id IN (SELECT paper_id FROM paper_topic_scores WHERE score >= ?)
               ORDER BY p.is_seed DESC, max_score DESC
               LIMIT ?""",
            (min_score, limit_seeds),
        ).fetchall()

        existing_ids, existing_titles = _load_dedup_sets(conn)
        added_refs = 0
        added_cites = 0
        edges_added = 0

        for row in rows:
            pid = row["id"]
            meta = json.loads(row["metadata"] or "{}") if row["metadata"] else {}
            ident = meta.get("openalex_id") or meta.get("doi") or rules.canonical_arxiv_id(pid) or pid

            try:
                refs = openalex.get_references(ident, limit=per_paper_limit)
            except Exception as e:
                print(f"[Expand][refs] {pid}: {e}", file=sys.stderr)
                refs = []
            try:
                cites = openalex.get_citations(ident, limit=per_paper_limit)
            except Exception as e:
                print(f"[Expand][cites] {pid}: {e}", file=sys.stderr)
                cites = []

            for rel, candidates in (("cites", refs), ("cited_by", cites)):
                fresh = deduplicate_papers(candidates, existing_ids, existing_titles)
                for p in fresh:
                    if dry_run:
                        if rel == "cites":
                            added_refs += 1
                        else:
                            added_cites += 1
                        continue
                    if skip_llm:
                        _, r_score, r_scores, _ = rules.screen_paper(
                            f"{p.get('title', '')} {p.get('abstract') or ''}", min_score=0
                        )
                        scoring = {
                            "topic_scores": r_scores,
                            "primary_topic": max(r_scores, key=r_scores.get) if r_scores else "other_nlp_ml",
                            "primary_score": r_score,
                            "relevance_rationale": f"graph_expand:{rel} from {pid}",
                        }
                    else:
                        scoring = _llm.quick_score_paper(
                            title=p.get("title", ""),
                            abstract=p.get("abstract") or "",
                            venue=(p.get("_raw") or {}).get("venue", ""),
                            year=_parse_date_prefix(p.get("published_date"))[:4],
                        )
                        if "error" in scoring:
                            continue
                    new_id = _store_scored_paper(conn, p, scoring, pipeline_stage="citation_expand")
                    existing_ids.add(new_id)
                    norm_t = rules._normalize_title(p.get("title") or "")
                    if len(norm_t) > 12:
                        existing_titles.add(norm_t)
                    try:
                        if rel == "cites":
                            _db.add_connection(conn, pid, new_id, "cites", "openalex_graph", "backward reference")
                            added_refs += 1
                        else:
                            _db.add_connection(conn, new_id, pid, "cites", "openalex_graph", "forward citation")
                            added_cites += 1
                        edges_added += 1
                    except Exception:
                        pass
            if not dry_run:
                conn.commit()

        return {
            "seeds_processed": len(rows),
            "added_refs": added_refs,
            "added_cites": added_cites,
            "edges_added": edges_added,
        }
    finally:
        if own_conn:
            conn.close()


# ── Subcommand 3: Historical & Venue Backfill ─────────────────────────────────

def run_backfill(
    topic_key: str,
    limit: int = 20,
    min_citations: int = 20,
    year_to: Optional[int] = None,
    skip_llm: bool = False,
    dry_run: bool = False,
    conn=None,
) -> dict:
    """Backfill foundational & landmark papers across all venues for a topic."""
    spec = TOPIC_SEARCH_SPECS.get(topic_key)
    if not spec:
        raise ValueError(f"Unknown topic: {topic_key}. Options: {list(TOPIC_SEARCH_SPECS.keys())}")

    query = spec.get("foundational_query") or spec["query"]
    found = openalex.search_foundational(
        query=query,
        limit=limit,
        min_citations=min_citations,
        year_to=year_to,
    )

    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    try:
        existing_ids, existing_titles = _load_dedup_sets(conn)
        fresh = deduplicate_papers(found, existing_ids, existing_titles)
        stored = 0

        if not dry_run:
            for p in fresh:
                if skip_llm:
                    _, r_score, r_scores, _ = rules.screen_paper(
                        f"{p.get('title', '')} {p.get('abstract') or ''}",
                        min_score=0,
                        include_paused=(topic_key in _topic_map.get_paused_topics()),
                    )
                    scoring = {
                        "topic_scores": r_scores,
                        "primary_topic": topic_key,
                        "primary_score": r_score,
                        "relevance_rationale": "historical_backfill",
                    }
                else:
                    scoring = _llm.quick_score_paper(
                        title=p.get("title", ""),
                        abstract=p.get("abstract") or "",
                        venue=(p.get("_raw") or {}).get("venue", ""),
                        year=_parse_date_prefix(p.get("published_date"))[:4],
                    )
                    if "error" in scoring:
                        continue
                _store_scored_paper(conn, p, scoring, pipeline_stage="historical_backfill")
                stored += 1
            conn.commit()

        return {
            "topic": topic_key,
            "query": query,
            "fetched": len(found),
            "new": len(fresh),
            "stored": stored,
        }
    finally:
        if own_conn:
            conn.close()


# ── Subcommand 4: Living Topic Brief ──────────────────────────────────────────

def run_brief(topic_key: str, limit: int = 35, conn=None, output_path: Optional[str] = None) -> dict:
    """Build a foundational → evolution → frontier brief for one topic from DB."""
    topic_name = _topic_map.topic_key_to_name(topic_key)
    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    try:
        rows = conn.execute(
            """SELECT p.id, p.title, p.abstract, p.published_date, p.metadata, pts.score
               FROM papers p
               JOIN paper_topic_scores pts ON p.id = pts.paper_id
               WHERE pts.topic_key = ? AND pts.score >= 3
               ORDER BY pts.score DESC, COALESCE(CAST(json_extract(p.metadata, '$.s2_citations') AS INTEGER), 0) DESC, p.published_date DESC
               LIMIT ?""",
            (topic_key, limit),
        ).fetchall()

        papers = []
        for r in rows:
            meta = json.loads(r["metadata"] or "{}") if r["metadata"] else {}
            papers.append({
                "id": r["id"],
                "title": r["title"],
                "abstract": r["abstract"],
                "published_date": r["published_date"],
                "venue": meta.get("venue") or meta.get("s2_venue") or "",
                "citation_count": meta.get("s2_citations") or 0,
                "core_contribution": meta.get("core_contribution") or "",
                "score": r["score"],
            })

        if not papers:
            return {"error": f"No scored papers (score>=3) found for topic '{topic_key}'"}

        brief = _llm.build_topic_brief(topic_key, topic_name, papers)
        if "error" in brief:
            return brief

        md_lines = [
            f"# Topic Brief: {topic_name}",
            "",
            brief.get("overview", ""),
            "",
            "## 基础背景 / Foundational",
        ]
        for item in brief.get("foundational") or []:
            md_lines.append(f"- **`{item.get('paper_id', '')}` {item.get('title', '')}** — {item.get('why_foundational', '')}")
        md_lines.append("")
        md_lines.append("## 方法演进 / Evolution")
        for item in brief.get("evolution") or []:
            pids = ", ".join(item.get("paper_ids") or [])
            md_lines.append(f"- **{item.get('stage', '')}** ({pids}): {item.get('summary', '')}")
        md_lines.append("")
        md_lines.append("## 最新进展 / Frontier")
        for item in brief.get("frontier") or []:
            md_lines.append(f"- **`{item.get('paper_id', '')}` {item.get('title', '')}** — {item.get('breakthrough', '')}")
        md_lines.append("")
        md_lines.append("## 开放问题 / Open Gaps")
        for g in brief.get("open_gaps") or []:
            md_lines.append(f"- {g}")

        md_text = "\n".join(md_lines)
        _db.create_note(conn, "topic_brief", md_text, "final")
        conn.commit()

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(md_text)

        return {"topic": topic_key, "papers_used": len(papers), "brief": brief, "markdown": md_text}
    finally:
        if own_conn:
            conn.close()


def run_apply_verdicts(verdicts_path: str, source_label: str = "agy_gemini", conn=None) -> dict:
    """Import stronger-brain verdicts (e.g. from AGY Gemini review packet) into SQLite."""
    with open(verdicts_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()
    try:
        res = _apply_verdicts_to_db(conn, payload, source_label=source_label)
        conn.commit()
        return res
    finally:
        if own_conn:
            conn.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_dispatch():
    parser = argparse.ArgumentParser(description="Deterministic Literature Discovery Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_daily = sub.add_parser("daily", help="Run Stage 0-4 daily discovery cycle")
    p_daily.add_argument("--days", type=int, default=7)
    p_daily.add_argument("--topics", default="", help="Comma-separated topic keys (default: active, ai_fusion paused)")
    p_daily.add_argument("--sources", default="arxiv,openalex", help="Comma-separated: arxiv,openalex,s2")
    p_daily.add_argument("--min-rule-score", type=int, default=2)
    p_daily.add_argument("--batch-size", type=int, default=6)
    p_daily.add_argument("--max-deep-read", type=int, default=2)
    p_daily.add_argument("--max-push", type=int, default=3, help="Hard cap on papers pushed to Slack digest")
    p_daily.add_argument("--skip-llm", action="store_true")
    p_daily.add_argument("--skip-deep-read", action="store_true")
    p_daily.add_argument("--skip-triage", action="store_true")
    p_daily.add_argument("--no-packet", action="store_true", help="Skip exporting AGY Gemini review packet")
    p_daily.add_argument("--dry-run", action="store_true")
    p_daily.add_argument("--output", default="", help="Digest markdown output path")
    p_daily.add_argument("--slack-webhook", default=os.environ.get("LRA_SLACK_WEBHOOK", ""))

    p_av = sub.add_parser("apply-verdicts", help="Apply stronger-brain verdict JSON to DB (e.g. from AGY Gemini)")
    p_av.add_argument("--file", required=True)
    p_av.add_argument("--source", default="agy_gemini")

    p_exp = sub.add_parser("expand", help="Citation graph expansion (backward refs + forward cites)")
    p_exp.add_argument("--min-score", type=int, default=4)
    p_exp.add_argument("--limit-seeds", type=int, default=10)
    p_exp.add_argument("--per-paper-limit", type=int, default=15)
    p_exp.add_argument("--skip-llm", action="store_true")
    p_exp.add_argument("--dry-run", action="store_true")

    p_bf = sub.add_parser("backfill", help="Backfill foundational/landmark papers across all venues")
    p_bf.add_argument("--topic", required=True, choices=list(TOPIC_SEARCH_SPECS.keys()))
    p_bf.add_argument("--limit", type=int, default=20)
    p_bf.add_argument("--min-citations", type=int, default=20)
    p_bf.add_argument("--year-to", type=int, default=None)
    p_bf.add_argument("--skip-llm", action="store_true")
    p_bf.add_argument("--dry-run", action="store_true")

    p_br = sub.add_parser("brief", help="Generate living topic dossier (foundational → frontier)")
    p_br.add_argument("--topic", required=True)
    p_br.add_argument("--limit", type=int, default=35)
    p_br.add_argument("--output", default="")

    args = parser.parse_args()

    if args.command == "daily":
        topics = [t.strip() for t in args.topics.split(",") if t.strip()] or None
        sources = [s.strip() for s in args.sources.split(",") if s.strip()] or None
        res = run_daily(
            topics=topics,
            sources=sources,
            days=args.days,
            min_rule_score=args.min_rule_score,
            batch_size=args.batch_size,
            max_deep_read=args.max_deep_read,
            max_push=args.max_push,
            skip_llm=args.skip_llm,
            skip_deep_read=args.skip_deep_read,
            skip_triage=args.skip_triage,
            export_packet=not args.no_packet,
            dry_run=args.dry_run,
            output_path=args.output or None,
            slack_webhook=args.slack_webhook or None,
        )
        print(res["digest"])
    elif args.command == "apply-verdicts":
        res = run_apply_verdicts(args.file, source_label=args.source)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "expand":
        res = run_expand(
            min_score=args.min_score,
            limit_seeds=args.limit_seeds,
            per_paper_limit=args.per_paper_limit,
            skip_llm=args.skip_llm,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "backfill":
        res = run_backfill(
            topic_key=args.topic,
            limit=args.limit,
            min_citations=args.min_citations,
            year_to=args.year_to,
            skip_llm=args.skip_llm,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "brief":
        res = run_brief(topic_key=args.topic, limit=args.limit, output_path=args.output or None)
        print(res.get("markdown") or json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli_dispatch()
