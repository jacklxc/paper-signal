"""Portfolio-level synthesis runner — closes the feedback loop and generates
cross-thread insights.

This is the "product" layer on top of the hardened infrastructure. Run it
periodically (e.g., weekly) to:

  1. Review recent feedback and adjust interest signals
  2. Discover cross-thread connections between papers
  3. Identify knowledge gaps across the portfolio
  4. Generate portfolio-level research ideas
  5. Rank ideas against active projects
  6. Produce a traceable health summary

Usage:
    python -m paper_signal.synthesis_runner run
    python -m paper_signal.synthesis_runner run --mini   # skip LLM, just health
    python -m paper_signal.synthesis_runner health        # stats only
"""

import json
import os
import sys
import time
import argparse
from datetime import datetime, timezone
from typing import Optional

from . import db as _db
from . import rules
from . import ideas as _ideas
from . import topic_map as _topic_map
from . import deepseek_client as _llm


# ── F6: Observability — per-run health ───────────────────────────────────────

class RunHealth:
    """Tracks everything that happened in a synthesis run for the digest."""

    def __init__(self):
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.papers_screened = 0
        self.papers_deep_read = 0
        self.cross_thread_connections = 0
        self.knowledge_gaps = 0
        self.portfolio_ideas = 0
        self.spend_usd = 0.0
        self.errors: list[str] = []

    def to_summary(self) -> str:
        spend = self.spend_usd
        lines = [
            f"## Synthesis Run: {self.started_at[:19]}",
            f"",
            f"**Papers screened:** {self.papers_screened}",
            f"**Papers deep-read:** {self.papers_deep_read}",
            f"**Cross-thread connections:** {self.cross_thread_connections}",
            f"**Knowledge gaps:** {self.knowledge_gaps}",
            f"**Portfolio ideas:** {self.portfolio_ideas}",
            f"**Spend:** ${spend:.4f}",
        ]
        if self.errors:
            lines.append(f"**Errors:** {len(self.errors)}")
            for e in self.errors[:5]:
                lines.append(f"  - {e}")
        return "\n".join(lines)


# ── F1: Feedback loop — load recent user signals ─────────────────────────────

def _load_feedback_context(conn, days: int = 30) -> str:
    """Load recent user feedback for injection into LLM context."""
    rows = conn.execute(
        """SELECT p.title, f.feedback, f.note, f.created_at
           FROM feedback f
           JOIN papers p ON f.paper_id = p.id
           WHERE f.created_at >= datetime('now', ?)
           ORDER BY f.created_at DESC
           LIMIT 30""",
        (f"-{days} days",),
    ).fetchall()

    if not rows:
        return "(no recent feedback)"

    lines = ["Recent user feedback on paper relevance:"]
    for r in rows:
        title = (r["title"] or "")[:80]
        fb = r["feedback"]
        note_val = r["note"] or ""
        note = f" ({note_val})" if note_val else ""
        lines.append(f"  - [{fb}] {title}{note}")
    return "\n".join(lines)


def _load_pursued_ideas(conn) -> str:
    """Load ideas the user has actually pursued (status beyond backlog)."""
    rows = conn.execute(
        """SELECT title, description, status, priority
           FROM research_ideas
           WHERE status NOT IN ('backlog', 'abandoned', 'published')
           ORDER BY priority DESC"""
    ).fetchall()

    if not rows:
        return "(no pursued ideas)"

    lines = ["Ideas the user is actively working on or investigating:"]
    for r in rows:
        desc = r["description"] or ""
        lines.append(f"  [{r['status']}] P{r['priority']} {r['title']}: {desc[:120]}")
    return "\n".join(lines)


# ── F4: Active work anchor ───────────────────────────────────────────────────

def _load_active_projects(conn) -> str:
    """Build a view of what the researcher is working on now, from ideas + feedback."""
    active_ideas = conn.execute(
        """SELECT title, description FROM research_ideas
           WHERE status IN ('active', 'validated', 'investigating')
           ORDER BY priority DESC LIMIT 5"""
    ).fetchall()

    # Also check for the researcher papers as "own work" signals
    own_papers = conn.execute(
        """SELECT title, published_date
           FROM papers
           WHERE json_extract(metadata, '$.is_own_paper') = 1
           ORDER BY published_date DESC LIMIT 5"""
    ).fetchall()

    lines = ["=== Active Projects ==="]
    if active_ideas:
        lines.append("Actively pursued research ideas:")
        for r in active_ideas:
            desc = r["description"] or ""
            lines.append(f"  - {r['title']}: {desc[:150]}")
    if own_papers:
        lines.append("Recent own papers:")
        for r in own_papers:
            year = (r["published_date"] or "")[:4]
            lines.append(f"  - [{year}] {r['title'][:80]}")
    if not active_ideas and not own_papers:
        lines.append("(no active projects or own papers detected)")
    return "\n".join(lines)


# ── F2+F3: Portfolio-level synthesis & ideation ──────────────────────────────

def _build_paper_section(conn, limit: int = 40) -> str:
    """Build a representative cross-section of papers with their topic scores."""
    rows = conn.execute(
        """SELECT p.id, p.title, pts.topic_key, pts.score
           FROM papers p
           JOIN paper_topic_scores pts ON p.id = pts.paper_id
           WHERE pts.score >= 2
           ORDER BY pts.score DESC, p.fetched_at DESC
           LIMIT ?""",
        (limit * 8,),  # up to 8 topics per paper
    ).fetchall()

    by_paper = {}
    for r in rows:
        pid = r["id"]
        if pid not in by_paper:
            by_paper[pid] = {"title": r["title"], "scores": {}}
        by_paper[pid]["scores"][r["topic_key"]] = r["score"]

    lines = []
    for pid, info in sorted(by_paper.items()):
        scores_str = ", ".join(f"{k}={v}" for k, v in sorted(info["scores"].items()) if v >= 3)
        if scores_str:
            lines.append(f"  [{pid}] {info['title'][:100]} (scores: {scores_str})")

    return "\n".join(lines[:limit])


def _build_ideas_section(conn) -> str:
    """Build a summary of the existing idea pipeline."""
    rows = conn.execute(
        """SELECT title, description, status, priority
           FROM research_ideas
           WHERE status NOT IN ('abandoned', 'published')
           ORDER BY priority DESC LIMIT 20"""
    ).fetchall()

    if not rows:
        return "(none)"

    lines = []
    for r in rows:
        desc = r["description"] or ""
        lines.append(f"  [{r['status']}] P{r['priority']} {r['title'][:80]}: {desc[:100]}")
    return "\n".join(lines)


# ── F5: Provenance — store results with evidence ─────────────────────────────

def _store_portfolio_results(conn, synthesis: dict, run_id: int):
    """Store portfolio synthesis results with full provenance."""

    # Store cross-thread connections
    for c in synthesis.get("cross_thread_connections", []):
        try:
            evidence = json.dumps(c.get("evidence_paper_ids", []))
            note_content = f"Cross-thread insight: {c.get('from_thread','')} → {c.get('to_thread','')}\n\n{c.get('insight','')}\n\nEvidence: {evidence}"
            note_id = _db.create_note(conn, "cross_thread_synthesis", note_content, "final")

            # Link evidence papers
            for pid in c.get("evidence_paper_ids", []):
                if pid:
                    try:
                        _db.link_note_paper(conn, note_id, pid)
                    except Exception:
                        pass
        except Exception as e:
            print(f"  [WARN] Failed to store cross-thread connection: {e}", file=sys.stderr)

    # Store knowledge gaps as notes
    for g in synthesis.get("knowledge_gaps", []):
        try:
            content = f"Knowledge Gap: {g.get('area','')}\n\nWhy important: {g.get('why_important','')}\n\nSuggested direction: {g.get('suggested_direction','')}"
            _db.create_note(conn, "knowledge_gap", content, "draft")
        except Exception as e:
            print(f"  [WARN] Failed to store knowledge gap: {e}", file=sys.stderr)

    # Store portfolio-level ideas with provenance
    for idea in synthesis.get("portfolio_ideas", []):
        try:
            _ideas.create_idea(
                title=idea.get("title", ""),
                description=idea.get("description", ""),
                status="backlog",
                priority=idea.get("priority", 3),
                confidence=idea.get("confidence", "medium"),
                source_paper_ids=idea.get("grounded_in", []),
                action_items=idea.get("action_items", []),
                conn=conn,
            )
        except Exception as e:
            print(f"  [WARN] Failed to store portfolio idea: {e}", file=sys.stderr)

    # Store convergence signals as notes
    for sig in synthesis.get("convergence_signals", []):
        try:
            papers = ", ".join(sig.get("papers", []))
            content = f"Convergence Signal: {sig.get('theme','')}\n\nPapers: {papers}\n\nImplication: {sig.get('implication','')}"
            note_id = _db.create_note(conn, "convergence_signal", content, "draft")
            for pid in sig.get("papers", []):
                if pid:
                    try:
                        _db.link_note_paper(conn, note_id, pid)
                    except Exception:
                        pass
        except Exception as e:
            print(f"  [WARN] Failed to store convergence signal: {e}", file=sys.stderr)

    # Store strategic summary
    if synthesis.get("strategic_summary"):
        _db.create_note(conn, "strategic_summary", synthesis["strategic_summary"], "final")


# ── Main runner ──────────────────────────────────────────────────────────────

def run_synthesis(mini: bool = False, conn=None) -> RunHealth:
    """Run a full portfolio synthesis pass.

    Args:
        mini: If True, skip LLM — just produce health summary
        conn: Existing DB connection (optional)

    Returns RunHealth with summary.
    """
    health = RunHealth()
    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    run_id = _db.start_run(conn)

    try:
        # ── F1: Load feedback context ──
        print("[Synthesis] Loading feedback context...", file=sys.stderr)
        feedback_ctx = _load_feedback_context(conn)
        pursued = _load_pursued_ideas(conn)

        # ── F4: Active projects ──
        active_projects = _load_active_projects(conn)

        # ── Paper cross-section ──
        print("[Synthesis] Building paper cross-section...", file=sys.stderr)
        paper_section = _build_paper_section(conn)
        health.papers_screened = conn.execute("SELECT COUNT(*) FROM papers WHERE id IN (SELECT paper_id FROM paper_topic_scores)").fetchone()[0]

        # ── Ideas section ──
        ideas_section = _build_ideas_section(conn)

        if mini:
            print("[Synthesis] Mini mode — skipping LLM", file=sys.stderr)
            synthesis = {}
        else:
            # ── F2+F3: Run portfolio synthesis ──
            print("[Synthesis] Running portfolio-level synthesis (LLM)...", file=sys.stderr)
            synthesis = _llm.portfolio_synthesize(
                paper_section=paper_section,
                ideas_section=ideas_section,
                feedback_section=f"{feedback_ctx}\n\n{pursued}",
                active_projects=active_projects,
            )

            if "error" in synthesis:
                health.errors.append(f"Portfolio synthesis: {synthesis['error']}")
            else:
                health.cross_thread_connections = len(synthesis.get("cross_thread_connections", []))
                health.knowledge_gaps = len(synthesis.get("knowledge_gaps", []))
                health.portfolio_ideas = len(synthesis.get("portfolio_ideas", []))

                # ── F5: Store with provenance ──
                print("[Synthesis] Storing results with provenance...", file=sys.stderr)
                _store_portfolio_results(conn, synthesis, run_id)

        # ── Update run record ──
        health.spend_usd = _llm.get_spend()
        _llm.reset_spend()

        summary_text = health.to_summary()
        _db.update_run(
            conn, run_id,
            status="success",
            papers_assessed=health.papers_screened,
            papers_discovered=health.papers_deep_read,
            connections_added=health.cross_thread_connections,
            notes_written=health.knowledge_gaps + health.portfolio_ideas,
            summary=summary_text,
            error="; ".join(health.errors) if health.errors else None,
        )

        if own_conn:
            conn.commit()

    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        health.errors.append(str(e))
        try:
            _db.update_run(conn, run_id, status="failed", error=str(e))
            if own_conn:
                conn.commit()
        except Exception:
            pass

    finally:
        if own_conn:
            try:
                conn.close()
            except Exception:
                pass

    print(health.to_summary(), file=sys.stderr)
    return health


def health_check(conn=None) -> dict:
    """Quick health check without any LLM calls.

    Returns dict with DB stats + recent run status.
    """
    own_conn = conn is None
    if own_conn:
        conn = _db.get_connection()

    stats = _db.get_stats(conn)
    last_runs = _db.last_runs(conn, limit=3)

    # Count ideas by status
    ideas_by_status = {}
    for row in conn.execute(
        "SELECT status, COUNT(*) c FROM research_ideas GROUP BY status"
    ).fetchall():
        ideas_by_status[row["status"]] = row["c"]

    # Recent feedback
    recent_fb = _load_feedback_context(conn)

    result = {
        "db_stats": stats,
        "ideas_by_status": ideas_by_status,
        "last_runs": [dict(r) for r in last_runs],
        "recent_feedback": recent_fb != "(no recent feedback)",
    }

    if own_conn:
        conn.close()

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_dispatch():
    parser = argparse.ArgumentParser(description="Portfolio synthesis runner")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("run", help="Run full portfolio synthesis")
    sp.add_argument("--mini", action="store_true", help="Skip LLM, health stats only")

    sp = sub.add_parser("health", help="Quick health check (no LLM)")

    args = parser.parse_args()

    if args.command == "run":
        run_synthesis(mini=args.mini)
    elif args.command == "health":
        result = health_check()
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    _cli_dispatch()
