"""Research idea pipeline for the Paper Discovery Agent.

Tracks research ideas discovered from papers — status,
priority, source papers, cross-references to notes,
and action items for follow-up.

Usage:
    python -m paper_signal.ideas list
    python -m paper_signal.ideas create --title "..." --desc "..." --source-papers "id1,id2"
    python -m paper_signal.ideas update-status --id 1 --status "validating"
    python -m paper_signal.ideas link --id 1 --paper-ids "id1,id2"
    python -m paper_signal.ideas todo
"""

import json
import sys
import argparse
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from . import db as _db


# ── Status model ──────────────────────────────────────────────────────────────

IDEA_STATUSES = {
    "backlog":     "rough idea from paper discovery — needs vetting",
    "investigating": "actively reading papers / running experiments on this idea",
    "validated":   "idea confirmed through lit review + first experiments",
    "active":      "currently implementing or writing about this idea",
    "on_hold":     "paused — promising but resources/time constrained",
    "abandoned":   "disconfirmed or superseded by better idea",
    "published":   "already covered by another paper (not novel for us)",
}


# ── CRUD ──────────────────────────────────────────────────────────────────────

def _connection() -> sqlite3.Connection:
    # Use same DB as the rest of the system
    return _db.get_connection()


def create_idea(
    title: str,
    description: str = "",
    status: str = "backlog",
    priority: int = 0,
    confidence: str = "",
    source_paper_ids: Optional[list[str]] = None,
    action_items: Optional[list[str]] = None,
    conn = None,  # optional: use caller's connection to avoid cross-DB writes
) -> dict:
    """Create a new research idea. Returns the full row as dict."""
    own_conn = conn is None
    if own_conn:
        conn = _connection()
    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """INSERT INTO research_ideas
           (title, description, status, priority, confidence,
            source_paper_ids, action_items, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            title,
            description,
            status,
            priority,
            confidence,
            json.dumps(source_paper_ids or []),
            json.dumps(action_items or []),
            now,
            now,
        ),
    )
    if own_conn:
        conn.commit()
    return _get_idea(conn, cursor.lastrowid)


def get_idea(idea_id: int) -> Optional[dict]:
    conn = _connection()
    return _get_idea(conn, idea_id)


def _get_idea(conn, idea_id: int) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM research_ideas WHERE id = ?", (idea_id,)
    ).fetchone()
    if not row:
        return None
    return _row_to_dict(row)


def update_idea_status(idea_id: int, status: str, confidence: str = "") -> dict:
    conn = _connection()
    conn.execute(
        """UPDATE research_ideas SET status = ?, confidence = ?,
           updated_at = ? WHERE id = ?""",
        (status, confidence, datetime.now(timezone.utc).isoformat(), idea_id),
    )
    conn.commit()
    return get_idea(idea_id)


def update_idea(
    idea_id: int,
    title: Optional[str] = None,
    description: Optional[str] = None,
    priority: Optional[int] = None,
    confidence: Optional[str] = None,
    action_items: Optional[list[str]] = None,
) -> dict:
    """Update mutable fields of a research idea."""
    conn = _connection()
    fields = []
    params = []

    if title is not None:
        fields.append("title = ?")
        params.append(title)
    if description is not None:
        fields.append("description = ?")
        params.append(description)
    if priority is not None:
        fields.append("priority = ?")
        params.append(priority)
    if confidence is not None:
        fields.append("confidence = ?")
        params.append(confidence)
    if action_items is not None:
        fields.append("action_items = ?")
        params.append(json.dumps(action_items))

    if not fields:
        return get_idea(idea_id)

    fields.append("updated_at = ?")
    params.append(datetime.now(timezone.utc).isoformat())
    params.append(idea_id)

    conn.execute(
        f"UPDATE research_ideas SET {', '.join(fields)} WHERE id = ?",
        params,
    )
    conn.commit()
    return get_idea(idea_id)


def link_idea_papers(idea_id: int, paper_ids: list[str]):
    """Merge additional papers into an idea's source list."""
    conn = _connection()
    idea = get_idea(idea_id)
    if not idea:
        return
    existing = set(idea["source_paper_ids"])
    existing.update(paper_ids)
    conn.execute(
        "UPDATE research_ideas SET source_paper_ids = ?, updated_at = ? WHERE id = ?",
        (json.dumps(list(existing)), datetime.now(timezone.utc).isoformat(), idea_id),
    )
    conn.commit()


def link_idea_notes(idea_id: int, note_ids: list[int]):
    """Merge notes into an idea's cross-reference list."""
    conn = _connection()
    idea = get_idea(idea_id)
    if not idea:
        return
    existing = set(idea.get("cross_ref_note_ids", []))
    existing.update(note_ids)
    conn.execute(
        "UPDATE research_ideas SET cross_ref_note_ids = ?, updated_at = ? WHERE id = ?",
        (json.dumps(list(existing)), datetime.now(timezone.utc).isoformat(), idea_id),
    )
    conn.commit()


def list_ideas(
    status: Optional[str] = None,
    priority_min: int = 0,
    limit: int = 20,
) -> list[dict]:
    """List research ideas, optionally filtered by status."""
    conn = _connection()
    q = "SELECT * FROM research_ideas WHERE priority >= ?"
    params = [priority_min]

    if status:
        q += " AND status = ?"
        params.append(status)

    q += " ORDER BY priority DESC, updated_at DESC LIMIT ?"
    params.append(limit)
    return _rows_to_dicts(conn.execute(q, params).fetchall())


def todo_list() -> list[dict]:
    """Get active ideas not abandoned/published (the todo list)."""
    conn = _connection()
    rows = conn.execute(
        """SELECT * FROM research_ideas
           WHERE status NOT IN ('abandoned', 'published')
           ORDER BY
             CASE status
               WHEN 'active' THEN 0
               WHEN 'validated' THEN 1
               WHEN 'investigating' THEN 2
               WHEN 'on_hold' THEN 3
               WHEN 'backlog' THEN 4
             END,
             priority DESC
        """
    ).fetchall()
    return _rows_to_dicts(rows)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_to_dict(row) -> dict:
    d = dict(row)
    d["source_paper_ids"] = json.loads(d.get("source_paper_ids", "[]"))
    d["cross_ref_note_ids"] = json.loads(d.get("cross_ref_note_ids", "[]"))
    d["action_items"] = json.loads(d.get("action_items", "[]"))
    return d


def _rows_to_dicts(rows) -> list[dict]:
    return [_row_to_dict(r) for r in rows]


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_dispatch():
    parser = argparse.ArgumentParser(description="Research idea pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list", help="List research ideas")
    sp.add_argument("--status")
    sp.add_argument("--min-priority", type=int, default=0)
    sp.add_argument("--limit", type=int, default=20)

    sp = sub.add_parser("todo", help="Show active idea todo list")

    sp = sub.add_parser("create", help="Create a new research idea")
    sp.add_argument("--title", required=True)
    sp.add_argument("--desc", dest="description", default="")
    sp.add_argument("--status", default="backlog")
    sp.add_argument("--priority", type=int, default=0)
    sp.add_argument("--confidence", default="")
    sp.add_argument("--source-papers", default="")
    sp.add_argument("--action-items", default="")

    sp = sub.add_parser("get", help="Get an idea by ID")
    sp.add_argument("--id", type=int, required=True, dest="idea_id")

    sp = sub.add_parser("update-status", help="Update idea status")
    sp.add_argument("--id", type=int, required=True, dest="idea_id")
    sp.add_argument("--status", required=True)
    sp.add_argument("--confidence", default="")

    sp = sub.add_parser("update", help="Update idea fields")
    sp.add_argument("--id", type=int, required=True, dest="idea_id")
    sp.add_argument("--title")
    sp.add_argument("--desc", dest="description")
    sp.add_argument("--priority", type=int)
    sp.add_argument("--confidence")
    sp.add_argument("--action-items")

    sp = sub.add_parser("link-papers", help="Link papers to an idea")
    sp.add_argument("--id", type=int, required=True, dest="idea_id")
    sp.add_argument("--paper-ids", required=True)

    sp = sub.add_parser("link-notes", help="Link notes to an idea")
    sp.add_argument("--id", type=int, required=True, dest="idea_id")
    sp.add_argument("--note-ids", required=True)

    args = parser.parse_args()

    try:
        if args.command == "list":
            _print_json(list_ideas(args.status, args.min_priority, args.limit))
        elif args.command == "todo":
            _print_json(todo_list())
        elif args.command == "create":
            paper_ids = [x.strip() for x in args.source_papers.split(",") if x.strip()]
            items = [x.strip() for x in args.action_items.split("|") if x.strip()] if args.action_items else None
            idea = create_idea(
                args.title, args.description, args.status,
                args.priority, args.confidence, paper_ids, items,
            )
            _print_json(idea)
        elif args.command == "get":
            _print_json(get_idea(args.idea_id) or {"error": "not found"})
        elif args.command == "update-status":
            _print_json(update_idea_status(args.idea_id, args.status, args.confidence))
        elif args.command == "update":
            items = None
            if args.action_items:
                items = [x.strip() for x in args.action_items.split("|") if x.strip()]
            _print_json(update_idea(
                args.idea_id, args.title, args.description,
                args.priority, args.confidence, items,
            ))
        elif args.command == "link-papers":
            link_idea_papers(args.idea_id, [x.strip() for x in args.paper_ids.split(",") if x.strip()])
            _print_json({"ok": True})
        elif args.command == "link-notes":
            link_idea_notes(args.idea_id, [int(x.strip()) for x in args.note_ids.split(",") if x.strip()])
            _print_json({"ok": True})
    except Exception as e:
        _print_json({"error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    _cli_dispatch()
