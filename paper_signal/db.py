"""
SQLite database layer for the Paper Discovery Agent.

Full schema per DESIGN.md:
  papers          — canonical paper catalog
  connections     — knowledge graph (citation + agent-reasoned links)
  threads         — research topic organization
  thread_papers   — papers linked to threads
  notes           — agent long-term memory (paper_notes, thread_notes, ideas, reviews)
  note_papers     — which papers a note references
  note_children   — hierarchical note tree
  assessments     — relevance scoring
  feedback        — user signals
  runs            — audit trail

Two interfaces:
  1. Python API — functions taking Connection or db_path
  2. CLI — python -m paper_signal.db <command> [args]
"""

import sqlite3
import json
import os
import sys
import argparse
from datetime import datetime, timezone
from typing import Optional

from . import config

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_DB_PATH = config.get_db_path()


def _db_path(path: Optional[str] = None) -> str:
    if path:
        return path
    p = os.environ.get("LRA_DB_PATH")
    if p:
        return p
    return os.path.abspath(DEFAULT_DB_PATH)


def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


# ── Schema (10 tables) ───────────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '[]',
    abstract TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    published_date TEXT,
    categories TEXT NOT NULL DEFAULT '[]',
    local_path TEXT,
    full_text TEXT DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}',
    is_seed INTEGER DEFAULT 1,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS connections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_a TEXT NOT NULL REFERENCES papers(id),
    paper_b TEXT NOT NULL REFERENCES papers(id),
    relation_type TEXT NOT NULL,
    source TEXT NOT NULL,
    agent_note TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(paper_a, paper_b, relation_type)
);

CREATE TABLE IF NOT EXISTS threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    parent_thread_id INTEGER REFERENCES threads(id),
    status TEXT DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS thread_papers (
    thread_id INTEGER REFERENCES threads(id),
    paper_id TEXT REFERENCES papers(id),
    added_at TEXT NOT NULL,
    PRIMARY KEY (thread_id, paper_id)
);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT DEFAULT 'draft',
    supersedes_note_id INTEGER REFERENCES notes(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS note_papers (
    note_id INTEGER REFERENCES notes(id),
    paper_id TEXT REFERENCES papers(id),
    PRIMARY KEY (note_id, paper_id)
);

CREATE TABLE IF NOT EXISTS note_children (
    parent_note_id INTEGER REFERENCES notes(id),
    child_note_id INTEGER REFERENCES notes(id),
    PRIMARY KEY (parent_note_id, child_note_id)
);

CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id),
    run_id INTEGER REFERENCES runs(id),
    relevance_score INTEGER CHECK(relevance_score BETWEEN 0 AND 5),
    relevance_rationale TEXT,
    assessed_at TEXT NOT NULL,
    UNIQUE(paper_id, run_id)
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id),
    feedback TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT DEFAULT 'running',
    papers_discovered INTEGER DEFAULT 0,
    papers_assessed INTEGER DEFAULT 0,
    connections_added INTEGER DEFAULT 0,
    notes_written INTEGER DEFAULT 0,
    threads_created INTEGER DEFAULT 0,
    summary TEXT,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_connections_a ON connections(paper_a);
CREATE INDEX IF NOT EXISTS idx_connections_b ON connections(paper_b);
CREATE INDEX IF NOT EXISTS idx_assessments_paper ON assessments(paper_id);
CREATE INDEX IF NOT EXISTS idx_assessments_run ON assessments(run_id);
CREATE INDEX IF NOT EXISTS idx_assessments_score ON assessments(relevance_score);
CREATE INDEX IF NOT EXISTS idx_feedback_paper ON feedback(paper_id);
CREATE INDEX IF NOT EXISTS idx_thread_papers_thread ON thread_papers(thread_id);
CREATE INDEX IF NOT EXISTS idx_thread_papers_paper ON thread_papers(paper_id);
CREATE INDEX IF NOT EXISTS idx_note_papers_note ON note_papers(note_id);
CREATE INDEX IF NOT EXISTS idx_note_papers_paper ON note_papers(paper_id);
CREATE INDEX IF NOT EXISTS idx_threads_status ON threads(status);
CREATE INDEX IF NOT EXISTS idx_notes_type_status ON notes(type, status);

CREATE TABLE IF NOT EXISTS research_ideas (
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
CREATE INDEX IF NOT EXISTS idx_research_ideas_status ON research_ideas(status);

CREATE TABLE IF NOT EXISTS paper_topic_scores (
    paper_id TEXT NOT NULL REFERENCES papers(id),
    topic_key TEXT NOT NULL,
    score INTEGER NOT NULL CHECK(score BETWEEN 0 AND 5),
    PRIMARY KEY (paper_id, topic_key)
);

CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id TEXT NOT NULL REFERENCES papers(id),
    author_name TEXT NOT NULL,
    position INTEGER DEFAULT 0,
    PRIMARY KEY (paper_id, author_name)
);
CREATE INDEX IF NOT EXISTS idx_paper_authors_name ON paper_authors(author_name);

CREATE TABLE IF NOT EXISTS paper_tags (
    paper_id TEXT NOT NULL REFERENCES papers(id),
    tag TEXT NOT NULL,
    tag_type TEXT NOT NULL,
    PRIMARY KEY (paper_id, tag, tag_type)
);
CREATE INDEX IF NOT EXISTS idx_paper_tags_tag ON paper_tags(tag);
CREATE INDEX IF NOT EXISTS idx_paper_tags_type ON paper_tags(tag_type);
"""

# ── Migration for upgraded schemas ────────────────────────────────────────────

_MIGRATION_SQL = """
ALTER TABLE papers ADD COLUMN full_text TEXT DEFAULT '';
ALTER TABLE papers ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}';
ALTER TABLE papers ADD COLUMN is_seed INTEGER DEFAULT 1;
"""


def _run_migration(conn: sqlite3.Connection):
    """Run schema migrations column-by-column so a single failure doesn't abort the rest."""
    migrations = [
        ("papers", "full_text", "TEXT DEFAULT ''"),
        ("papers", "metadata", "TEXT NOT NULL DEFAULT '{}'"),
        ("papers", "is_seed", "INTEGER DEFAULT 1"),
    ]
    for table, column, col_def in migrations:
        try:
            existing = conn.execute(f"PRAGMA table_info({table})").fetchall()
            col_names = {row[1] for row in existing}
            if column not in col_names:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
        except Exception:
            pass  # column already exists or table missing


# ── Connection ────────────────────────────────────────────────────────────────

def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    _ensure_dir(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA_SQL)
    _run_migration(conn)
    return conn


# ── Paper CRUD ────────────────────────────────────────────────────────────────

def upsert_paper(conn: sqlite3.Connection, paper: dict) -> bool:
    """Insert or update a paper record. Returns True if new.
    Uses UPSERT to preserve existing full_text, metadata, and is_seed on re-discovery."""
    existing = conn.execute(
        "SELECT id, full_text, metadata, is_seed FROM papers WHERE id = ?", (paper["id"],)
    ).fetchone()

    if existing:
        # Update discovery columns only; preserve analysis data from prior import
        conn.execute(
            """UPDATE papers SET
               source = ?, title = ?, authors = ?, abstract = ?, url = ?,
               published_date = ?, categories = ?, local_path = ?, fetched_at = ?
               WHERE id = ?""",
            (
                paper.get("source", "arxiv"),
                paper.get("title", ""),
                json.dumps(paper.get("authors", [])),
                paper.get("abstract", ""),
                paper.get("url", ""),
                paper.get("published_date"),
                json.dumps(paper.get("categories", [])),
                paper.get("local_path"),
                paper.get("fetched_at", datetime.now(timezone.utc).isoformat()),
                paper["id"],
            ),
        )
        return False
    else:
        conn.execute(
            """INSERT INTO papers
               (id, source, title, authors, abstract, url, published_date,
                categories, local_path, full_text, metadata, is_seed, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                paper["id"],
                paper.get("source", "arxiv"),
                paper.get("title", ""),
                json.dumps(paper.get("authors", [])),
                paper.get("abstract", ""),
                paper.get("url", ""),
                paper.get("published_date"),
                json.dumps(paper.get("categories", [])),
                paper.get("local_path"),
                paper.get("full_text", ""),
                paper.get("metadata", "{}"),
                paper.get("is_seed", 1),
                paper.get("fetched_at", datetime.now(timezone.utc).isoformat()),
            ),
        )
        return True


def paper_exists(conn: sqlite3.Connection, paper_id: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM papers WHERE id = ?", (paper_id,)).fetchone()
        is not None
    )


def get_paper(conn: sqlite3.Connection, paper_id: str) -> Optional[dict]:
    row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["authors"] = json.loads(d.get("authors", "[]"))
    d["categories"] = json.loads(d.get("categories", "[]"))
    return d


def save_full_text(conn: sqlite3.Connection, paper_id: str, text: str):
    """Store extracted full paper text."""
    conn.execute(
        "UPDATE papers SET full_text = ? WHERE id = ?", (text, paper_id)
    )
    conn.commit()


def get_full_text(conn: sqlite3.Connection, paper_id: str) -> Optional[str]:
    """Retrieve stored full paper text."""
    row = conn.execute(
        "SELECT full_text FROM papers WHERE id = ?", (paper_id,)
    ).fetchone()
    if not row or not row["full_text"]:
        return None
    return row["full_text"]


def save_metadata(conn: sqlite3.Connection, paper_id: str, meta: dict):
    """Store structured analysis metadata as JSON.
    Accepts dict; always json.dumps before storing."""
    conn.execute(
        "UPDATE papers SET metadata = ? WHERE id = ?",
        (json.dumps(meta), paper_id),
    )
    conn.commit()


def get_metadata(conn: sqlite3.Connection, paper_id: str) -> dict:
    """Retrieve structured metadata."""
    row = conn.execute(
        "SELECT metadata FROM papers WHERE id = ?", (paper_id,)
    ).fetchone()
    if not row or not row["metadata"]:
        return {}
    return json.loads(row["metadata"])


def save_topic_scores(conn: sqlite3.Connection, paper_id: str, scores: dict):
    """Store per-topic relevance scores."""
    conn.execute("DELETE FROM paper_topic_scores WHERE paper_id = ?", (paper_id,))
    for topic_key, score in scores.items():
        if score is not None and isinstance(score, (int, float)):
            conn.execute(
                "INSERT OR REPLACE INTO paper_topic_scores (paper_id, topic_key, score) VALUES (?, ?, ?)",
                (paper_id, topic_key, int(score)),
            )


def get_topic_scores(conn: sqlite3.Connection, paper_id: str) -> dict:
    """Retrieve per-topic scores for a paper."""
    rows = conn.execute(
        "SELECT topic_key, score FROM paper_topic_scores WHERE paper_id = ?",
        (paper_id,),
    ).fetchall()
    return {r["topic_key"]: r["score"] for r in rows}


def save_authors(conn: sqlite3.Connection, paper_id: str, authors: list):
    """Store structured author entries."""
    conn.execute("DELETE FROM paper_authors WHERE paper_id = ?", (paper_id,))
    for i, name in enumerate(authors):
        if name and name.strip():
            conn.execute(
                "INSERT OR IGNORE INTO paper_authors (paper_id, author_name, position) VALUES (?, ?, ?)",
                (paper_id, name.strip(), i),
            )


def save_tags(conn: sqlite3.Connection, paper_id: str, tags: dict):
    """Store structured tags. tags={'model': ['Qwen3',...], 'method': ['RL',...], 'dataset': ['SWE-bench',...]}"""
    conn.execute("DELETE FROM paper_tags WHERE paper_id = ?", (paper_id,))
    for tag_type, tag_list in tags.items():
        if not tag_list:
            continue
        for tag in tag_list:
            if tag and str(tag).strip():
                conn.execute(
                    "INSERT OR IGNORE INTO paper_tags (paper_id, tag, tag_type) VALUES (?, ?, ?)",
                    (paper_id, str(tag).strip(), tag_type),
                )


def search_by_tag(conn: sqlite3.Connection, tag: str, tag_type: Optional[str] = None) -> list[dict]:
    """Search papers by a specific tag (e.g. model='Qwen3', method='RL')."""
    q = """SELECT DISTINCT p.id, p.title, p.published_date FROM papers p
           JOIN paper_tags pt ON p.id = pt.paper_id
           WHERE pt.tag LIKE ?"""
    params = [f"%{tag}%"]
    if tag_type:
        q += " AND pt.tag_type = ?"
        params.append(tag_type)
    q += " ORDER BY p.published_date DESC LIMIT 50"
    return _rows_to_dicts(conn.execute(q, params).fetchall())


def search_by_author(conn: sqlite3.Connection, author_name: str) -> list[dict]:
    """Search papers by author name (supports partial match)."""
    rows = conn.execute(
        """SELECT DISTINCT p.id, p.title, p.published_date FROM papers p
           JOIN paper_authors pa ON p.id = pa.paper_id
           WHERE pa.author_name LIKE ?
           ORDER BY p.published_date DESC LIMIT 50""",
        (f"%{author_name}%",),
    ).fetchall()
    return _rows_to_dicts(rows)


def get_papers_missing_full_text(
    conn: sqlite3.Connection, limit: int = 10
) -> list[dict]:
    """Get assessed (score >= 3) papers that need full text."""
    rows = conn.execute(
        """SELECT p.* FROM papers p
           JOIN assessments a ON p.id = a.paper_id
           WHERE (p.full_text IS NULL OR p.full_text = '')
             AND a.relevance_score >= 3
           ORDER BY a.relevance_score DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()
    return _rows_to_dicts(rows)


def list_recent(
    conn: sqlite3.Connection,
    limit: int = 50,
    days: int = 30,
    source: Optional[str] = None,
) -> list[dict]:
    """List recently published papers (by published_date, not fetched_at)."""
    q = "SELECT * FROM papers WHERE published_date >= date('now', ?)"
    params = [f"-{days} days"]
    if source:
        q += " AND source = ?"
        params.append(source)
    q += " ORDER BY published_date DESC LIMIT ?"
    params.append(limit)
    return _rows_to_dicts(conn.execute(q, params).fetchall())


def list_unassessed(
    conn: sqlite3.Connection,
    limit: int = 30,
    min_abstract: int = 0,
) -> list[dict]:
    q = """SELECT p.* FROM papers p
           LEFT JOIN assessments a ON p.id = a.paper_id
           WHERE a.id IS NULL"""
    params = []
    if min_abstract > 0:
        q += " AND length(p.abstract) >= ?"
        params.append(min_abstract)
    q += " ORDER BY p.fetched_at DESC LIMIT ?"
    params.append(limit)
    return _rows_to_dicts(conn.execute(q, params).fetchall())


def list_assessed(
    conn: sqlite3.Connection,
    min_score: int = 0,
    limit: int = 50,
    recency_days: Optional[int] = None,
) -> list[dict]:
    """List assessed papers with recency-aware ranking.

    Args:
        min_score: minimum relevance score
        limit: max results
        recency_days: if set, only papers published within this many days.
                      Older papers are excluded from the digest to prevent staleness.
    """
    q = """SELECT p.*, a.relevance_score, a.relevance_rationale, a.assessed_at, a.run_id
           FROM papers p
           JOIN assessments a ON p.id = a.paper_id
           WHERE a.relevance_score >= ?"""
    params = [min_score]
    if recency_days is not None:
        q += " AND p.published_date >= date('now', ?)"
        params.append(f"-{recency_days} days")
    # Rank by recency × score: recent + relevant papers surface to top
    q += """ ORDER BY
             CASE WHEN p.published_date >= date('now', '-30 days') THEN a.relevance_score + 2
                  WHEN p.published_date >= date('now', '-90 days') THEN a.relevance_score + 1
                  ELSE a.relevance_score
             END DESC,
             p.published_date DESC
           LIMIT ?"""
    params.append(limit)
    rows = conn.execute(q, params).fetchall()
    return _rows_to_dicts(rows)


# ── Assessment ────────────────────────────────────────────────────────────────

def save_assessment(
    conn: sqlite3.Connection,
    paper_id: str,
    relevance_score: int,
    relevance_rationale: str,
    run_id: Optional[int] = None,
):
    # Delete existing assessment for this (paper_id, run_id) first to avoid
    # the NULL-is-distinct SQLite behavior on the UNIQUE(paper_id, run_id) constraint.
    if run_id is not None:
        conn.execute(
            "DELETE FROM assessments WHERE paper_id = ? AND run_id = ?",
            (paper_id, run_id),
        )
    else:
        conn.execute(
            "DELETE FROM assessments WHERE paper_id = ? AND run_id IS NULL",
            (paper_id,),
        )
    conn.execute(
        """INSERT INTO assessments
           (paper_id, run_id, relevance_score, relevance_rationale, assessed_at)
           VALUES (?, ?, ?, ?, ?)""",
        (
            paper_id,
            run_id,
            relevance_score,
            relevance_rationale,
            datetime.now(timezone.utc).isoformat(),
        ),
    )


# ── Connections ───────────────────────────────────────────────────────────────

def add_connection(
    conn: sqlite3.Connection,
    paper_a: str,
    paper_b: str,
    relation_type: str,
    source: str,
    agent_note: Optional[str] = None,
):
    conn.execute(
        """INSERT OR IGNORE INTO connections
           (paper_a, paper_b, relation_type, source, agent_note, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            paper_a,
            paper_b,
            relation_type,
            source,
            agent_note,
            datetime.now(timezone.utc).isoformat(),
        ),
    )


def list_connections(conn: sqlite3.Connection, paper_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT * FROM connections
           WHERE paper_a = ? OR paper_b = ?
           ORDER BY created_at DESC""",
        (paper_id, paper_id),
    ).fetchall()
    return [dict(r) for r in rows]


# ── Threads ───────────────────────────────────────────────────────────────────

def create_thread(
    conn: sqlite3.Connection, name: str, description: str = ""
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        "INSERT INTO threads (name, description, status, created_at, updated_at) VALUES (?, ?, 'active', ?, ?)",
        (name, description, now, now),
    )
    return cursor.lastrowid


def update_thread(
    conn: sqlite3.Connection,
    thread_id: int,
    name: Optional[str] = None,
    description: Optional[str] = None,
    status: Optional[str] = None,
):
    updates = {}
    if name is not None:
        updates["name"] = name
    if description is not None:
        updates["description"] = description
    if status is not None:
        updates["status"] = status
    if not updates:
        return
    updates["updated_at"] = datetime.now(timezone.utc).isoformat()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [thread_id]
    conn.execute(f"UPDATE threads SET {set_clause} WHERE id = ?", values)


def list_threads(conn: sqlite3.Connection, status: Optional[str] = "active") -> list[dict]:
    if status:
        rows = conn.execute(
            "SELECT * FROM threads WHERE status = ? ORDER BY updated_at DESC", (status,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM threads ORDER BY updated_at DESC").fetchall()
    return [dict(r) for r in rows]


def link_thread(conn: sqlite3.Connection, thread_id: int, paper_id: str):
    conn.execute(
        "INSERT OR IGNORE INTO thread_papers (thread_id, paper_id, added_at) VALUES (?, ?, ?)",
        (thread_id, paper_id, datetime.now(timezone.utc).isoformat()),
    )


def get_thread_papers(conn: sqlite3.Connection, thread_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT p.* FROM papers p
           JOIN thread_papers tp ON p.id = tp.paper_id
           WHERE tp.thread_id = ?
           ORDER BY p.published_date DESC""",
        (thread_id,),
    ).fetchall()
    return _rows_to_dicts(rows)


# ── Notes ─────────────────────────────────────────────────────────────────────

def create_note(
    conn: sqlite3.Connection,
    note_type: str,
    content: str,
    status: str = "draft",
    supersedes_note_id: Optional[int] = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """INSERT INTO notes (type, content, status, created_at, updated_at, supersedes_note_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (note_type, content, status, now, now, supersedes_note_id),
    )
    return cursor.lastrowid


def update_note(
    conn: sqlite3.Connection,
    note_id: int,
    content: Optional[str] = None,
    status: Optional[str] = None,
):
    updates = {"updated_at": datetime.now(timezone.utc).isoformat()}
    if content is not None:
        updates["content"] = content
    if status is not None:
        updates["status"] = status
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [note_id]
    conn.execute(f"UPDATE notes SET {set_clause} WHERE id = ?", values)


def get_note(conn: sqlite3.Connection, note_id: int) -> Optional[dict]:
    row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
    return dict(row) if row else None


def list_notes(
    conn: sqlite3.Connection,
    note_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 20,
) -> list[dict]:
    q = "SELECT * FROM notes WHERE 1=1"
    params = []
    if note_type:
        q += " AND type = ?"
        params.append(note_type)
    if status:
        q += " AND status = ?"
        params.append(status)
    q += " ORDER BY updated_at DESC LIMIT ?"
    params.append(limit)
    return [dict(r) for r in conn.execute(q, params).fetchall()]


def supersede_note(conn: sqlite3.Connection, old_id: int, new_id: int):
    conn.execute(
        "UPDATE notes SET status = 'superseded', supersedes_note_id = NULL WHERE id = ?",
        (old_id,),
    )
    conn.execute(
        "UPDATE notes SET supersedes_note_id = ? WHERE id = ?",
        (old_id, new_id),
    )


def link_note_paper(conn: sqlite3.Connection, note_id: int, paper_id: str):
    conn.execute(
        "INSERT OR IGNORE INTO note_papers (note_id, paper_id) VALUES (?, ?)",
        (note_id, paper_id),
    )


def link_note_child(conn: sqlite3.Connection, parent_note_id: int, child_note_id: int):
    conn.execute(
        "INSERT OR IGNORE INTO note_children (parent_note_id, child_note_id) VALUES (?, ?)",
        (parent_note_id, child_note_id),
    )


# ── Feedback ──────────────────────────────────────────────────────────────────

def save_feedback(
    conn: sqlite3.Connection,
    paper_id: str,
    feedback: str,
    note: str = "",
):
    conn.execute(
        "INSERT INTO feedback (paper_id, feedback, note, created_at) VALUES (?, ?, ?, ?)",
        (paper_id, feedback, note, datetime.now(timezone.utc).isoformat()),
    )


def list_feedback(conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


# ── Runs ──────────────────────────────────────────────────────────────────────

def start_run(conn: sqlite3.Connection) -> int:
    cursor = conn.execute(
        "INSERT INTO runs (started_at, status) VALUES (?, 'running')",
        (datetime.now(timezone.utc).isoformat(),),
    )
    return cursor.lastrowid


def update_run(
    conn: sqlite3.Connection,
    run_id: int,
    status: Optional[str] = None,
    papers_discovered: Optional[int] = None,
    papers_assessed: Optional[int] = None,
    connections_added: Optional[int] = None,
    notes_written: Optional[int] = None,
    threads_created: Optional[int] = None,
    summary: Optional[str] = None,
    error: Optional[str] = None,
):
    updates = {}
    if status is not None:
        updates["status"] = status
        if status in ("success", "partial", "failed"):
            updates["finished_at"] = datetime.now(timezone.utc).isoformat()
    for k in ("papers_discovered", "papers_assessed", "connections_added",
              "notes_written", "threads_created", "summary", "error"):
        v = locals().get(k)
        if v is not None:
            updates[k] = v
    if not updates:
        return
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [run_id]
    conn.execute(f"UPDATE runs SET {set_clause} WHERE id = ?", values)


def finish_run(
    conn: sqlite3.Connection,
    run_id: int,
    status: str,
    summary: str = "",
):
    update_run(conn, run_id, status=status, summary=summary)


def last_runs(conn: sqlite3.Connection, limit: int = 3) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_stats(conn: sqlite3.Connection) -> dict:
    return {
        "total_papers": conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0],
        "assessed_papers": conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0],
        "unassessed": conn.execute(
            "SELECT COUNT(*) FROM papers p LEFT JOIN assessments a ON p.id = a.paper_id WHERE a.id IS NULL"
        ).fetchone()[0],
        "connections": conn.execute("SELECT COUNT(*) FROM connections").fetchone()[0],
        "threads": conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0],
        "active_threads": conn.execute("SELECT COUNT(*) FROM threads WHERE status = 'active'").fetchone()[0],
        "notes": conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0],
        "feedback_count": conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0],
        "runs": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rows_to_dicts(rows) -> list[dict]:
    result = []
    for r in rows:
        d = dict(r)
        if "authors" in d and isinstance(d["authors"], str):
            d["authors"] = json.loads(d["authors"])
        if "categories" in d and isinstance(d["categories"], str):
            d["categories"] = json.loads(d["categories"])
        result.append(d)
    return result


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_dispatch():
    parser = argparse.ArgumentParser(description="Paper Discovery DB — data layer")
    sub = parser.add_subparsers(dest="command", required=True)

    # papers
    sp = sub.add_parser("upsert-paper", help="Insert or update a paper")
    sp.add_argument("--json", required=True, help="Paper JSON string")

    sp = sub.add_parser("paper-exists", help="Check if paper exists")
    sp.add_argument("--id", required=True, dest="paper_id")

    sp = sub.add_parser("list-unassessed", help="List unassessed papers")
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("--min-abstract", type=int, default=0)

    sp = sub.add_parser("list-assessed", help="List assessed papers")
    sp.add_argument("--min-score", type=int, default=0)
    sp.add_argument("--limit", type=int, default=50)

    sp = sub.add_parser("list-recent", help="List recent papers")
    sp.add_argument("--limit", type=int, default=50)
    sp.add_argument("--days", type=int, default=30)

    # assessments
    sp = sub.add_parser("assess", help="Record a relevance assessment")
    sp.add_argument("--paper-id", required=True)
    sp.add_argument("--score", type=int, required=True)
    sp.add_argument("--rationale", default="")
    sp.add_argument("--run-id", type=int)

    # connections
    sp = sub.add_parser("connect", help="Add a paper connection")
    sp.add_argument("--paper-a", required=True)
    sp.add_argument("--paper-b", required=True)
    sp.add_argument("--type", dest="relation_type", required=True)
    sp.add_argument("--source", required=True)
    sp.add_argument("--note", default="")

    sp = sub.add_parser("list-connections", help="List connections for a paper")
    sp.add_argument("--paper-id", required=True)

    # threads
    sp = sub.add_parser("create-thread", help="Create a new thread")
    sp.add_argument("--name", required=True)
    sp.add_argument("--description", default="")

    sp = sub.add_parser("update-thread", help="Update a thread")
    sp.add_argument("--id", type=int, required=True, dest="thread_id")
    sp.add_argument("--name")
    sp.add_argument("--description")
    sp.add_argument("--status")

    sp = sub.add_parser("list-threads", help="List threads")
    sp.add_argument("--status", default="active")

    sp = sub.add_parser("link-thread", help="Link a paper to a thread")
    sp.add_argument("--thread-id", type=int, required=True)
    sp.add_argument("--paper-id", required=True)

    # notes
    sp = sub.add_parser("create-note", help="Create a note")
    sp.add_argument("--type", dest="note_type", required=True)
    sp.add_argument("--content", required=True)
    sp.add_argument("--status", default="draft")
    sp.add_argument("--paper-ids", default="")
    sp.add_argument("--parent-id", type=int)
    sp.add_argument("--supersedes-id", type=int)

    sp = sub.add_parser("update-note", help="Update a note")
    sp.add_argument("--id", type=int, required=True, dest="note_id")
    sp.add_argument("--content")
    sp.add_argument("--status")

    sp = sub.add_parser("get-note", help="Get a note by ID")
    sp.add_argument("--id", type=int, required=True, dest="note_id")

    sp = sub.add_parser("list-notes", help="List notes")
    sp.add_argument("--type", dest="note_type")
    sp.add_argument("--status")
    sp.add_argument("--limit", type=int, default=20)

    sp = sub.add_parser("supersede-note", help="Mark a note superseded by another")
    sp.add_argument("--old-id", type=int, required=True)
    sp.add_argument("--new-id", type=int, required=True)

    # feedback
    sp = sub.add_parser("record-feedback", help="Record user feedback")
    sp.add_argument("--paper-id", required=True)
    sp.add_argument("--feedback", required=True)
    sp.add_argument("--note", default="")

    sp = sub.add_parser("list-feedback", help="List recent feedback")
    sp.add_argument("--limit", type=int, default=20)

    # runs
    sp = sub.add_parser("start-run", help="Start a new run")
    sp = sub.add_parser("finish-run", help="Finish a run")
    sp.add_argument("--id", type=int, required=True, dest="run_id")
    sp.add_argument("--status", required=True)
    sp.add_argument("--summary", default="")

    sp = sub.add_parser("update-run", help="Update run counters")
    sp.add_argument("--id", type=int, required=True, dest="run_id")
    sp.add_argument("--papers-discovered", type=int)
    sp.add_argument("--papers-assessed", type=int)
    sp.add_argument("--connections-added", type=int)
    sp.add_argument("--notes-written", type=int)
    sp.add_argument("--threads-created", type=int)

    sp = sub.add_parser("last-runs", help="Show last N runs")
    sp.add_argument("--limit", type=int, default=3)

    # stats
    sp = sub.add_parser("stats", help="Show DB statistics")

    args = parser.parse_args()
    conn = get_connection()

    try:
        if args.command == "upsert-paper":
            paper = json.loads(args.json)
            new = upsert_paper(conn, paper)
            conn.commit()
            _print_json({"inserted": new, "id": paper["id"]})

        elif args.command == "paper-exists":
            exists = paper_exists(conn, args.paper_id)
            conn.close()
            print("yes" if exists else "no")

        elif args.command == "list-unassessed":
            rows = list_unassessed(conn, args.limit, args.min_abstract)
            conn.close()
            _print_json(rows)

        elif args.command == "list-assessed":
            rows = list_assessed(conn, args.min_score, args.limit)
            conn.close()
            _print_json(rows)

        elif args.command == "list-recent":
            rows = list_recent(conn, args.limit, args.days)
            conn.close()
            _print_json(rows)

        elif args.command == "assess":
            save_assessment(conn, args.paper_id, args.score, args.rationale, args.run_id)
            conn.commit()
            conn.close()
            _print_json({"ok": True, "paper_id": args.paper_id, "score": args.score})

        elif args.command == "connect":
            add_connection(conn, args.paper_a, args.paper_b, args.relation_type, args.source, args.note or None)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "list-connections":
            rows = list_connections(conn, args.paper_id)
            conn.close()
            _print_json(rows)

        elif args.command == "create-thread":
            tid = create_thread(conn, args.name, args.description)
            conn.commit()
            conn.close()
            _print_json({"ok": True, "thread_id": tid})

        elif args.command == "update-thread":
            update_thread(conn, args.thread_id, args.name, args.description, args.status)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "list-threads":
            rows = list_threads(conn, args.status)
            conn.close()
            _print_json(rows)

        elif args.command == "link-thread":
            link_thread(conn, args.thread_id, args.paper_id)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "create-note":
            nid = create_note(conn, args.note_type, args.content, args.status, args.supersedes_id)
            if args.paper_ids:
                for pid in args.paper_ids.split(","):
                    link_note_paper(conn, nid, pid.strip())
            if args.parent_id:
                link_note_child(conn, args.parent_id, nid)
            conn.commit()
            conn.close()
            _print_json({"ok": True, "note_id": nid})

        elif args.command == "update-note":
            update_note(conn, args.note_id, args.content, args.status)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "get-note":
            note = get_note(conn, args.note_id)
            conn.close()
            _print_json(note)

        elif args.command == "list-notes":
            rows = list_notes(conn, args.note_type, args.status, args.limit)
            conn.close()
            _print_json(rows)

        elif args.command == "supersede-note":
            supersede_note(conn, args.old_id, args.new_id)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "record-feedback":
            save_feedback(conn, args.paper_id, args.feedback, args.note)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "list-feedback":
            rows = list_feedback(conn, args.limit)
            conn.close()
            _print_json(rows)

        elif args.command == "start-run":
            rid = start_run(conn)
            conn.commit()
            conn.close()
            _print_json({"ok": True, "run_id": rid})

        elif args.command == "finish-run":
            finish_run(conn, args.run_id, args.status, args.summary)
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "update-run":
            update_run(
                conn, args.run_id,
                papers_discovered=args.papers_discovered,
                papers_assessed=args.papers_assessed,
                connections_added=args.connections_added,
                notes_written=args.notes_written,
                threads_created=args.threads_created,
            )
            conn.commit()
            conn.close()
            _print_json({"ok": True})

        elif args.command == "last-runs":
            rows = last_runs(conn, args.limit)
            conn.close()
            _print_json(rows)

        elif args.command == "stats":
            stats = get_stats(conn)
            conn.close()
            _print_json(stats)

    except Exception as e:
        conn.close()
        _print_json({"error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    _cli_dispatch()
