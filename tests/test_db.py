"""Tests for db.py — CRUD, upsert, assessment, WAL mode, migrations.

These validate the Stage A bug fixes (C2, M3, M11) and Stage C robustness (M1, M2, M4)."""

import json
import sqlite3
from datetime import datetime, timezone

import pytest
from paper_signal import db as _db


# ── Connection & Config ──────────────────────────────────────────────────────

class TestConnection:
    def test_wal_mode(self, temp_db):
        """M1: WAL mode should be enabled."""
        mode = temp_db.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() in ("wal", "memory")  # in-memory = "memory"

    def test_busy_timeout(self, temp_db):
        """M1: busy_timeout should be set."""
        timeout = temp_db.execute("PRAGMA busy_timeout").fetchone()[0]
        assert timeout == 5000

    def test_foreign_keys_enabled(self, temp_db):
        """M2: foreign_keys should be ON."""
        fk = temp_db.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1

    def test_migration_per_column(self, temp_db):
        """M4: Migrations run per-column, should not fail on re-run."""
        # _run_migration should be idempotent
        _db._run_migration(temp_db)  # should not raise
        _db._run_migration(temp_db)  # double-call safe


# ── Upsert Paper ─────────────────────────────────────────────────────────────

class TestUpsertPaper:
    def test_insert_new(self, temp_db):
        """New paper is inserted."""
        paper = {
            "id": "2501.12345",
            "source": "test",
            "title": "New Paper",
            "authors": ["Author"],
            "abstract": "Abc",
            "url": "http://example.com",
            "published_date": "2025",
            "categories": ["cs.AI"],
            "local_path": "/fake/path.pdf",
            "full_text": "full text content here",
            "metadata": json.dumps({"key": "value"}),
            "is_seed": 1,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        is_new = _db.upsert_paper(temp_db, paper)
        assert is_new is True

        # Verify stored
        row = temp_db.execute("SELECT * FROM papers WHERE id = ?", ("2501.12345",)).fetchone()
        assert row is not None
        assert row["title"] == "New Paper"
        assert row["full_text"] == "full text content here"
        assert json.loads(row["metadata"])["key"] == "value"

    def test_c2_upsert_preserves_data(self, temp_db):
        """C2: Re-upserting should preserve full_text, metadata, is_seed.

        This is THE critical regression test — the old INSERT OR REPLACE
        would wipe these fields to defaults.
        """
        # First insert with rich data
        paper = {
            "id": "2501.12345",
            "source": "deep_read_agent",
            "title": "RL for Code",
            "authors": ["the researcher"],
            "abstract": "Great paper",
            "url": "http://arxiv.org/abs/2501.12345",
            "published_date": "2025",
            "categories": ["cs.AI"],
            "local_path": "/fake/path.pdf",
            "full_text": "ORIGINAL FULL TEXT — MUST BE PRESERVED",
            "metadata": json.dumps({"core_contribution": "Important finding"}),
            "is_seed": 1,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        _db.upsert_paper(temp_db, paper)

        # Re-discovery with minimal data (source-only update)
        re_discovery = {
            "id": "2501.12345",
            "source": "arxiv",
            "title": "RL for Code (re-crawled)",
            "authors": ["the researcher"],
            "abstract": "Re-crawled abstract",
            "url": "http://arxiv.org/abs/2501.12345",
            "published_date": "2025",
            "categories": ["cs.LG"],
            "local_path": "/new/path.pdf",
            "full_text": "",  # re-crawl doesn't have full text
            "metadata": "{}",  # re-crawl has no analysis
            "is_seed": 0,      # re-crawl marks as non-seed
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        is_new = _db.upsert_paper(temp_db, re_discovery)
        assert is_new is False  # existing paper

        # Verify original data preserved
        row = temp_db.execute("SELECT * FROM papers WHERE id = ?", ("2501.12345",)).fetchone()
        assert row["full_text"] == "ORIGINAL FULL TEXT — MUST BE PRESERVED"
        meta = json.loads(row["metadata"])
        assert meta["core_contribution"] == "Important finding"
        assert row["is_seed"] == 1  # original is_seed preserved

    def test_upsert_updates_discovery_columns(self, temp_db):
        """Re-discovery updates title, abstract, source etc."""
        paper = {
            "id": "2501.12345",
            "source": "original",
            "title": "Old Title",
            "authors": ["A"],
            "abstract": "Old abstract",
            "url": "http://old",
            "published_date": "2024",
            "categories": [],
            "fetched_at": "2024-01-01",
        }
        _db.upsert_paper(temp_db, paper)

        update = {
            "id": "2501.12345",
            "source": "re-crawled",
            "title": "New Title",
            "authors": ["B"],
            "abstract": "New abstract",
            "url": "http://new",
            "published_date": "2025",
            "categories": ["new-cat"],
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, update)

        row = temp_db.execute("SELECT * FROM papers WHERE id = ?", ("2501.12345",)).fetchone()
        assert row["title"] == "New Title"
        assert row["source"] == "re-crawled"
        assert row["abstract"] == "New abstract"


# ── M11: metadata type contract ──────────────────────────────────────────────

class TestMetadataContract:
    def test_save_metadata_dict(self, temp_db):
        """M11: save_metadata accepts dict, stores as JSON string."""
        paper = {
            "id": "test-meta",
            "source": "test", "title": "T", "authors": [],
            "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)

        meta = {"core_contribution": "test", "methodology": "method"}
        _db.save_metadata(temp_db, "test-meta", meta)

        # Read back
        row = temp_db.execute("SELECT metadata FROM papers WHERE id = ?", ("test-meta",)).fetchone()
        parsed = json.loads(row["metadata"])
        assert parsed["core_contribution"] == "test"

    def test_get_metadata_roundtrip(self, temp_db):
        """get_metadata correctly deserializes."""
        paper = {
            "id": "test-rt",
            "source": "test", "title": "T", "authors": [],
            "abstract": "", "url": "",
            "metadata": json.dumps({"a": 1, "b": [2, 3]}),
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)

        result = _db.get_metadata(temp_db, "test-rt")
        assert result["a"] == 1
        assert result["b"] == [2, 3]

    def test_get_metadata_empty(self, temp_db):
        """get_metadata returns {} for non-existent paper."""
        result = _db.get_metadata(temp_db, "nonexistent")
        assert result == {}


# ── M3: Assessment duplicates ────────────────────────────────────────────────

class TestSaveAssessment:
    def test_m3_no_duplicate_with_null_run(self, temp_db):
        """M3: Multiple saves with run_id=None should not produce duplicates."""
        paper = {
            "id": "test-dup",
            "source": "test", "title": "T", "authors": [],
            "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)

        _db.save_assessment(temp_db, "test-dup", 4, "relevant")
        _db.save_assessment(temp_db, "test-dup", 5, "very relevant")  # re-score

        count = temp_db.execute(
            "SELECT COUNT(*) FROM assessments WHERE paper_id = ? AND run_id IS NULL",
            ("test-dup",),
        ).fetchone()[0]
        assert count == 1  # only one row
        score = temp_db.execute(
            "SELECT relevance_score FROM assessments WHERE paper_id = ? AND run_id IS NULL",
            ("test-dup",),
        ).fetchone()["relevance_score"]
        assert score == 5  # latest score

    def test_with_run_id(self, temp_db):
        """Assessments with valid run_ids should work."""
        paper = {
            "id": "test-run-fk", "source": "test", "title": "T", "authors": [],
            "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        run_id = _db.start_run(temp_db)

        # Should not raise IntegrityError
        _db.save_assessment(temp_db, "test-run-fk", 4, "test", run_id=run_id)

        count = temp_db.execute(
            "SELECT COUNT(*) FROM assessments WHERE paper_id = ?", ("test-run-fk",)
        ).fetchone()[0]
        assert count == 1


# ── Paper CRUD ───────────────────────────────────────────────────────────────

class TestPaperExists:
    def test_exists(self, temp_db):
        paper = {
            "id": "exists-1", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        assert _db.paper_exists(temp_db, "exists-1") is True

    def test_not_exists(self, temp_db):
        assert _db.paper_exists(temp_db, "no-such-paper") is False


class TestTopicScores:
    def test_save_and_retrieve(self, temp_db):
        paper = {
            "id": "test-scores", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)

        _db.save_topic_scores(temp_db, "test-scores", {
            "rl_coding_agent": 5,
            "scientific_nlp": 2,
        })

        scores = _db.get_topic_scores(temp_db, "test-scores")
        assert scores["rl_coding_agent"] == 5
        assert scores["scientific_nlp"] == 2

    def test_overwrite(self, temp_db):
        """Second save should replace, not append."""
        paper = {
            "id": "test-ow", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        _db.save_topic_scores(temp_db, "test-ow", {"rl_coding_agent": 3})
        _db.save_topic_scores(temp_db, "test-ow", {"rl_coding_agent": 5})

        scores = _db.get_topic_scores(temp_db, "test-ow")
        assert len(scores) == 1
        assert scores["rl_coding_agent"] == 5

    def test_null_scores_skipped(self, temp_db):
        """None scores should be skipped."""
        paper = {
            "id": "test-null", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        _db.save_topic_scores(temp_db, "test-null", {
            "rl_coding_agent": 3,
            "scientific_nlp": None,
        })
        scores = _db.get_topic_scores(temp_db, "test-null")
        assert "rl_coding_agent" in scores
        assert "scientific_nlp" not in scores  # None skipped


class TestAuthors:
    def test_save_authors(self, temp_db):
        paper = {
            "id": "test-auth", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        _db.save_authors(temp_db, "test-auth", ["the researcher", "John Smith"])

        rows = temp_db.execute(
            "SELECT author_name, position FROM paper_authors WHERE paper_id = ? ORDER BY position",
            ("test-auth",),
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["author_name"] == "the researcher"
        assert rows[0]["position"] == 0
        assert rows[1]["author_name"] == "John Smith"
        assert rows[1]["position"] == 1

    def test_overwrite(self, temp_db):
        """Second save should clear and replace."""
        paper = {
            "id": "test-auth2", "source": "test", "title": "T",
            "authors": [], "abstract": "", "url": "",
            "fetched_at": "2025-01-01",
        }
        _db.upsert_paper(temp_db, paper)
        _db.save_authors(temp_db, "test-auth2", ["A", "B", "C"])
        _db.save_authors(temp_db, "test-auth2", ["X", "Y"])

        rows = temp_db.execute(
            "SELECT author_name FROM paper_authors WHERE paper_id = ?",
            ("test-auth2",),
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["author_name"] == "X"


# ── Runs ─────────────────────────────────────────────────────────────────────

class TestRuns:
    def test_start_finish(self, temp_db):
        run_id = _db.start_run(temp_db)
        assert run_id > 0

        _db.update_run(temp_db, run_id, status="success", summary="all good")
        run = temp_db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        assert run["status"] == "success"
        assert run["summary"] == "all good"
        assert run["finished_at"] is not None

    def test_error_tracking(self, temp_db):
        run_id = _db.start_run(temp_db)
        _db.update_run(temp_db, run_id, status="failed", error="DeepSeek timeout")

        run = temp_db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        assert run["status"] == "failed"
        assert "DeepSeek timeout" in run["error"]


# ── Stats ────────────────────────────────────────────────────────────────────

class TestStats:
    def test_empty_db(self, temp_db):
        stats = _db.get_stats(temp_db)
        assert stats["total_papers"] == 0
        assert stats["connections"] == 0

    def test_with_paper(self, seeded_db):
        stats = _db.get_stats(seeded_db)
        assert stats["total_papers"] == 1
        assert stats["active_threads"] == 1
