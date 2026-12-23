"""Tests for rules.py — arXiv ID extraction, dedup, thread classification."""

import pytest
from paper_signal import rules


class TestCanonicalArxivId:
    def test_from_filename(self):
        assert rules.canonical_arxiv_id("2504.02234v1.pdf") == "2504.02234"
        assert rules.canonical_arxiv_id("2607.15273.pdf") == "2607.15273"
        assert rules.canonical_arxiv_id("2101.12345v2") == "2101.12345"

    def test_from_text(self):
        assert rules.canonical_arxiv_id("arXiv:2504.02234") == "2504.02234"
        assert rules.canonical_arxiv_id("see arXiv:2101.12345 for details") == "2101.12345"

    def test_direct_id(self):
        assert rules.canonical_arxiv_id("2504.02234") == "2504.02234"
        assert rules.canonical_arxiv_id("2504.02234v3") == "2504.02234"

    def test_invalid(self):
        assert rules.canonical_arxiv_id("not an arxiv id") is None
        assert rules.canonical_arxiv_id("") is None
        assert rules.canonical_arxiv_id(None) is None

    def test_five_digit_suffix(self):
        """arXiv IDs can have 4 or 5 digit suffixes (newer format)."""
        assert rules.canonical_arxiv_id("2401.12345v1") == "2401.12345"


class TestDedupLookup:
    def test_by_arxiv_id(self, temp_db):
        """Returns paper_id when arXiv ID matches."""
        paper = {
            "id": "2501.12345",
            "source": "test",
            "title": "Test Paper",
            "authors": ["Author"],
            "abstract": "",
            "url": "",
            "fetched_at": "2025-01-01",
        }
        from paper_signal import db as _db
        _db.upsert_paper(temp_db, paper)

        result = rules.dedup_lookup(temp_db, arxiv_id="2501.12345")
        assert result == "2501.12345"

    def test_by_file_hash(self, temp_db):
        """Returns paper_id when file hash matches."""
        paper = {
            "id": "seed-abcdef123456",
            "source": "test",
            "title": "Test",
            "authors": [],
            "abstract": "",
            "url": "",
            "metadata": '{"file_hash": "abc123def"}',
            "fetched_at": "2025-01-01",
        }
        from paper_signal import db as _db
        _db.upsert_paper(temp_db, paper)

        result = rules.dedup_lookup(temp_db, file_hash="abc123def")
        assert result == "seed-abcdef123456"

    def test_by_title_normalized(self, temp_db):
        """Returns paper_id when normalized title matches."""
        paper = {
            "id": "seed-titlematch",
            "source": "test",
            "title": "Attention Is All You Need",
            "authors": [],
            "abstract": "",
            "url": "",
            "fetched_at": "2025-01-01",
        }
        from paper_signal import db as _db
        _db.upsert_paper(temp_db, paper)

        # Same title with different punctuation/casing
        result = rules.dedup_lookup(temp_db, title="ATTENTION is all you Need!")
        assert result == "seed-titlematch"

    def test_no_match(self, temp_db):
        result = rules.dedup_lookup(temp_db, arxiv_id="9999.99999")
        assert result is None

    def test_priority_arxiv_over_hash(self, temp_db):
        """arXiv ID match takes priority over hash match."""
        paper_a = {
            "id": "2501.11111", "source": "test", "title": "A",
            "authors": [], "abstract": "", "url": "",
            "metadata": '{"file_hash": "same-hash"}',
            "fetched_at": "2025-01-01",
        }
        paper_b = {
            "id": "2501.22222", "source": "test", "title": "B",
            "authors": [], "abstract": "", "url": "",
            "metadata": '{"file_hash": "other-hash"}',
            "fetched_at": "2025-01-01",
        }
        from paper_signal import db as _db
        _db.upsert_paper(temp_db, paper_a)
        _db.upsert_paper(temp_db, paper_b)

        result = rules.dedup_lookup(temp_db, arxiv_id="2501.11111", file_hash="other-hash")
        assert result == "2501.11111"  # arXiv match wins


class TestThreadClassification:
    def test_rl_coding_agent(self):
        threads = rules.classify_threads(
            "GRPO training on SWE-bench for code generation with reinforcement learning reward model"
        )
        assert "rl_coding_agent" in threads

    def test_scientific_nlp(self):
        threads = rules.classify_threads(
            "scientific document summarization with citation recommendation for academic papers"
        )
        assert "scientific_nlp" in threads

    def test_retrieval_rag(self):
        threads = rules.classify_threads(
            "dense retrieval with retrieval augmented generation for knowledge grounding"
        )
        assert "retrieval_rag" in threads

    def test_short_token_boundary(self):
        """Short tokens like 'RL' and 'SE' use word boundary matching."""
        # "SE" in "these" should NOT match code_intelligence
        threads = rules.classify_threads(
            "these are the results of our study on birds"
        )
        assert "code_intelligence" not in threads


class TestIsOwnPaper:
    def test_explicit_match(self):
        assert rules.is_own_paper(["Alice Researcher", "Other Author"], aliases=["Alice Researcher"])

    def test_separate_parts(self):
        assert rules.is_own_paper(["Alice B. Researcher"], aliases=["Alice Researcher"])

    def test_not_own(self):
        assert not rules.is_own_paper(["John Smith", "Jane Doe"], aliases=["Alice Researcher"])

    def test_s2_id_match(self):
        assert rules.is_own_paper(["Some Name"], s2_author_ids=["11111", "12345"], aliases=[], own_s2_ids=["11111"])

class TestNormalizeTitle:
    def test_strips_punctuation(self):
        result = rules._normalize_title("Attention Is All You Need!")
        assert result == "attention is all you need"

    def test_truncates(self):
        result = rules._normalize_title("A" * 100)
        assert len(result) == 40

    def test_lowercase(self):
        assert rules._normalize_title("HELLO WORLD") == "hello world"
