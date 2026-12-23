"""Shared test fixtures for LiteratureReviewAssistant.

Provides:
  - temp_db: in-memory SQLite with full schema
  - mock_deepseek: patches deepseek_client.call_llm
  - sample_s2_data: realistic S2 API response
  - sample_analysis: realistic DeepSeek analysis result
"""

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pytest

# Ensure we can import from the project
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from paper_signal import db as _db_module


@pytest.fixture(autouse=True)
def isolate_db(monkeypatch, tmp_path):
    """Ensure every test uses an isolated DB path, not the real production DB."""
    db_path = str(tmp_path / "test_papers.db")
    monkeypatch.setenv("LRA_DB_PATH", db_path)
    # Reset the config module's cached path
    import paper_signal.config as _config
    monkeypatch.setattr(_config, "_cached_db_path", None, raising=False)


@pytest.fixture
def temp_db_path():
    """Temporary DB path (no file created)."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture
def temp_db(temp_db_path):
    """In-memory SQLite DB with full schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    conn.executescript(_db_module._SCHEMA_SQL)
    _db_module._run_migration(conn)
    yield conn
    conn.close()


@pytest.fixture
def sample_s2_data():
    """Realistic Semantic Scholar structured metadata."""
    return {
        "title": "GRPO: Group Relative Policy Optimization for Code Generation",
        "authors": ["the researcher", "John Smith", "Jane Doe"],
        "year": "2025",
        "abstract": "We propose GRPO, a novel relative policy optimization method...",
        "url": "https://www.semanticscholar.org/paper/abc123",
        "venue": "NeurIPS 2025",
        "citation_count": 42,
        "fields_of_study": ["Computer Science", "Machine Learning"],
        "arxiv_id": "2501.12345",
        "s2_id": "abc123",
    }


@pytest.fixture
def sample_analysis():
    """Realistic DeepSeek analysis result."""
    return {
        "title": "GRPO: Group Relative Policy Optimization for Code Generation",
        "authors": ["the researcher", "John Smith", "Jane Doe"],
        "year": "2025",
        "arxiv_id": "2501.12345",
        "abstract_short": "Novel RL approach for code generation using group-relative rewards.",
        "core_contribution": "Introduces GRPO — group-relative policy optimization that eliminates the need for a separate reward model.",
        "methodology": "Uses group-based comparison within each batch, PPO-style clipping, on SWE-bench tasks.",
        "key_findings": ["45.6% pass@1 on SWE-bench Verified", "Outperforms PPO by 8.2%"],
        "keywords": ["reinforcement learning", "code generation", "GRPO"],
        "topic_scores": {
            "rl_coding_agent": 5,
            "llm_training": 3,
            "code_intelligence": 4,
            "llm_evaluation": 2,
        },
        "primary_topic": "rl_coding_agent",
        "primary_topic_score": 5,
        "relevance_rationale": "Directly relevant to RL for coding agents — proposes a new training method.",
        "strengths": ["Novel approach", "Strong results"],
        "weaknesses": ["Limited to Python", "Only SWE-bench tasks"],
        "connections_to_own_work": "Builds on his prior work in reward modeling for code.",
        "suggested_thread": "RL for Coding Agents",
        "is_own_paper": True,
        "models_used": ["GPT-4", "CodeLlama"],
        "methods_used": ["GRPO", "PPO", "SFT"],
        "datasets_used": ["SWE-bench", "HumanEval"],
    }


@pytest.fixture
def mock_deepseek(monkeypatch):
    """Mock deepseek_client.call_llm to return controllable responses."""
    mock_call = mock.MagicMock()
    mock_call.return_value = {"mock": True}

    monkeypatch.setattr(
        "paper_signal.deepseek_client.call_llm",
        mock_call,
    )
    monkeypatch.setattr(
        "paper_signal.deepseek_client.analyze_paper",
        mock_call,
    )
    monkeypatch.setattr(
        "paper_signal.deepseek_client.extract",
        lambda text: mock_call.return_value,
    )
    monkeypatch.setattr(
        "paper_signal.deepseek_client.score",
        lambda extraction_json: mock_call.return_value,
    )
    # NOTE: NOT overriding compare(), ideate(), brainstorm_ideas(), or
    # portfolio_synthesize() — they call call_llm internally, so mocking
    # call_llm (above) is sufficient. Overriding compare() would bypass
    # its "empty papers" early return.

    return mock_call


@pytest.fixture
def seeded_db(temp_db, sample_s2_data, sample_analysis):
    """DB with one paper already imported."""
    from paper_signal import db as _db

    paper_id = "2501.12345"
    paper = {
        "id": paper_id,
        "source": "deep_read_agent",
        "title": sample_s2_data["title"],
        "authors": sample_s2_data["authors"],
        "abstract": sample_s2_data["abstract"],
        "url": sample_s2_data["url"],
        "published_date": sample_s2_data["year"],
        "categories": ["Computer Science"],
        "local_path": "/fake/path.pdf",
        "full_text": "Full paper text here...",
        "metadata": json.dumps({
            "core_contribution": sample_analysis["core_contribution"],
            "methodology": sample_analysis["methodology"],
            "key_findings": sample_analysis["key_findings"],
            "is_own_paper": True,
            "arxiv_id": "2501.12345",
            "year": "2025",
            "s2_citations": 42,
            "s2_venue": "NeurIPS 2025",
        }),
        "is_seed": 1,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    _db.upsert_paper(temp_db, paper)

    # Thread
    temp_db.execute(
        "INSERT INTO threads (name, description, status, created_at, updated_at) "
        "VALUES (?, ?, 'active', ?, ?)",
        ("RL for Coding Agents", "RL environments, reward modeling",
        datetime.now(timezone.utc).isoformat(),
        datetime.now(timezone.utc).isoformat()),
    )
    thread_id = temp_db.execute("SELECT last_insert_rowid()").fetchone()[0]
    _db.link_thread(temp_db, thread_id, paper_id)

    # Topic scores
    _db.save_topic_scores(temp_db, paper_id, {"rl_coding_agent": 5})

    # Feedback
    temp_db.execute(
        "INSERT INTO feedback (paper_id, feedback, note, created_at) VALUES (?, ?, ?, ?)",
        (paper_id, "thumbs_up", "Very relevant to my work",
         datetime.now(timezone.utc).isoformat()),
    )

    temp_db.commit()
    return temp_db


@pytest.fixture
def mock_requests_post(monkeypatch):
    """Mock requests.post to return controlled responses.

    Use in test modules that need mock_requests_post fixture:
        from tests.conftest import mock_requests_post  # not needed if in conftest.py
    """
    mock_post = mock.MagicMock()
    monkeypatch.setattr("requests.post", mock_post)
    return mock_post
