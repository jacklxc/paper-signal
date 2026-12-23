"""Tests for synthesis_runner.py — Stage F product features.

Tests health_check, feedback loop, active projects, and the full synthesis pipeline.
"""

import json
from datetime import datetime, timezone
from unittest import mock

import pytest
from paper_signal import db as _db
from paper_signal import ideas as _ideas
from paper_signal import synthesis_runner


class TestHealthCheck:
    def test_empty_db(self, temp_db):
        result = synthesis_runner.health_check(conn=temp_db)
        assert result["db_stats"]["total_papers"] == 0

    def test_seeded_db(self, seeded_db):
        result = synthesis_runner.health_check(conn=seeded_db)
        assert result["db_stats"]["total_papers"] == 1
        assert result["db_stats"]["active_threads"] == 1
        assert result["recent_feedback"] is True
        assert "backlog" not in result["ideas_by_status"]  # no ideas yet


class TestFeedbackLoop:
    def test_load_feedback_context(self, seeded_db):
        """F1: Feedback context should include recent feedback."""
        ctx = synthesis_runner._load_feedback_context(seeded_db, days=365)
        assert "Very relevant to my work" in ctx
        assert "thumbs_up" in ctx

    def test_load_feedback_context_empty(self, temp_db):
        ctx = synthesis_runner._load_feedback_context(temp_db)
        assert ctx == "(no recent feedback)"

    def test_load_pursued_ideas(self, temp_db):
        """Pursued ideas should show up in context."""
        _ideas.create_idea(
            title="Active Research Idea",
            status="active",
            priority=5,
            conn=temp_db,
        )
        _ideas.create_idea(
            title="Backlog Idea",
            status="backlog",
            priority=3,
            conn=temp_db,
        )

        ctx = synthesis_runner._load_pursued_ideas(temp_db)
        assert "Active Research Idea" in ctx
        assert "Backlog Idea" not in ctx  # backlog filtered out


class TestActiveProjects:
    def test_load_active_projects(self, seeded_db):
        """F4: Active projects should include the researcher papers and pursued ideas."""
        _ideas.create_idea(
            title="Active Project",
            status="active",
            priority=5,
            description="Working on this now",
            conn=seeded_db,
        )
        ctx = synthesis_runner._load_active_projects(seeded_db)
        assert "Active Project" in ctx
        assert "GRPO" in ctx  # the researcher paper title

    def test_load_active_projects_empty(self, temp_db):
        ctx = synthesis_runner._load_active_projects(temp_db)
        assert "no active projects" in ctx.lower()


class TestPaperSection:
    def test_build_paper_section(self, seeded_db):
        section = synthesis_runner._build_paper_section(seeded_db)
        assert "GRPO" in section
        assert "rl_coding_agent=5" in section

    def test_build_empty(self, temp_db):
        section = synthesis_runner._build_paper_section(temp_db)
        assert section == ""


class TestIdeasSection:
    def test_build_ideas_section(self, temp_db):
        _ideas.create_idea(title="Test Idea", status="active", priority=4, conn=temp_db)
        section = synthesis_runner._build_ideas_section(temp_db)
        assert "Test Idea" in section

    def test_build_empty(self, temp_db):
        section = synthesis_runner._build_ideas_section(temp_db)
        assert section == "(none)"


class TestRunHealth:
    def test_basic_summary(self):
        health = synthesis_runner.RunHealth()
        health.papers_screened = 10
        health.spend_usd = 0.05
        summary = health.to_summary()
        assert "10" in summary
        assert "0.05" in summary

    def test_error_reporting(self):
        health = synthesis_runner.RunHealth()
        health.errors = ["timeout", "parse error"]
        summary = health.to_summary()
        assert "2" in summary  # error count
        assert "timeout" in summary


class TestStorePortfolioResults:
    def test_stores_connections(self, temp_db):
        """F5: Portfolio results stored with provenance."""
        # Need a run_id first
        run_id = _db.start_run(temp_db)

        synthesis = {
            "cross_thread_connections": [{
                "from_thread": "retrieval_rag",
                "to_thread": "rl_coding_agent",
                "insight": "Test insight",
                "evidence_paper_ids": ["paper1"],
            }],
            "knowledge_gaps": [{
                "area": "Test gap",
                "why_important": "Important",
                "suggested_direction": "Go this way",
            }],
            "convergence_signals": [{
                "theme": "Test theme",
                "papers": ["p1", "p2"],
                "implication": "Test implication",
            }],
            "portfolio_ideas": [{
                "title": "Portfolio Idea",
                "description": "Test",
                "priority": 4,
                "confidence": "medium",
                "grounded_in": ["p1"],
                "action_items": ["step 1"],
            }],
            "strategic_summary": "Test summary",
        }

        synthesis_runner._store_portfolio_results(temp_db, synthesis, run_id)

        # Verify ideas stored (via the same connection)
        idea_rows = temp_db.execute(
            "SELECT title FROM research_ideas WHERE title = ?", ("Portfolio Idea",)
        ).fetchall()
        assert len(idea_rows) == 1

        # Verify notes stored
        notes = temp_db.execute(
            "SELECT type, content FROM notes WHERE type IN ('cross_thread_synthesis', 'knowledge_gap', 'convergence_signal', 'strategic_summary')"
        ).fetchall()
        assert len(notes) >= 4


class TestRunSynthesis:
    def test_mini_mode(self, temp_db):
        """Mini mode should not call LLM, just produce health."""
        health = synthesis_runner.run_synthesis(mini=True, conn=temp_db)
        assert isinstance(health, synthesis_runner.RunHealth)
        assert health.papers_screened == 0

    def test_run_with_mock(self, temp_db, mock_deepseek):
        """Full run with mocked LLM."""
        mock_deepseek.return_value = {
            "cross_thread_connections": [],
            "knowledge_gaps": [],
            "convergence_signals": [],
            "portfolio_ideas": [],
            "strategic_summary": "All quiet.",
        }
        health = synthesis_runner.run_synthesis(mini=False, conn=temp_db)
        assert isinstance(health, synthesis_runner.RunHealth)
