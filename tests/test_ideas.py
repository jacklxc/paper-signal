"""Tests for ideas.py — H4 fix, create_idea with conn param (H6)."""

import json

import pytest
from paper_signal import db as _db
from paper_signal import ideas as _ideas


class TestCreateIdea:
    def test_basic_create(self):
        idea = _ideas.create_idea(
            title="Test Idea",
            description="A test",
            priority=3,
            source_paper_ids=["paper1", "paper2"],
        )
        assert idea["title"] == "Test Idea"
        assert idea["status"] == "backlog"
        assert idea["priority"] == 3
        assert idea["source_paper_ids"] == ["paper1", "paper2"]

    def test_h6_with_conn_param(self, temp_db):
        """H6: create_idea with explicit conn param — no cross-DB connection."""
        idea = _ideas.create_idea(
            title="Conn Test",
            description="Testing conn param",
            source_paper_ids=["p1"],
            conn=temp_db,  # use existing connection
        )
        assert idea is not None
        assert idea["title"] == "Conn Test"
        # Verify it's in DB
        row = temp_db.execute(
            "SELECT * FROM research_ideas WHERE title = ?", ("Conn Test",)
        ).fetchone()
        assert row is not None

    def test_action_items(self, temp_db):
        idea = _ideas.create_idea(
            title="Action Item Test",
            action_items=["step 1", "step 2", "step 3"],
            conn=temp_db,
        )
        assert idea["action_items"] == ["step 1", "step 2", "step 3"]

    def test_confidence(self, temp_db):
        idea = _ideas.create_idea(
            title="Confidence Test",
            confidence="high",
            conn=temp_db,
        )
        assert idea["confidence"] == "high"


class TestLinkIdeaPapers:
    def test_h4_no_double_json_loads(self):
        """H4: link_idea_papers should not call json.loads on already-decoded list."""
        idea = _ideas.create_idea(
            title="Link Test",
            source_paper_ids=["paper1"],
        )
        _ideas.link_idea_papers(idea["id"], ["paper2", "paper3"])

        updated = _ideas.get_idea(idea["id"])
        assert set(updated["source_paper_ids"]) == {"paper1", "paper2", "paper3"}

    def test_link_idea_notes(self):
        """H4: link_idea_notes should also work without double json.loads."""
        idea = _ideas.create_idea(
            title="Note Link Test",
        )
        _ideas.link_idea_notes(idea["id"], [1, 2, 3])

        updated = _ideas.get_idea(idea["id"])
        assert set(updated["cross_ref_note_ids"]) == {1, 2, 3}


class TestGetIdea:
    def test_json_columns_decoded(self):
        """_row_to_dict should decode JSON list columns."""
        idea = _ideas.create_idea(
            title="Decode Test",
            source_paper_ids=["a", "b"],
            action_items=["x", "y"],
        )
        result = _ideas.get_idea(idea["id"])
        assert isinstance(result["source_paper_ids"], list)
        assert isinstance(result["action_items"], list)
        assert isinstance(result["cross_ref_note_ids"], list)


class TestListIdeas:
    def test_empty(self):
        # Empty because isolate_db fixture gives a fresh temp DB
        ideas = _ideas.list_ideas()
        assert isinstance(ideas, list)

    def test_filter_by_status(self):
        _ideas.create_idea(title="Active", status="active", priority=5)
        _ideas.create_idea(title="Backlog", status="backlog", priority=3)

        active = _ideas.list_ideas(status="active")
        assert len(active) == 1
        assert active[0]["title"] == "Active"

    def test_priority_filter(self):
        _ideas.create_idea(title="Low", priority=1)
        _ideas.create_idea(title="High", priority=5)

        high = _ideas.list_ideas(priority_min=4)
        assert len(high) == 1
        assert high[0]["title"] == "High"


class TestUpdateIdea:
    def test_update_status(self):
        idea = _ideas.create_idea(title="Status Test")
        updated = _ideas.update_idea_status(idea["id"], "investigating", confidence="medium")
        assert updated["status"] == "investigating"
        assert updated["confidence"] == "medium"

    def test_update_fields(self):
        idea = _ideas.create_idea(title="Old Title", priority=2)
        updated = _ideas.update_idea(idea["id"], title="New Title", priority=4)
        assert updated["title"] == "New Title"
        assert updated["priority"] == 4

    def test_non_existent(self):
        result = _ideas.get_idea(99999)
        assert result is None


class TestTodoList:
    def test_orders_by_status(self):
        _ideas.create_idea(title="Active Idea", status="active", priority=3)
        _ideas.create_idea(title="Backlog Idea", status="backlog", priority=5)
        _ideas.create_idea(title="Abandoned", status="abandoned", priority=99)

        todo = _ideas.todo_list()
        assert len(todo) == 2
        assert todo[0]["title"] == "Active Idea"  # active first
        assert "Abandoned" not in [t["title"] for t in todo]
