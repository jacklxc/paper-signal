"""Tests for deepseek_client.py — unified DeepSeek API client with retry, spend tracking, JSON guards.

Tests:
  - call_llm: basic call, retry on 429, retry on 5xx, JSON parse failure
  - Spend tracking: accumulates across calls
  - extract: step 1 structured extraction
  - score: step 2 per-topic scoring
  - analyze_paper: full single-shot analysis
  - brainstorm_ideas: cross-paper ideation
  - portfolio_synthesize: portfolio-level synthesis (Stage F)
"""

import json
import time
from unittest import mock

import pytest
import requests
from paper_signal import deepseek_client as _llm


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_spend():
    """Reset spend tracking before each test."""
    _llm.reset_spend()
    # Also ensure API key is set for tests
    with mock.patch.object(_llm, "DEEPSEEK_API_KEY", "test-key"):
        yield


@pytest.fixture
def mock_requests_post(monkeypatch):
    """Mock requests.post to return controlled responses."""
    mock_post = mock.MagicMock()
    monkeypatch.setattr("requests.post", mock_post)
    return mock_post


def _make_response(status_code=200, content=None, usage_prompt=100, usage_completion=50):
    """Build a mock requests.Response with JSON body."""
    resp = mock.MagicMock(spec=requests.Response)
    resp.status_code = status_code
    if content is None:
        content = {"choices": [{"message": {"content": json.dumps({"result": "ok"})}}], "usage": {"prompt_tokens": usage_prompt, "completion_tokens": usage_completion}}
    resp.json.return_value = content
    return resp


# ── call_llm ─────────────────────────────────────────────────────────────────

class TestCallLlm:
    def test_basic_success(self, mock_requests_post):
        mock_requests_post.return_value = _make_response()
        result = _llm.call_llm("system", "user")
        assert result == {"result": "ok"}

    def test_retry_on_429(self, mock_requests_post):
        """M9: 429 should retry, not recurse infinitely."""
        r429 = _make_response(429)
        r429.headers = {"Retry-After": "1"}
        mock_requests_post.side_effect = [r429, _make_response()]

        result = _llm.call_llm("sys", "user", max_retries=3)
        assert mock_requests_post.call_count == 2
        assert result == {"result": "ok"}

    def test_retry_on_5xx(self, mock_requests_post):
        mock_requests_post.side_effect = [
            _make_response(503),
            _make_response(502),
            _make_response(),
        ]
        result = _llm.call_llm("sys", "user", max_retries=3)
        assert mock_requests_post.call_count == 3
        assert result == {"result": "ok"}

    def test_max_retries_exhausted(self, mock_requests_post):
        mock_requests_post.return_value = _make_response(429)
        mock_requests_post.return_value.headers = {"Retry-After": "1"}

        result = _llm.call_llm("sys", "user", max_retries=3)
        assert "error" in result

    def test_json_parse_failure_retries(self, mock_requests_post):
        """H7: JSON parse failure should retry, not crash."""
        bad = _make_response()
        bad.json.return_value = {
            "choices": [{"message": {"content": "not valid json!!!"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        good = _make_response()
        mock_requests_post.side_effect = [bad, good]
        result = _llm.call_llm("sys", "user", max_retries=3)
        assert result == {"result": "ok"}

    def test_empty_choices_retries(self, mock_requests_post):
        """Empty or missing choices should retry."""
        bad = _make_response()
        bad.json.return_value = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        good = _make_response()
        mock_requests_post.side_effect = [bad, good]
        result = _llm.call_llm("sys", "user", max_retries=3)
        assert result == {"result": "ok"}

    def test_strips_markdown_fences(self, mock_requests_post):
        """JSON wrapped in ```json fences should be parsed."""
        resp = _make_response()
        resp.json.return_value = {
            "choices": [{"message": {"content": '```json\n{"trimmed": true}\n```'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        mock_requests_post.return_value = resp
        result = _llm.call_llm("sys", "user")
        assert result == {"trimmed": True}

    def test_no_api_key(self, mock_requests_post):
        with mock.patch.object(_llm, "DEEPSEEK_API_KEY", ""):
            result = _llm.call_llm("sys", "user")
            assert result == {"error": "DEEPSEEK_API_KEY not set"}


# ── Spend Tracking ───────────────────────────────────────────────────────────

class TestSpendTracking:
    def test_accumulates_spend(self, mock_requests_post):
        mock_requests_post.return_value = _make_response(usage_prompt=1000, usage_completion=500)
        _llm.call_llm("sys", "user")
        _llm.call_llm("sys", "user")
        spend = _llm.get_spend()
        # 2 calls × (1000*0.27/1M + 500*1.10/1M) = 2 calls × (0.00027 + 0.00055) = 0.00164
        assert spend > 0

    def test_reset_spend(self, mock_requests_post):
        mock_requests_post.return_value = _make_response()
        _llm.call_llm("sys", "user")
        _llm.reset_spend()
        assert _llm.get_spend() == 0.0

    def test_spend_survives_errors(self, mock_requests_post):
        """Spend accumulated before an error should be tracked."""
        good = _make_response(usage_prompt=500, usage_completion=200)
        bad = _make_response(429)
        bad.headers = {"Retry-After": "1"}
        mock_requests_post.side_effect = [good, bad, bad, bad, bad]

        with mock.patch.object(_llm, "DEEPSEEK_API_KEY", "test-key"):
            result = _llm.call_llm("sys", "user", max_retries=4)
        assert _llm.get_spend() > 0  # first call tracked


# ── Structured analysis calls ────────────────────────────────────────────────

class TestStructuredCalls:
    def test_extract(self, mock_deepseek):
        mock_deepseek.return_value = {"title": "Test Paper", "authors": ["A"]}
        result = _llm.extract("paper text here")
        assert result["title"] == "Test Paper"

    def test_score(self, mock_deepseek):
        mock_deepseek.return_value = {"primary_score": 4}
        result = _llm.score(json.dumps({"title": "Test"}))
        assert result["primary_score"] == 4

    def test_compare_no_papers(self, mock_deepseek):
        """Empty existing papers returns no connections."""
        result = _llm.compare("{}", "rl_coding_agent", "")
        assert result == {"connections": [], "synthesis": "No existing papers to compare against."}

    def test_compare_with_papers(self, mock_deepseek):
        mock_deepseek.return_value = {"connections": [{"existing_paper_id": "123"}], "synthesis": "test"}
        result = _llm.compare("{}", "rl_coding_agent", "existing papers...")
        assert len(result["connections"]) == 1

    def test_ideate(self, mock_deepseek):
        mock_deepseek.return_value = {"ideas": [{"title": "New idea"}]}
        result = _llm.ideate("{}", "relevant", "(none)")
        assert len(result["ideas"]) == 1

    def test_analyze_paper(self, mock_deepseek):
        mock_deepseek.return_value = {"primary_topic": "rl_coding_agent"}
        result = _llm.analyze_paper("paper text")
        assert result["primary_topic"] == "rl_coding_agent"

    def test_analyze_paper_with_feedback_context(self, mock_deepseek):
        """F1: analyze_paper accepts feedback context."""
        mock_deepseek.return_value = {"primary_topic": "scientific_nlp"}
        result = _llm.analyze_paper("paper text", feedback_context="User liked RL papers recently")
        assert result["primary_topic"] == "scientific_nlp"

    def test_brainstorm_ideas(self, mock_requests_post):
        resp = _make_response()
        resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"ideas": [{"title": "Idea 1"}]})}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        mock_requests_post.return_value = resp
        result = _llm.brainstorm_ideas(
            [{"id": "123", "title": "Paper", "excerpt": "text..."}],
            "(none)",
        )
        assert result["ideas"] == [{"title": "Idea 1"}]


# ── Portfolio synthesis (Stage F2) ───────────────────────────────────────────

class TestPortfolioSynthesize:
    def test_basic_synthesis(self, mock_requests_post):
        resp = _make_response()
        resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps({
                "cross_thread_connections": [],
                "knowledge_gaps": [],
                "convergence_signals": [],
                "portfolio_ideas": [],
                "strategic_summary": "Nothing new."
            })}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 100},
        }
        mock_requests_post.return_value = resp

        result = _llm.portfolio_synthesize(
            paper_section="Papers...",
            ideas_section="Ideas...",
            feedback_section="Feedback...",
            active_projects="Active projects...",
        )
        assert "strategic_summary" in result


# ── Retry-After header validation ────────────────────────────────────────────

class TestRetryAfterParsing:
    def test_invalid_retry_after(self, mock_requests_post):
        """M9: int() on HTTP-date Retry-After should not crash."""
        resp_429 = _make_response(429)
        resp_429.headers = {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
        good = _make_response()
        mock_requests_post.side_effect = [resp_429, good]

        result = _llm.call_llm("sys", "user", max_retries=3)
        assert result == {"result": "ok"}  # should succeed, not crash on bad Retry-After
