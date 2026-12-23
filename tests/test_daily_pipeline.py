"""Tests for daily_pipeline.py, generic LLM config, tightened rules, and low-token helpers."""

import json
from datetime import datetime, timezone
from unittest import mock

import pytest

from paper_signal import config
from paper_signal import daily_pipeline as dp
from paper_signal import db as _db
from paper_signal import deepseek_client as _llm
from paper_signal import rules


class TestGenericLlmConfig:
    def test_defaults_match_hermes_proxy(self, monkeypatch):
        for var in ("LLM_URL", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY",
                    "DEEPSEEK_URL", "DEEPSEEK_MODEL", "DEEPSEEK_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        assert config.get_llm_url() == "http://127.0.0.1:5010/v1/chat/completions"
        assert config.get_llm_model() == "qwen"
        assert config.get_llm_api_key() == "dummy"

    def test_normalize_url_variants(self):
        assert config.normalize_chat_completions_url("http://127.0.0.1:5010/v1") == "http://127.0.0.1:5010/v1/chat/completions"
        assert config.normalize_chat_completions_url("http://127.0.0.1:5010") == "http://127.0.0.1:5010/v1/chat/completions"
        assert config.normalize_chat_completions_url("http://127.0.0.1:5010/v1/chat/completions") == "http://127.0.0.1:5010/v1/chat/completions"

    def test_strip_thinking_and_fences(self):
        raw = "<think>reasoning step 1\nstep 2</think>\n```json\n{\"ok\": true}\n```"
        assert _llm._strip_thinking_and_fences(raw) == '{"ok": true}'

    def test_quick_score_batch_parses_map(self, monkeypatch):
        monkeypatch.setattr(
            _llm,
            "call_llm",
            lambda *a, **kw: {
                "results": [
                    {"id": "p1", "topic_scores": {"rl_coding_agent": 5}, "primary_topic": "rl_coding_agent", "primary_score": 5},
                    {"id": "p2", "topic_scores": {"scientific_nlp": 4}, "primary_topic": "scientific_nlp", "primary_score": 4},
                ]
            },
        )
        out = _llm.quick_score_batch([{"id": "p1", "title": "A"}, {"id": "p2", "title": "B"}])
        assert out["p1"]["primary_score"] == 5
        assert out["p2"]["primary_topic"] == "scientific_nlp"

    def test_fallback_to_meta_muse_ember_when_qwen_unavailable(self, monkeypatch):
        import requests
        monkeypatch.setattr(_llm, "FALLBACK_API_KEY", "meta-test-key")
        monkeypatch.setattr(_llm, "FALLBACK_BASE_URL", "https://api.meta.ai/v1")
        monkeypatch.setattr(_llm, "FALLBACK_MODEL", "muse-ember-1.1")
        monkeypatch.setattr(_llm, "FALLBACK_API_MODE", "responses")
        monkeypatch.setattr(_llm.time, "sleep", lambda *_: None)

        calls = []

        def fake_post(url, json=None, headers=None, timeout=None):
            calls.append((url, json))
            if "127.0.0.1" in url:
                raise requests.ConnectionError("4090 offline")
            resp = mock.MagicMock(spec=requests.Response)
            resp.status_code = 200
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok": true}'}]}],
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }
            return resp

        monkeypatch.setattr("requests.post", fake_post)
        res = _llm.call_llm("sys", "user", max_retries=2)
        assert res == {"ok": True}
        assert _llm.get_last_provider() == ("fallback", "muse-ember-1.1")
        assert calls[-1][0] == "https://api.meta.ai/v1/responses"
        assert calls[-1][1]["model"] == "muse-ember-1.1"

    def test_ai_fusion_is_paused_via_env_or_profile(self, monkeypatch):
        monkeypatch.setenv("LRA_PAUSED_TOPICS", "ai_fusion")
        active = dp._active_topic_keys()
        assert "ai_fusion" not in active
        assert "rl_coding_agent" in active
        assert "coding_agent_safety" in active
        assert "computer_use_rl" in active

    def test_avoid_venue_and_generic_own_paper(self, monkeypatch):
        monkeypatch.setenv("LRA_AVOID_VENUES", "Zenodo")
        monkeypatch.setenv("LRA_AUTHOR_ALIASES", "Alice Researcher")
        assert rules.is_avoided_venue("Zenodo (CERN)")
        assert not rules.is_avoided_venue("NeurIPS")
        assert rules.is_own_paper(["Alice Researcher", "Bob"])
        assert not rules.is_own_paper(["Carol", "Bob"])

    def test_new_topics_classify_cleanly(self):
        s_passed, _, s_scores, _ = rules.screen_paper(
            "Mitigating indirect prompt injection and sandbox escape in coding agents via execution harness guardrails"
        )
        assert s_passed and s_scores["coding_agent_safety"] >= 3
        c_passed, _, c_scores, _ = rules.screen_paper(
            "Training a GUI computer-use agent with online RL in OSWorld and WebArena interactive environments"
        )
        assert c_passed and c_scores["computer_use_rl"] >= 3


class TestTightRulesScreening:
    def test_unrelated_paper_rejected(self):
        text = "Title: A study on tomato leaf disease dataset and metric evaluation in agriculture"
        passed, max_sc, _, _ = rules.screen_paper(text, min_score=2)
        assert not passed
        assert max_sc < 2

    def test_word_boundary_blocks_substring_noise(self):
        # "rl" inside "world", "se" inside "these", "elm" inside "helmet"
        text = "These world helmet observations show interesting phenomena."
        scores = rules.estimate_topic_scores(text)
        assert scores["ai_fusion"] == 0

    def test_relevant_paper_passes(self):
        text = "Title: GRPO for Coding Agents on SWE-bench with execution feedback and sandboxed RL"
        passed, max_sc, scores, _ = rules.screen_paper(text, min_score=2)
        assert passed
        assert scores["rl_coding_agent"] >= 3


class TestPipelineFiltersAndDedup:
    def test_filter_by_window_excludes_old_and_future(self):
        today = datetime(2026, 12, 20, tzinfo=timezone.utc)
        papers = [
            {"id": "recent", "published_date": "2026-12-18"},
            {"id": "old", "published_date": "2026-11-01"},
            {"id": "future", "published_date": "2027-01-15"},
            {"id": "dateless", "published_date": ""},
        ]
        kept = dp.filter_by_window(papers, days=7, today=today, keep_dateless=False)
        assert [p["id"] for p in kept] == ["recent"]

    def test_deduplicate_papers_prefers_arxiv_and_checks_title(self):
        papers = [
            {"id": "oa-W1", "title": "GRPO Coding Agents", "authors": ["A"], "_raw": {"arxiv_id": "2612.00001"}},
            {"id": "2612.00001", "title": "GRPO Coding Agents", "authors": ["A"]},
            {"id": "oa-W2", "title": "GRPO Coding Agents!", "authors": ["A"]},
            {"id": "oa-W3", "title": "Brand New Paper On Fusion", "authors": ["B"]},
            {"id": "bad", "title": "Corrupted S2 Record", "authors": ["John Smith 2024"]},
        ]
        unique = dp.deduplicate_papers(papers, set(), set())
        assert [p["id"] for p in unique] == ["2612.00001", "oa-W3"]


class TestRenderDigest:
    def test_pushes_only_must_read_capped_at_max_push(self):
        scored = [
            {
                "paper": {"id": f"2612.0000{i}", "title": f"Paper {i}", "source": "arxiv"},
                "scoring": {"topic_scores": {"rl_coding_agent": 5}, "primary_topic": "rl_coding_agent"},
            }
            for i in range(1, 5)
        ]
        triage = {
            "macro_learnings": ["执行反馈 reward 正在取代人工标注 preference"],
            "reading_order": ["2612.00002"],
            "verdicts": [
                {"id": "2612.00001", "read_value": 5, "tier": "must_read", "learning": "L1", "why_read_or_skip": "W1"},
                {"id": "2612.00002", "read_value": 5, "tier": "must_read", "learning": "L2", "why_read_or_skip": "W2"},
                {"id": "2612.00003", "read_value": 4, "tier": "must_read", "learning": "L3", "why_read_or_skip": "W3"},
                {"id": "2612.00004", "read_value": 1, "tier": "skip", "learning": "L4", "why_read_or_skip": "增量刷榜"},
            ],
        }
        md = dp.render_digest(scored, {}, days=7, stats={"raw": 10}, triage=triage, max_push=2)
        assert "执行反馈 reward 正在取代人工标注" in md
        assert "Paper 2" in md
        assert "Paper 1" in md
        assert "Paper 3" not in md  # capped by max_push=2
        assert "Paper 4" not in md
        assert "略读×1" in md
        assert "跳过×1" in md

    def test_zero_must_read_allowed(self):
        scored = [{
            "paper": {"id": "2612.00009", "title": "Meh Paper", "source": "arxiv"},
            "scoring": {"topic_scores": {"rl_coding_agent": 4}, "primary_topic": "rl_coding_agent"},
        }]
        triage = {
            "macro_learnings": ["今天没有突破性工作"],
            "verdicts": [{"id": "2612.00009", "read_value": 2, "tier": "skim", "learning": "一般", "why_read_or_skip": "略读即可"}],
        }
        md = dp.render_digest(scored, {}, days=7, stats={"raw": 5}, triage=triage, max_push=3)
        assert "省下时间" in md
        assert "Meh Paper" not in md


class TestApplyVerdictsAndDashboard:
    def test_apply_verdicts_updates_db_and_learnings(self, temp_db, tmp_path):
        _db.upsert_paper(temp_db, {
            "id": "2612.22222", "source": "arxiv", "title": "Verdict Target",
            "authors": ["Alice"], "abstract": "Test", "url": "https://arxiv.org/abs/2612.22222",
            "published_date": "2026-12-20", "fetched_at": "2026-12-20T00:00:00+00:00",
        })
        vf = tmp_path / "verdicts.json"
        vf.write_text(json.dumps({
            "macro_learnings": ["宏观结论 A"],
            "verdicts": [{
                "id": "2612.22222", "read_value": 5, "tier": "must_read",
                "learning": "关键方法可直接复用", "why_read_or_skip": "实验扎实",
            }],
        }), encoding="utf-8")
        res = dp.run_apply_verdicts(str(vf), source_label="agy_gemini", conn=temp_db)
        assert res["applied"] == 1
        assert res["macro_learnings"] == 1
        meta = _db.get_metadata(temp_db, "2612.22222")
        assert meta["triage_tier"] == "must_read"
        assert meta["triage_by"] == "agy_gemini"
        assert meta["read_value"] == 5

    def test_dashboard_triage_and_feedback_apis(self, tmp_path, monkeypatch):
        from paper_signal import dashboard
        db_file = str(tmp_path / "dash.db")
        conn = _db.get_connection(db_file)
        _db.upsert_paper(conn, {
            "id": "2612.33333", "source": "arxiv", "title": "Active Must Read",
            "authors": ["Alice"], "abstract": "Abs", "url": "https://arxiv.org/abs/2612.33333",
            "published_date": "2026-12-20", "is_seed": 0,
            "metadata": json.dumps({
                "primary_topic": "rl_coding_agent", "read_value": 5,
                "triage_tier": "must_read", "learning": "Great insight",
                "why_read_or_skip": "Worth 30m", "triage_by": "agy_gemini",
            }),
            "fetched_at": "2026-12-20T00:00:00+00:00",
        })
        _db.upsert_paper(conn, {
            "id": "2511.15684", "source": "arxiv", "title": "Paused Fusion Paper",
            "authors": ["Bob"], "abstract": "Tokamak", "url": "",
            "published_date": "2025-11-20", "is_seed": 0,
            "metadata": json.dumps({"primary_topic": "ai_fusion", "read_value": 5, "triage_tier": "must_read"}),
            "fetched_at": "2025-11-20T00:00:00+00:00",
        })
        _db.create_note(conn, "macro_learning", "Macro insight text", "final")
        conn.commit()
        conn.close()

        monkeypatch.setenv("LRA_PAUSED_TOPICS", "ai_fusion")
        monkeypatch.setattr(dashboard, "DB_PATH", db_file)
        client = dashboard.app.test_client()

        assert client.get("/").status_code == 200
        tr = client.get("/api/triage?tier=must_read").get_json()
        assert [x["id"] for x in tr["items"]] == ["2612.33333"]  # ai_fusion hidden by default

        tr_all = client.get("/api/triage?tier=must_read&include_paused=1").get_json()
        assert len(tr_all["items"]) == 2

        learnings = client.get("/api/learnings").get_json()
        assert len(learnings) == 1

        fb = client.post("/api/papers/2612.33333/feedback", json={"action": "seed"})
        assert fb.status_code == 200
        assert fb.get_json()["ok"] is True

        tree = client.get("/api/topic-tree").get_json()
        keys = {c["key"] for p in tree for c in p["children"]}
        assert "rl_coding_agent" in keys
        assert "coding_agent_safety" in keys
        assert "computer_use_rl" in keys
        assert "ai_fusion" not in keys

        pillar_res = client.get("/api/triage?tier=must_read&pillar=pillar_coding_agents").get_json()
        assert [x["id"] for x in pillar_res["items"]] == ["2612.33333"]


class TestPipelineEndToEndMocked:
    def test_run_daily_stores_and_renders(self, temp_db, monkeypatch, tmp_path):
        today_s = datetime.now(timezone.utc).date().isoformat()
        monkeypatch.setattr(dp.arxiv_search, "search_by_keywords", lambda **kw: [
            {
                "id": "2612.11111",
                "source": "arxiv",
                "title": "Reinforcement Learning for Coding Agents with SWE-bench Sandbox",
                "authors": ["Alice"],
                "abstract": "We propose GRPO training for a coding agent using execution feedback in a sandbox.",
                "url": "https://arxiv.org/abs/2612.11111",
                "published_date": today_s,
                "categories": ["cs.AI"],
            }
        ])
        monkeypatch.setattr(dp.openalex, "search_recent", lambda *a, **kw: [])
        monkeypatch.setattr(_llm, "quick_score_batch", lambda items: {
            "2612.11111": {
                "id": "2612.11111",
                "topic_scores": {"rl_coding_agent": 5, "scientific_nlp": 0},
                "primary_topic": "rl_coding_agent",
                "primary_score": 5,
                "relevance_rationale": "Directly matches RL coding agent focus.",
            }
        })
        out_md = tmp_path / "digest.md"
        res = dp.run_daily(
            topics=["rl_coding_agent"],
            sources=["arxiv", "openalex"],
            days=7,
            skip_deep_read=True,
            skip_triage=True,
            export_packet=False,
            output_path=str(out_md),
            conn=temp_db,
        )
        assert res["scored"] == 1
        assert out_md.exists()
        assert "Reinforcement Learning for Coding Agents" in out_md.read_text(encoding="utf-8")
        assert _db.paper_exists(temp_db, "2612.11111")

    def test_run_expand_adds_refs_and_edges(self, temp_db, monkeypatch):
        _db.upsert_paper(temp_db, {
            "id": "2612.11111", "source": "arxiv", "title": "Seed Paper",
            "authors": ["Alice"], "abstract": "", "url": "", "is_seed": 1,
            "fetched_at": "2026-12-20T00:00:00+00:00",
        })
        _db.save_topic_scores(temp_db, "2612.11111", {"rl_coding_agent": 5})
        monkeypatch.setattr(dp.openalex, "get_references", lambda *a, **kw: [
            {
                "id": "oa-W200", "source": "openalex", "title": "Foundational RL Paper",
                "authors": ["Bob"], "abstract": "Foundational reinforcement learning reward model.",
                "url": "https://example.org", "published_date": "2022-05-01",
                "_raw": {"openalex_id": "W200", "venue": "NeurIPS", "citationCount": 500},
            }
        ])
        monkeypatch.setattr(dp.openalex, "get_citations", lambda *a, **kw: [])
        res = dp.run_expand(skip_llm=True, conn=temp_db)
        assert res["added_refs"] == 1
        assert res["edges_added"] == 1
        assert _db.paper_exists(temp_db, "oa-W200")
        conns = _db.list_connections(temp_db, "2612.11111")
        assert len(conns) == 1

    def test_run_backfill_and_brief(self, temp_db, monkeypatch, tmp_path):
        monkeypatch.setattr(dp.openalex, "search_foundational", lambda **kw: [
            {
                "id": "oa-W300", "source": "openalex", "title": "Tokamak Plasma Control via Deep RL",
                "authors": ["Carol"], "abstract": "Deep reinforcement learning for tokamak plasma magnetic confinement.",
                "url": "https://example.org/fusion", "published_date": "2022-02-16",
                "_raw": {"openalex_id": "W300", "venue": "Nature", "citationCount": 900},
            }
        ])
        bf = dp.run_backfill("ai_fusion", limit=5, skip_llm=True, conn=temp_db)
        assert bf["stored"] == 1
        assert _db.paper_exists(temp_db, "oa-W300")

        monkeypatch.setattr(_llm, "build_topic_brief", lambda *a, **kw: {
            "overview": "RL for magnetic confinement fusion.",
            "foundational": [{"paper_id": "oa-W300", "title": "Tokamak Plasma Control", "why_foundational": "Landmark demo."}],
            "evolution": [],
            "frontier": [],
            "open_gaps": ["Sim-to-real transfer"],
        })
        out_brief = tmp_path / "brief.md"
        br = dp.run_brief("ai_fusion", conn=temp_db, output_path=str(out_brief))
        assert out_brief.exists()
        assert "Sim-to-real transfer" in br["markdown"]
