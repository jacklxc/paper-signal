"""Tests for openalex.py — multi-venue, historical, and citation-graph client."""

from unittest import mock

import pytest
import requests

from paper_signal import openalex


class TestReconstructAbstract:
    def test_reconstructs_order(self):
        idx = {"Hello": [0], "world": [1], "again": [2], "world!": [3]}
        assert openalex.reconstruct_abstract(idx) == "Hello world again world!"

    def test_empty_or_none(self):
        assert openalex.reconstruct_abstract(None) == ""
        assert openalex.reconstruct_abstract({}) == ""


class TestParseWork:
    def test_prefers_arxiv_id(self):
        work = {
            "id": "https://openalex.org/W123456",
            "doi": "https://doi.org/10.48550/arXiv.2607.15273",
            "title": "Coding Agents with RL",
            "publication_date": "2026-07-15",
            "cited_by_count": 42,
            "authorships": [{"author": {"display_name": "Alice Smith"}}],
            "abstract_inverted_index": {"We": [0], "train": [1], "agents.": [2]},
            "primary_location": {
                "landing_page_url": "https://arxiv.org/abs/2607.15273v1",
                "source": {"display_name": "NeurIPS"},
            },
            "open_access": {"oa_url": "https://arxiv.org/pdf/2607.15273"},
            "ids": {"arxiv": "https://arxiv.org/abs/2607.15273"},
            "referenced_works": ["https://openalex.org/W999"],
            "concepts": [{"display_name": "Reinforcement learning", "score": 0.9}],
            "type": "article",
        }
        p = openalex.parse_work(work)
        assert p["id"] == "2607.15273"
        assert p["source"] == "openalex"
        assert p["abstract"] == "We train agents."
        assert p["authors"] == ["Alice Smith"]
        assert p["_raw"]["openalex_id"] == "W123456"
        assert p["_raw"]["venue"] == "NeurIPS"
        assert p["_raw"]["citationCount"] == 42
        assert p["_raw"]["referenced_works"] == ["W999"]

    def test_non_arxiv_journal_uses_oa_id(self):
        work = {
            "id": "https://openalex.org/W55555",
            "doi": "https://doi.org/10.1088/1741-4326/abc123",
            "title": "Tokamak disruption prediction with neural networks",
            "publication_date": "2024-03-10",
            "cited_by_count": 88,
            "authorships": [{"author": {"display_name": "Bob Lee"}}],
            "abstract_inverted_index": {"Fusion": [0], "plasma.": [1]},
            "primary_location": {
                "landing_page_url": "https://iopscience.iop.org/article/10.1088/1741-4326/abc123",
                "source": {"display_name": "Nuclear Fusion"},
            },
            "ids": {},
            "referenced_works": [],
            "concepts": [],
        }
        p = openalex.parse_work(work)
        assert p["id"] == "oa-W55555"
        assert p["_raw"]["venue"] == "Nuclear Fusion"
        assert "iopscience" in p["url"]


class TestGraphExpansion:
    def test_get_references_batches_ids(self, monkeypatch):
        sample_work = {
            "id": "https://openalex.org/W1",
            "referenced_works": ["https://openalex.org/W2", "https://openalex.org/W3"],
        }
        calls = []

        def fake_req(url, params, timeout=30):
            calls.append((url, params))
            if url.endswith("/W1"):
                return sample_work
            return {
                "results": [
                    {"id": "https://openalex.org/W2", "title": "Foundational Paper", "publication_year": 2020},
                ]
            }

        monkeypatch.setattr(openalex, "_request", fake_req)
        refs = openalex.get_references("W1", limit=10)
        assert len(refs) == 1
        assert refs[0]["title"] == "Foundational Paper"
        assert "W2|W3" in calls[1][1]["filter"]

    def test_get_citations_queries_cites_filter(self, monkeypatch):
        def fake_req(url, params, timeout=30):
            if url.endswith("/W1"):
                return {"id": "https://openalex.org/W1"}
            assert params["filter"] == "cites:W1"
            return {
                "results": [
                    {"id": "https://openalex.org/W10", "title": "Follow-up Paper", "publication_date": "2026-10-01"},
                ]
            }

        monkeypatch.setattr(openalex, "_request", fake_req)
        cites = openalex.get_citations("W1", limit=5)
        assert len(cites) == 1
        assert cites[0]["title"] == "Follow-up Paper"
