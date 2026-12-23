"""
Paper Discovery Agent — tool layer for literature discovery workflows.

Hermes Agent integration that provides arXiv / Semantic Scholar search,
SQLite-backed paper database, interest profile, and paper assessment.

Usage (after pip install -e .):
    python -m paper_signal.db stats
    python -m paper_signal.arxiv_search search --keywords "rl" "code agent" --max 10
    python -m paper_signal.scholar search --query "reinforcement learning" --max 10
    python -m paper_signal.profile init
"""

from . import config

__version__ = "1.1.0"

__all__ = ["config"]
