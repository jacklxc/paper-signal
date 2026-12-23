r"""Interest profile management for the Paper Discovery Agent.

Stores the researcher's interest profile as JSON at:
    E:\LiteratureReview\profile\interest_profile.json  (Windows)
    /mnt/e/LiteratureReview/profile/interest_profile.json  (WSL)

Usage:
    python -m paper_signal.profile init    # creates default
    python -m paper_signal.profile show    # prints profile
"""

import json
import os
import sys
from datetime import datetime, timezone
from . import config
from typing import Optional

DEFAULT_PROFILE_PATH = config.get_profile_path()


def _profile_path(path: Optional[str] = None) -> str:
    if path:
        return path
    p = os.environ.get("LRA_PROFILE_PATH")
    if p:
        return p
    return os.path.abspath(DEFAULT_PROFILE_PATH)


def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def default_profile() -> dict:
    return {
        "name": "researcher",
        "short_description": "",
        "detailed_description": "",
        "keywords": [],
        "active_projects": [],
        "methodologies_of_interest": [],
        "venues_of_interest": [],
        "avoid_topics": [],
        "seed_papers": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "version": 1,
    }


# ── Default research direction ───────────────────────────────────────────────

INITIAL_DIRECTION = {
    "name": "rl_coding_agent_researcher",
    "short_description": (
        "I am an AI / NLP researcher interested in the intersection of "
        "reinforcement learning, LLM agent post-training, and code generation. "
        "My work focuses on building and evaluating RL environments for coding agents, "
        "particularly for post-training scenarios where agents learn to write, debug, "
        "and optimize code through interaction."
    ),
    "detailed_description": (
        "My core research interest is in designing RL environments and training "
        "paradigms for LLM-based coding agents during the post-training phase. "
        "This includes: (1) RL environment design — constructing sandboxed "
        "environments where coding agents interact with compilers, interpreters, "
        "test harnesses, and version control systems; (2) reward modeling — "
        "designing dense and sparse reward signals from test pass rates, code "
        "quality metrics, runtime efficiency, and functional correctness; "
        "(3) multi-turn agentic workflows — where agents chain tool calls, "
        "read logs, edit files, re-run tests, and iterate toward solutions; "
        "(4) evaluation benchmarks — creating and maintaining benchmarks for "
        "coding agent capabilities in software engineering tasks; "
        "(5) training dynamics — understanding how exploration, credit assignment, "
        "and generalization work in code-generating RL agents. "
        "I follow work from top ML/AI venues (NeurIPS, ICML, ICLR) and "
        "software engineering venues (ICSE, FSE, ASE)."
    ),
    "keywords": [
        "reinforcement learning for code generation",
        "LLM post-training",
        "coding agent environment",
        "RL environment for LLM agents",
        "code generation benchmark",
        "agentic software engineering",
        "program synthesis with RL",
        "reward modeling for code",
        "test-based reward shaping",
        "self-play for coding agents",
    ],
    "active_projects": [
        "RL environment for coding agent post-training",
    ],
    "methodologies_of_interest": [
        "RLHF/RL for code generation",
        "process reward models",
        "Monte Carlo tree search for code",
        "self-play and iterative self-improvement",
        "sandboxed execution environments",
        "synthetic data generation for code",
    ],
    "venues_of_interest": [
        "NeurIPS", "ICML", "ICLR", "COLM",
        "ICSE", "FSE", "ASE", "PLDI",
        "EMNLP", "ACL",
    ],
    "avoid_topics": ["pure NLP without code", "traditional software engineering without ML"],
    "seed_papers": [],
}


def load_profile(path: Optional[str] = None) -> dict:
    p = _profile_path(path)
    if not os.path.exists(p):
        return default_profile()
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default_profile()


def save_profile(profile: dict, path: Optional[str] = None):
    p = _profile_path(path)
    _ensure_dir(p)
    profile["updated_at"] = datetime.now(timezone.utc).isoformat()
    profile["version"] = profile.get("version", 0) + 1
    with open(p, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)


def init_for_research_direction(path: Optional[str] = None) -> dict:
    """Initialise the profile for the default research direction."""
    profile = dict(INITIAL_DIRECTION)
    save_profile(profile, path)
    return profile


def profile_summary_text(profile: dict) -> str:
    parts = []
    if profile.get("short_description"):
        parts.append(f"Research focus: {profile['short_description']}")
    if profile.get("detailed_description"):
        parts.append(f"Details: {profile['detailed_description']}")
    if profile.get("keywords"):
        parts.append(f"Keywords: {', '.join(profile['keywords'])}")
    if profile.get("active_projects"):
        parts.append(f"Active projects: {', '.join(profile['active_projects'])}")
    if profile.get("methodologies_of_interest"):
        parts.append(f"Methodologies: {', '.join(profile['methodologies_of_interest'])}")
    if profile.get("avoid_topics"):
        parts.append(f"Low priority: {', '.join(profile['avoid_topics'])}")
    return "\n".join(parts)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m paper_signal.profile <init|show>", file=sys.stderr)
        sys.exit(1)

    command = sys.argv[1]

    if command == "init":
        profile = init_for_research_direction()
        print(json.dumps({"ok": True, "path": _profile_path(), "keywords": profile["keywords"]}, indent=2, ensure_ascii=False))

    elif command == "show":
        profile = load_profile()
        print(json.dumps(profile, indent=2, ensure_ascii=False))

    else:
        print(f"Unknown command: {command}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
