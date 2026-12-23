"""
Shared configuration for the Paper Discovery Agent.

Centralizes storage paths so all modules use consistent locations.
Override defaults via environment variables:
  LRA_DB_PATH       — full path to SQLite database file
  LRA_PROFILE_PATH  — full path to interest profile JSON
  LRA_STORAGE       — base storage directory (overrides auto-detection)
"""

import json
import os

# ── Auto-detect storage root ─────────────────────────────────────────────────

_WSL_STORAGE = "/mnt/e/LiteratureReview"
_MAC_STORAGE = os.path.expanduser("~/LiteratureReview")
_ENV_STORAGE = os.environ.get("LRA_STORAGE")

def _detect_storage() -> str:
    """Return the base storage directory (prefer internal filesystem over external volumes)."""
    if _ENV_STORAGE:
        return _ENV_STORAGE
    if os.path.isdir(_MAC_STORAGE):
        return _MAC_STORAGE
    if os.path.isdir("/mnt/e"):
        return _WSL_STORAGE
    return _MAC_STORAGE

STORAGE_ROOT = _detect_storage()

# ── Computed paths ───────────────────────────────────────────────────────────

DB_PATH = os.path.join(STORAGE_ROOT, "database", "papers.db")
PROFILE_PATH = os.path.join(STORAGE_ROOT, "profile", "interest_profile.json")
PAPERS_ARXIV_DIR = os.path.join(STORAGE_ROOT, "papers", "arxiv")
PAPERS_S2_DIR = os.path.join(STORAGE_ROOT, "papers", "s2")
EXPORTS_DIR = os.path.join(STORAGE_ROOT, "exports")
NOTES_DIR = os.path.join(STORAGE_ROOT, "notes")

# ── Env override (final say) ─────────────────────────────────────────────────

def get_db_path() -> str:
    return os.environ.get("LRA_DB_PATH") or DB_PATH

def get_profile_path() -> str:
    return os.environ.get("LRA_PROFILE_PATH") or PROFILE_PATH


# ── Generic OpenAI-compatible LLM endpoint (decoupled from any agent) ────────

DEFAULT_LLM_BASE_URL = "http://127.0.0.1:5010/v1"  # local OpenAI-compatible endpoint; override via LLM_BASE_URL
DEFAULT_LLM_MODEL = "qwen"
DEFAULT_LLM_API_KEY = "dummy"
DEFAULT_LLM_TIMEOUT = 120


# ── Researcher profile helpers (generic for any user) ────────────────────────

def load_runtime_profile(path: str = "") -> dict:
    """Load user's interest profile JSON if present, else empty dict."""
    p = path or get_profile_path()
    if not p or not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def get_researcher_name() -> str:
    env = (os.environ.get("LRA_RESEARCHER_NAME") or "").strip()
    if env:
        return env
    prof = load_runtime_profile()
    return str(prof.get("display_name") or prof.get("name") or "the researcher").strip()


def get_researcher_role() -> str:
    env = (os.environ.get("LRA_RESEARCHER_ROLE") or "").strip()
    if env:
        return env
    prof = load_runtime_profile()
    return str(prof.get("role") or "AI/ML researcher").strip()


def get_own_author_aliases() -> list[str]:
    env = (os.environ.get("LRA_AUTHOR_ALIASES") or "").strip()
    if env:
        return [x.strip() for x in env.split(",") if x.strip()]
    prof = load_runtime_profile()
    aliases = prof.get("author_aliases") or []
    return [str(x).strip() for x in aliases if str(x).strip()]


def get_own_s2_author_ids() -> list[str]:
    env = (os.environ.get("LRA_S2_AUTHOR_IDS") or "").strip()
    if env:
        return [x.strip() for x in env.split(",") if x.strip()]
    prof = load_runtime_profile()
    ids = prof.get("s2_author_ids") or []
    return [str(x).strip() for x in ids if str(x).strip()]


def get_paused_topics() -> frozenset[str]:
    """Return paused topic keys from LRA_PAUSED_TOPICS env or profile JSON."""
    env = os.environ.get("LRA_PAUSED_TOPICS")
    if env is not None:
        return frozenset(x.strip() for x in env.split(",") if x.strip())
    prof = load_runtime_profile()
    paused = prof.get("paused_topics")
    if isinstance(paused, list):
        return frozenset(str(x).strip() for x in paused if str(x).strip())
    return frozenset()


def get_avoid_venues() -> list[str]:
    """Return low-signal venue/repository substrings to skip in Stage 1."""
    env = os.environ.get("LRA_AVOID_VENUES")
    if env is not None:
        return [x.strip() for x in env.split(",") if x.strip()]
    prof = load_runtime_profile()
    venues = prof.get("avoid_venues")
    if isinstance(venues, list):
        return [str(x).strip() for x in venues if str(x).strip()]
    return []


def get_dashboard_url() -> str:
    env = (os.environ.get("LRA_DASHBOARD_URL") or "").strip()
    if env:
        return env.rstrip("/")
    prof = load_runtime_profile()
    url = str(prof.get("dashboard_url") or "").strip()
    return (url or "http://localhost:8080").rstrip("/")


def normalize_chat_completions_url(url: str) -> str:
    """Accept either a base URL (.../v1) or full .../chat/completions URL."""
    u = (url or "").strip().rstrip("/")
    if not u:
        u = DEFAULT_LLM_BASE_URL
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def get_llm_url() -> str:
    raw = (
        os.environ.get("LLM_URL")
        or os.environ.get("LLM_BASE_URL")
        or os.environ.get("DEEPSEEK_URL")
        or DEFAULT_LLM_BASE_URL
    )
    return normalize_chat_completions_url(raw)


def get_llm_model() -> str:
    return (
        os.environ.get("LLM_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or DEFAULT_LLM_MODEL
    )


def get_llm_api_key() -> str:
    return (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or DEFAULT_LLM_API_KEY
    )


def get_llm_timeout() -> int:
    raw = os.environ.get("LLM_TIMEOUT", "")
    try:
        return int(raw) if raw else DEFAULT_LLM_TIMEOUT
    except ValueError:
        return DEFAULT_LLM_TIMEOUT


# ── Fallback LLM endpoint (Meta Muse Ember latest when local Qwen unavailable) ─

DEFAULT_FALLBACK_BASE_URL = "https://api.meta.ai/v1"
DEFAULT_FALLBACK_MODEL = "muse-ember-1.1"
DEFAULT_FALLBACK_API_MODE = "responses"  # api.meta.ai native Responses API


def normalize_responses_url(url: str) -> str:
    """Accept either a base URL (.../v1) or full .../responses URL."""
    u = (url or "").strip().rstrip("/")
    if not u:
        u = DEFAULT_FALLBACK_BASE_URL
    if u.endswith("/responses"):
        return u
    if u.endswith("/chat/completions"):
        return u[: -len("/chat/completions")] + "/responses"
    if u.endswith("/v1"):
        return f"{u}/responses"
    return f"{u}/v1/responses"


def get_fallback_llm_base_url() -> str:
    return (
        os.environ.get("LLM_FALLBACK_BASE_URL")
        or os.environ.get("LLM_FALLBACK_URL")
        or DEFAULT_FALLBACK_BASE_URL
    ).strip().rstrip("/")


def get_fallback_llm_model() -> str:
    return os.environ.get("LLM_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL


def get_fallback_llm_api_key() -> str:
    return (
        os.environ.get("LLM_FALLBACK_API_KEY")
        or os.environ.get("META_MODEL_API_KEY")
        or os.environ.get("MODEL_API_KEY")
        or ""
    )


def get_fallback_llm_api_mode() -> str:
    explicit = (os.environ.get("LLM_FALLBACK_API_MODE") or "").strip().lower()
    if explicit in ("responses", "chat_completions", "chat"):
        return "responses" if explicit == "responses" else "chat_completions"
    base = get_fallback_llm_base_url().lower()
    if "api.meta.ai" in base:
        return "responses"
    return "chat_completions"
