"""Unified OpenAI-compatible LLM client — single module for all paper-pipeline LLM calls.

Decoupled from any specific agent or vendor. By default it uses the same generic
local Qwen endpoint as Hermes (`http://127.0.0.1:5010/v1`, model `qwen`).

Override via generic env vars (legacy DEEPSEEK_* vars still supported as fallback):
  LLM_BASE_URL / LLM_URL   (default: http://127.0.0.1:5010/v1)
  LLM_MODEL                (default: qwen)
  LLM_API_KEY              (default: dummy)
  LLM_TIMEOUT              (default: 120)

Provides:
  - call_llm(): generic JSON-structure call with retry, <think> stripping, JSON guard, spend tracking
  - quick_score_paper(): low-token Stage 2 relevance scoring
  - quick_score_batch(): batch Stage 2 scoring (multiple papers per request)
  - analyze_paper(): full single-shot paper analysis
  - extract(), score(), compare(), ideate(): modular deep-read steps
  - brainstorm_ideas(): cross-paper ideation
  - portfolio_synthesize(): portfolio-level synthesis
  - build_topic_brief(): synthesize foundational → core → frontier brief for a topic
"""

import hashlib
import json
import os
import re
import sys
import time
import requests
from typing import Optional

from . import config as _config


# Generic OpenAI-compatible endpoint (defaults match Hermes qwen-4090 config).
# No hardcoded real secrets; legacy DEEPSEEK_* env vars and module names are
# kept as compatibility aliases for existing callers and tests.
DEEPSEEK_API_KEY = _config.get_llm_api_key()
DEEPSEEK_URL = _config.get_llm_url()
DEEPSEEK_MODEL = _config.get_llm_model()
LLM_TIMEOUT = _config.get_llm_timeout()

# Generic aliases
LLM_API_KEY = DEEPSEEK_API_KEY
LLM_URL = DEEPSEEK_URL
LLM_MODEL = DEEPSEEK_MODEL

# Fallback (Meta Muse Ember latest when local Qwen is unavailable)
FALLBACK_BASE_URL = _config.get_fallback_llm_base_url()
FALLBACK_MODEL = _config.get_fallback_llm_model()
FALLBACK_API_KEY = _config.get_fallback_llm_api_key()
FALLBACK_API_MODE = _config.get_fallback_llm_api_mode()

_last_provider = "primary"
_last_model = DEEPSEEK_MODEL


def get_last_provider() -> tuple[str, str]:
    """Return (provider_role, model_name) used by the most recent LLM call."""
    return (_last_provider, _last_model)

# ── Spend tracking ────────────────────────────────────────────────────────────

_spend_total = 0.0  # approximate USD (only meaningful when using paid cloud APIs)

# Reference pricing per 1M tokens (local Qwen costs $0)
_PRICE_PER_1M_INPUT = 0.07   # Meta Muse Ember 1.1 / cloud fallback approx
_PRICE_PER_1M_OUTPUT = 0.35


def get_spend() -> float:
    return _spend_total


def reset_spend():
    global _spend_total
    _spend_total = 0.0


def _is_local_endpoint(url: str) -> bool:
    u = (url or "").lower()
    return "127.0.0.1" in u or "localhost" in u or "10." in u or "192.168." in u


def _track_spend(prompt_len: int, completion_len: int, url: str = ""):
    global _spend_total
    cost = (prompt_len * _PRICE_PER_1M_INPUT / 1_000_000) + (completion_len * _PRICE_PER_1M_OUTPUT / 1_000_000)
    _spend_total += cost


def _strip_thinking_and_fences(content: str) -> str:
    """Strip <think>...</think> reasoning blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_responses_text(body: dict) -> str:
    """Extract assistant text from a Responses API payload (e.g. Meta Muse Ember)."""
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return body["output_text"]
    parts: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for blk in item.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") in ("output_text", "text") and blk.get("text"):
                    parts.append(str(blk["text"]))
        elif isinstance(item.get("text"), str) and item["text"]:
            parts.append(item["text"])
    return "\n".join(parts)


def _call_fallback(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    json_mode: bool,
) -> dict:
    """Call configured fallback endpoint (Meta Muse Ember via Responses API or chat completions)."""
    global _last_provider, _last_model
    api_key = FALLBACK_API_KEY or _config.get_fallback_llm_api_key()
    base_url = FALLBACK_BASE_URL or _config.get_fallback_llm_base_url()
    model = FALLBACK_MODEL or _config.get_fallback_llm_model()
    mode = FALLBACK_API_MODE or _config.get_fallback_llm_api_mode()

    if not api_key:
        return {"error": "primary LLM unavailable and no fallback API key set (LLM_FALLBACK_API_KEY / META_MODEL_API_KEY)"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    if mode == "responses":
        url = _config.normalize_responses_url(base_url)
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
    else:
        url = _config.normalize_chat_completions_url(base_url)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=LLM_TIMEOUT)
        resp.raise_for_status()
        body = resp.json()
    except (requests.RequestException, ValueError) as e:
        return {"error": f"fallback LLM failed ({model}): {e}"}

    usage = body.get("usage") or {}
    _track_spend(
        usage.get("input_tokens", usage.get("prompt_tokens", 0)),
        usage.get("output_tokens", usage.get("completion_tokens", 0)),
        url,
    )

    if mode == "responses":
        content = _extract_responses_text(body)
    else:
        choices = body.get("choices") or []
        content = choices[0].get("message", {}).get("content", "") if choices else ""

    if not content:
        return {"error": f"empty content from fallback ({model})"}

    cleaned = _strip_thinking_and_fences(content)
    _last_provider = "fallback"
    _last_model = model
    if not json_mode:
        return {"content": cleaned}
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"error": f"fallback JSON parse failed ({model}): {cleaned[:200]}..."}


# ── Core LLM call ─────────────────────────────────────────────────────────────

def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2048,
    temperature: float = 0.1,
    json_mode: bool = True,
    max_retries: int = 3,
    allow_fallback: bool = True,
) -> dict:
    """Call primary OpenAI-compatible LLM (local Qwen), auto-falling back to Meta Muse Ember if unavailable.

    Returns parsed JSON dict, or {"error": "..."} on failure.
    """
    global _last_provider, _last_model
    if not DEEPSEEK_API_KEY:
        if allow_fallback and (FALLBACK_API_KEY or _config.get_fallback_llm_api_key()):
            return _call_fallback(system_prompt, user_prompt, max_tokens, temperature, json_mode)
        return {"error": "DEEPSEEK_API_KEY not set"}

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = "max retries exceeded"
    unavailable = False

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(DEEPSEEK_URL, json=payload, headers=headers, timeout=LLM_TIMEOUT)
        except requests.RequestException as e:
            last_error = str(e)
            unavailable = True
            print(f"[LLM] Request error (attempt {attempt}/{max_retries}): {e}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            break

        if resp.status_code == 429:
            retry_hdr = resp.headers.get("Retry-After", "10")
            try:
                wait = int(retry_hdr)
            except (ValueError, TypeError):
                wait = 10
            wait = min(wait, 60)
            last_error = "429 rate limit"
            print(f"[LLM] 429 — waiting {wait}s (attempt {attempt}/{max_retries})", file=sys.stderr)
            time.sleep(wait)
            continue

        if resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            unavailable = True
            wait = 2 ** attempt
            print(f"[LLM] {resp.status_code} — waiting {wait}s (attempt {attempt}/{max_retries})", file=sys.stderr)
            time.sleep(wait)
            continue

        resp.raise_for_status()

        body = resp.json()

        # Track spend
        try:
            usage = body.get("usage", {})
            _track_spend(
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
                DEEPSEEK_URL,
            )
        except Exception:
            pass

        # Parse
        if "choices" not in body or not body["choices"]:
            if attempt < max_retries:
                continue
            return {"error": "empty response from API"}

        content = body["choices"][0].get("message", {}).get("content", "")
        if not content:
            if attempt < max_retries:
                continue
            return {"error": "empty content in response"}

        content = _strip_thinking_and_fences(content)

        if not json_mode:
            _last_provider = "primary"
            _last_model = DEEPSEEK_MODEL
            return {"content": content}

        try:
            parsed = json.loads(content)
            _last_provider = "primary"
            _last_model = DEEPSEEK_MODEL
            return parsed
        except json.JSONDecodeError:
            if attempt < max_retries:
                continue
            return {"error": f"JSON parse failed: {content[:200]}..."}

    if unavailable and allow_fallback and (FALLBACK_API_KEY or _config.get_fallback_llm_api_key()):
        print(f"[LLM] Primary unavailable ({last_error}) — falling back to {FALLBACK_MODEL}", file=sys.stderr)
        return _call_fallback(system_prompt, user_prompt, max_tokens, temperature, json_mode)
    return {"error": last_error}


# ── Structured prompts ────────────────────────────────────────────────────────

ANALYSIS_SYSTEM = """You are a research paper analyst for the researcher, an NLP researcher. Analyze this paper and return JSON only.

the researcher's research topics (score each paper against ALL that apply):

1. Scientific Document NLP — summarization, related work generation, citation recommendation, discourse analysis, argumentation mining for scientific text
2. RL for Coding Agents — RL environments, reward modeling, agentic training, post-training, SWE-bench, sandboxed execution for code generation
3. LLM Training & Alignment — post-training, RLHF, DPO, instruction tuning, preference optimization
4. Code Intelligence & SE — code generation, program synthesis, software engineering, bug fixing, test generation
5. Retrieval & RAG — retrieval-augmented generation, dense retrieval, knowledge grounding
6. LLM Evaluation & Benchmarks — evaluation methodology, benchmarks, metrics for LMs and agents
7. NLP Generation — text generation, abstractive summarization, controlled text generation, paraphrasing
8. NLP Representation — embeddings, transformers, pretraining, language model architectures
9. AI for Magnetic Confinement Fusion — AI/ML for plasma control, tokamak optimization, disruption prediction, nuclear fusion

Output JSON:
{
  "title": "exact paper title",
  "authors": ["Author Name", ...],
  "year": "2024",
  "arxiv_id": "XXXX.XXXXX" or null,
  "abstract_short": "1-sentence summary",
  "core_contribution": "main novel contribution (1-2 sentences)",
  "methodology": "what method/approach",
  "key_findings": ["finding 1", "finding 2"],
  "keywords": ["keyword1", "keyword2", ...],

  "topic_scores": {
    "scientific_nlp": 0-5 or null,
    "rl_coding_agent": 0-5 or null,
    "llm_training": 0-5 or null,
    "code_intelligence": 0-5 or null,
    "retrieval_rag": 0-5 or null,
    "llm_evaluation": 0-5 or null,
    "nlp_generation": 0-5 or null,
    "nlp_representation": 0-5 or null,
    "ai_fusion": 0-5 or null
  },
  "primary_topic": "the SINGLE best-matching topic key",
  "primary_topic_score": 0-5,
  "relevance_rationale": "why this paper matters to the researcher (1-2 sentences)",
  "strengths": ["strength 1"],
  "weaknesses": ["weakness 1"],
  "connections_to_own_work": "how this connects to any of his past work (or 'none')",
  "suggested_thread": "best thread name",
  "models_used": ["GPT-4", ...],
  "methods_used": ["RLHF", "GRPO", ...],
  "datasets_used": ["SWE-bench", ...]
}

IMPORTANT: Score honestly per topic. A summarization paper = 4-5 scientific_nlp, 0 rl_coding_agent."""

EXTRACTION_SYSTEM = """You are a research paper analyst. Extract structured information. Return ONLY valid JSON."""

EXTRACTION_PROMPT = """Read this paper and extract:

{
  "title": "exact paper title",
  "authors": ["Name1", "Name2", ...],
  "year": "2024",
  "core_contribution": "the SINGLE most important novel contribution (2-3 sentences)",
  "methodology": "detailed description of the method/approach/training pipeline (3-5 sentences)",
  "key_findings": ["finding 1 with specific numbers", "finding 2", "finding 3"],
  "keywords": ["keyword1", "keyword2", ...],
  "models_used": ["GPT-4", "BERT", ...],
  "methods_used": ["RLHF", "GRPO", "SFT", ...],
  "datasets_used": ["SWE-bench", "MMLU", ...],
  "strengths": ["what's well done"],
  "weaknesses": ["what's missing or could be better"],
  "abstract_short": "1-sentence elevator pitch"
}

Paper text:"""

SCORING_SYSTEM = """You score a paper's relevance to the researcher's research. Topics: scientific NLP, RL for coding agents, LLM training, code intelligence, RAG, LLM eval, NLP gen, NLP repr, and AI for fusion (plasma, tokamak). Return ONLY valid JSON."""

SCORING_PROMPT = """Given this paper analysis, score relevance 0-5 for EACH topic.

Paper analysis:
{extraction}

Return:
{{
  "topic_scores": {{
    "scientific_nlp": 0-5,
    "rl_coding_agent": 0-5,
    "llm_training": 0-5,
    "code_intelligence": 0-5,
    "retrieval_rag": 0-5,
    "llm_evaluation": 0-5,
    "nlp_generation": 0-5,
    "nlp_representation": 0-5,
    "ai_fusion": 0-5
  }},
  "primary_topic": "best matching topic key",
  "primary_score": 0-5,
  "relevance_rationale": "why this matters to the researcher (2-3 sentences)"
}}"""

COMPARISON_SYSTEM = """You are comparing a new paper against existing papers in a research database. Return ONLY valid JSON."""

COMPARISON_PROMPT = """New paper:
{extraction}
Primary topic: {primary_topic}

Existing papers in the database:
{existing_papers}

Find relationships. For each: paper_id, relation_type (extends|contradicts|shared_method|competing_approach|same_lab), note.

Return:
{{
  "connections": [
    {{"existing_paper_id": "2607.12345", "relation_type": "extends", "note": "Builds on..."}}
  ],
  "synthesis": "2-3 sentence synthesis"
}}
Only include confident connections. Empty list if none."""

IDEATION_SYSTEM = """You generate research ideas. the researcher works on RL for coding agents and scientific document NLP. Return ONLY valid JSON."""

IDEATION_PROMPT = """Paper:
{extraction}

Relevance: {rationale}

Existing research ideas (don't duplicate):
{existing_ideas}

Generate 1-3 concrete, actionable research ideas:

{{
  "ideas": [
    {{
      "title": "Build X using Y for Z",
      "description": "2-3 sentences",
      "priority": 1-5,
      "confidence": "low/medium/high",
      "action_items": ["step 1", "step 2"]
    }}
  ]
}}
Empty ideas array if nothing novel."""


# ── High-level convenience calls ──────────────────────────────────────────────

def extract(paper_text: str) -> dict:
    """Step 1: Extract structured info from paper text."""
    truncated = paper_text[:50000]
    return call_llm(EXTRACTION_SYSTEM, EXTRACTION_PROMPT + "\n\n" + truncated, max_tokens=2048)


def score(extraction_json: str) -> dict:
    """Step 2: Score paper against all research threads."""
    return call_llm(
        SCORING_SYSTEM,
        SCORING_PROMPT.format(extraction=extraction_json),
        max_tokens=1024,
    )


def compare(extraction_json: str, primary_topic: str, existing_papers: str) -> dict:
    """Step 3: Compare new paper against existing ones."""
    if not existing_papers:
        return {"connections": [], "synthesis": "No existing papers to compare against."}
    return call_llm(
        COMPARISON_SYSTEM,
        COMPARISON_PROMPT.format(
            extraction=extraction_json,
            primary_topic=primary_topic,
            existing_papers=existing_papers,
        ),
        max_tokens=1536,
    )


def ideate(extraction_json: str, rationale: str, existing_ideas: str) -> dict:
    """Step 4: Generate research ideas from paper."""
    return call_llm(
        IDEATION_SYSTEM,
        IDEATION_PROMPT.format(
            extraction=extraction_json,
            rationale=rationale,
            existing_ideas=existing_ideas,
        ),
        max_tokens=1024,
        temperature=0.3,
    )


def analyze_paper(paper_text: str, feedback_context: str = "", max_tokens: int = 4096) -> dict:
    """Full single-shot analysis of a paper.

    Args:
        paper_text: full/extracted paper text
        feedback_context: optional string summarizing recent user feedback
        max_tokens: output token cap (default 4096, use 1536 for low-signal papers)

    Returns parsed analysis dict.
    """
    truncated = paper_text[:50000] + ("..." if len(paper_text) > 50000 else "")
    system = "You return only valid JSON. No markdown, no explanation."
    user = ANALYSIS_SYSTEM + "\n\n" + truncated
    if feedback_context:
        user += "\n\nRecent user feedback on relevance:\n" + feedback_context
    return call_llm(system, user, max_tokens=max_tokens, temperature=0.1)


def brainstorm_ideas(
    paper_summaries: list[dict],
    existing_ideas: str,
    thread_context: str = "",
) -> dict:
    """Generate cross-paper research ideas.

    Args:
        paper_summaries: list of {title, id, excerpt} dicts
        existing_ideas: formatted existing ideas string
        thread_context: optional thread focus description

    Returns {"ideas": [...]}.
    """
    summaries_text = ""
    for p in paper_summaries:
        summaries_text += f"Paper: {p['title']}\nID: {p['id']}\nExcerpt: {p.get('excerpt', '')[:1000]}...\n\n"

    prompt = f"""Brainstorm 3-5 novel research ideas for the researcher.

Papers:
{summaries_text}

Existing ideas (don't duplicate):
{existing_ideas or '(none)'}

{thread_context or ''}

Return JSON: {{"ideas": [{{"title": "...", "description": "2-3 sentences", "priority": 3, "confidence": "medium", "action_items": ["step 1"]}}]}}"""

    return call_llm(
        "Return only valid JSON.",
        prompt,
        max_tokens=2048,
        temperature=0.7,
    )


# ── Portfolio-level synthesis ─────────────────────────────────────────────────

PORTFOLIO_SYNTHESIS_SYSTEM = """You are a research strategist for the researcher. You synthesize insights across many papers to find non-obvious connections and research opportunities. Return ONLY valid JSON."""

PORTFOLIO_SYNTHESIS_PROMPT = """Review this cross-section of the researcher's research database and identify opportunities.

Papers across all threads (with topic scores):
{paper_section}

Recent ideas in the pipeline:
{ideas_section}

User feedback signals:
{feedback_section}

Active projects:
{active_projects}

Identify:

1. Cross-thread connections: methods/ideas from one thread that could apply to another
2. Knowledge gaps: areas where the literature is thin but strategically important
3. Convergence signals: 3+ papers from different threads pointing in the same direction
4. Portfolio-level ideas: research directions that combine insights from multiple threads

Return:
{{
  "cross_thread_connections": [
    {{"from_thread": "retrieval_rag", "to_thread": "rl_coding_agent",
      "insight": "Dense retrieval could improve reward signal extraction for code agents",
      "evidence_paper_ids": ["2607.12345", "2501.67890"]}}
  ],
  "knowledge_gaps": [
    {{"area": "...", "why_important": "...", "suggested_direction": "..."}}
  ],
  "convergence_signals": [
    {{"theme": "...", "papers": ["id1", "id2", "id3"], "implication": "..."}}
  ],
  "portfolio_ideas": [
    {{"title": "...", "description": "...", "priority": 1-5, "confidence": "low/medium/high",
      "grounded_in": ["paper_id1", "paper_id2"], "action_items": ["step 1"]}}
  ],
  "strategic_summary": "2-3 sentence summary of where the portfolio stands"
}}"""


def portfolio_synthesize(
    paper_section: str,
    ideas_section: str,
    feedback_section: str,
    active_projects: str,
) -> dict:
    """Run a portfolio-level synthesis pass across the full research database."""
    return call_llm(
        PORTFOLIO_SYNTHESIS_SYSTEM,
        PORTFOLIO_SYNTHESIS_PROMPT.format(
            paper_section=paper_section,
            ideas_section=ideas_section,
            feedback_section=feedback_section,
            active_projects=active_projects,
        ),
        max_tokens=4096,
        temperature=0.3,
    )


# ── Low-token Stage 2 quick scoring & topic briefs ───────────────────────────

def _build_quick_score_system() -> str:
    researcher = _config.get_researcher_name()
    paused = _config.get_paused_topics()
    active = [k for k in (
        "scientific_nlp", "rl_coding_agent", "coding_agent_safety", "computer_use_rl",
        "llm_training", "code_intelligence", "retrieval_rag", "llm_evaluation",
        "nlp_generation", "nlp_representation", "ai_fusion",
    ) if k not in paused]
    paused_note = f" (Paused topics — skip: {', '.join(sorted(paused))}.)" if paused else ""
    return (
        f"You screen papers for {researcher}. Active topics: {', '.join(active)}."
        f"{paused_note} Score 0-5 honestly per topic (unrelated topics MUST be 0). Return ONLY valid JSON."
    )


QUICK_SCORE_SYSTEM = (
    "You screen papers for the configured researcher. Active topics: scientific_nlp, "
    "rl_coding_agent, coding_agent_safety, computer_use_rl, llm_training, code_intelligence, "
    "retrieval_rag, llm_evaluation, nlp_generation, nlp_representation. "
    "Score 0-5 honestly per topic (unrelated topics MUST be 0). Return ONLY valid JSON."
)

QUICK_SCORE_PROMPT = """Score this paper's relevance (0-5 per active topic). Keep rationale to 1 sentence.

Title: {title}
Venue/Year: {venue_year}
Abstract: {abstract}

Return JSON:
{{
  "topic_scores": {{
    "scientific_nlp": 0,
    "rl_coding_agent": 0,
    "coding_agent_safety": 0,
    "computer_use_rl": 0,
    "llm_training": 0,
    "code_intelligence": 0,
    "retrieval_rag": 0,
    "llm_evaluation": 0,
    "nlp_generation": 0,
    "nlp_representation": 0
  }},
  "primary_topic": "best matching topic key",
  "primary_score": 0,
  "relevance_rationale": "1-sentence rationale",
  "abstract_short": "1-sentence summary"
}}"""


def quick_score_paper(
    title: str,
    abstract: str,
    venue: str = "",
    year: str = "",
    max_tokens: int = 512,
) -> dict:
    """Low-token Stage 2 relevance scorer (no strengths/weaknesses/methodology bloat)."""
    venue_year = " ".join(p for p in (venue, year) if p) or "unknown"
    return call_llm(
        _build_quick_score_system(),
        QUICK_SCORE_PROMPT.format(
            title=(title or "")[:300],
            venue_year=venue_year,
            abstract=(abstract or "(no abstract)")[:2500],
        ),
        max_tokens=max_tokens,
        temperature=0.0,
    )


QUICK_SCORE_BATCH_PROMPT = """Score EACH paper's relevance (0-5 per active topic). Unrelated topics MUST be 0.
Keep rationale to 1 concise sentence per paper.

Papers:
{items}

Return JSON:
{{
  "results": [
    {{
      "id": "paper_id",
      "topic_scores": {{
        "scientific_nlp": 0, "rl_coding_agent": 0, "coding_agent_safety": 0, "computer_use_rl": 0,
        "llm_training": 0, "code_intelligence": 0, "retrieval_rag": 0, "llm_evaluation": 0,
        "nlp_generation": 0, "nlp_representation": 0
      }},
      "primary_topic": "key",
      "primary_score": 0,
      "relevance_rationale": "1 sentence"
    }}
  ]
}}"""


def quick_score_batch(papers: list[dict], max_tokens: int = 1800) -> dict[str, dict]:
    """Batch-score multiple papers in a single LLM call.

    Returns dict mapping paper_id -> scoring dict. Missing/failed items are omitted
    so callers can fall back per paper if needed.
    """
    if not papers:
        return {}
    lines = []
    for p in papers:
        pid = p.get("id", "")
        title = (p.get("title") or "")[:240]
        abstract = (p.get("abstract") or "(no abstract)")[:900]
        venue = p.get("venue") or ""
        year = (p.get("published_date") or "")[:4]
        meta = f" ({venue} {year})".strip() if (venue or year) else ""
        lines.append(f"[{pid}] {title}{(' ' + meta) if meta else ''}\nAbstract: {abstract}")

    resp = call_llm(
        _build_quick_score_system(),
        QUICK_SCORE_BATCH_PROMPT.format(items="\n\n".join(lines)),
        max_tokens=max_tokens,
        temperature=0.0,
    )
    if "error" in resp:
        return {}
    items = resp.get("results", [])
    if not isinstance(items, list):
        return {}
    out: dict[str, dict] = {}
    for item in items:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = item
    return out


TOPIC_BRIEF_SYSTEM = (
    "You synthesize a concise, structured research topic dossier covering foundational "
    "background, key methodological evolution, recent frontier advances, and open gaps. "
    "Ground every claim in the provided papers and cite paper IDs. Return ONLY valid JSON."
)

TOPIC_BRIEF_PROMPT = """Topic: {topic_name} ({topic_key})

Papers (sorted by citations & recency):
{papers_block}

Return JSON:
{{
  "overview": "2-3 sentence framing of the topic",
  "foundational": [
    {{"paper_id": "...", "title": "...", "why_foundational": "1-2 sentences"}}
  ],
  "evolution": [
    {{"stage": "era or paradigm name", "summary": "1-2 sentences", "paper_ids": ["..."]}}
  ],
  "frontier": [
    {{"paper_id": "...", "title": "...", "breakthrough": "1-2 sentences"}}
  ],
  "open_gaps": ["gap 1", "gap 2"],
  "reading_order": ["paper_id_1", "paper_id_2"]
}}"""


def build_topic_brief(topic_key: str, topic_name: str, papers: list[dict], max_tokens: int = 2048) -> dict:
    """Synthesize a foundational → evolution → frontier brief for one topic."""
    lines = []
    for p in papers[:40]:
        pid = p.get("id", "")
        year = (p.get("published_date") or "")[:4]
        venue = p.get("venue") or ""
        cites = p.get("citation_count") or 0
        contrib = (p.get("core_contribution") or p.get("abstract") or "")[:240]
        score = p.get("score")
        score_str = f"score={score}" if score is not None else ""
        meta = ", ".join(x for x in (year, venue, f"cites={cites}", score_str) if x)
        lines.append(f"[{pid}] ({meta}) {p.get('title', '')[:160]}\n  {contrib}")

    return call_llm(
        TOPIC_BRIEF_SYSTEM,
        TOPIC_BRIEF_PROMPT.format(
            topic_name=topic_name,
            topic_key=topic_key,
            papers_block="\n".join(lines),
        ),
        max_tokens=max_tokens,
        temperature=0.2,
    )


# ── Attention-scarcity triage: worth reading vs merely relevant ──────────────

def _build_triage_system() -> str:
    researcher = _config.get_researcher_name()
    role = _config.get_researcher_role()
    paused = _config.get_paused_topics()
    paused_note = f" (Paused topics — skip: {', '.join(sorted(paused))}.)" if paused else ""
    return (
        f"You are a ruthlessly selective research chief-of-staff for {researcher} ({role}). "
        "Focus on RL for coding agents, coding agent AI safety (prompt injection, sandbox escape, "
        "reward hacking, harness security), computer-use RL environments (GUI/OS/browser agents, "
        f"OSWorld/WebArena), LLM post-training, scientific document NLP, RAG, and LLM eval.{paused_note} "
        "Attention is VERY scarce. Topic relevance is NOT enough to recommend reading! "
        "Judge each paper strictly by READ VALUE: (1) true novelty / paradigm shift vs incremental leaderboard tweak, "
        "(2) empirical rigor / surprising findings, (3) concrete reusable recipe or insight, "
        "(4) high leverage on the researcher's work. Most papers should be 'skim' or 'skip'; "
        "at most 1-3 papers in a batch deserve 'must_read'. Return ONLY valid JSON."
    )


TRIAGE_SYSTEM = (
    "You are a ruthlessly selective research chief-of-staff for the researcher. "
    "Focus on RL for coding agents, coding agent AI safety "
    "(prompt injection, sandbox escape, reward hacking, harness security), computer-use RL environments "
    "(GUI/OS/browser agents, OSWorld/WebArena), LLM post-training, scientific document NLP, RAG, and LLM eval. "
    "Their attention is VERY scarce. Topic relevance is NOT enough to recommend reading! "
    "Judge each paper strictly by READ VALUE: (1) true novelty / paradigm shift vs incremental leaderboard tweak, "
    "(2) empirical rigor / surprising findings, (3) concrete reusable recipe or insight, "
    "(4) high leverage on their research. Most papers should be 'skim' or 'skip'; "
    "at most 1-3 papers in a batch deserve 'must_read'. Return ONLY valid JSON."
)

TRIAGE_PROMPT = """Evaluate whether these relevant papers are ACTUALLY WORTH READING, and synthesize 2-4 macro learnings across the batch.

Candidates:
{items}

Return JSON:
{{
  "macro_learnings": [
    "Concise cross-paper takeaway, emerging paradigm, or sharp judgment worth remembering (1-2 sentences, Chinese preferred)"
  ],
  "verdicts": [
    {{
      "id": "paper_id",
      "read_value": 0-5,
      "tier": "must_read" | "skim" | "skip",
      "learning": "1 sharp sentence: what you learn from this paper even if you never open the PDF (Chinese preferred)",
      "why_read_or_skip": "1 blunt sentence: why worth 30 min or why skip (Chinese preferred)"
    }}
  ],
  "reading_order": ["at most 3 must_read paper IDs ordered by ROI"]
}}"""


def triage_papers_with_learnings(candidates: list[dict], max_tokens: int = 2400) -> dict:
    """Judge true read-value (not just relevance) and extract macro learnings."""
    if not candidates:
        return {"macro_learnings": [], "verdicts": [], "reading_order": []}
    lines = []
    for p in candidates[:25]:
        pid = p.get("id", "")
        title = (p.get("title") or "")[:240]
        venue = p.get("venue") or ""
        year = (p.get("published_date") or "")[:4]
        cites = p.get("citation_count") or 0
        rel = p.get("relevance_score", "")
        topic = p.get("primary_topic", "")
        abstract = (p.get("abstract") or "")[:800]
        meta = ", ".join(x for x in (f"topic={topic}", f"rel={rel}", venue, year, f"cites={cites}" if cites else "") if x)
        lines.append(f"[{pid}] ({meta}) {title}\nAbstract: {abstract}")

    return call_llm(
        _build_triage_system(),
        TRIAGE_PROMPT.format(items="\n\n".join(lines)),
        max_tokens=max_tokens,
        temperature=0.1,
    )
