"""OpenAlex API client — multi-venue, historical, and citation-graph discovery.

Why OpenAlex alongside arXiv + Semantic Scholar:
  - Covers ALL venues (ACL/EMNLP/NAACL/ICLR/NeurIPS/ICML/ICSE/FSE + physics/fusion
    journals like Nuclear Fusion & Physics of Plasmas that are often not on arXiv)
  - Goes back decades (great for foundational background & landmark backfill)
  - Generous free rate limits without mandatory API key
  - Native citation/reference graphs + open-access URLs + concepts

Env vars (optional):
  OPENALEX_MAILTO   — polite pool email for faster/more reliable access
  OPENALEX_API_KEY  — optional API key if configured
"""

import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

OPENALEX_BASE = "https://api.openalex.org"
RATE_LIMIT_DELAY = 0.25
MAX_RETRIES = 4

_SELECT_FIELDS = (
    "id,doi,title,publication_date,publication_year,cited_by_count,"
    "authorships,abstract_inverted_index,primary_location,open_access,"
    "ids,referenced_works,concepts,type"
)


def _headers_and_params(params: dict) -> tuple[dict, dict]:
    headers = {"User-Agent": "LiteratureReviewAssistant/2.0"}
    mailto = os.environ.get("OPENALEX_MAILTO", "")
    api_key = os.environ.get("OPENALEX_API_KEY", "")
    p = dict(params)
    if mailto:
        p["mailto"] = mailto
    if api_key:
        p["api_key"] = api_key
    return headers, p


def _request(url: str, params: dict, timeout: int = 30) -> dict:
    headers, p = _headers_and_params(params)
    last_resp = None
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(RATE_LIMIT_DELAY)
        resp = requests.get(url, params=p, headers=headers, timeout=timeout)
        last_resp = resp
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = min(2 ** attempt, 30)
            print(f"[OpenAlex] {resp.status_code} — retrying in {wait}s ({attempt}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise requests.HTTPError(f"OpenAlex exhausted {MAX_RETRIES} retries", response=last_resp)


def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """Reconstruct plain-text abstract from OpenAlex's inverted index format."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pos_to_word[pos] = word
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word.keys()))


def _extract_arxiv_id(work: dict) -> str:
    """Extract canonical arXiv ID from OpenAlex ids/locations if present."""
    ids = work.get("ids") or {}
    for candidate in (ids.get("arxiv"), work.get("doi"), (work.get("primary_location") or {}).get("landing_page_url")):
        if not candidate:
            continue
        s = str(candidate)
        if "arxiv" in s.lower():
            m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", s)
            if m:
                return m.group(1)
    return ""


def _short_openalex_id(oa_id: str) -> str:
    """Convert 'https://openalex.org/W12345' -> 'W12345'."""
    if not oa_id:
        return ""
    return oa_id.rstrip("/").split("/")[-1]


def parse_work(work: dict) -> dict:
    """Convert an OpenAlex work JSON into our canonical paper dict."""
    oa_id = _short_openalex_id(work.get("id", ""))
    arxiv_id = _extract_arxiv_id(work)
    doi = work.get("doi") or ""
    canonical_id = arxiv_id or f"oa-{oa_id}"

    authors = []
    for auth in work.get("authorships") or []:
        name = (auth.get("author") or {}).get("display_name", "")
        if name:
            authors.append(name)

    primary_loc = work.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}
    venue = source_obj.get("display_name") or ""
    oa_url = (work.get("open_access") or {}).get("oa_url") or ""
    landing_url = primary_loc.get("landing_page_url") or doi or work.get("id", "")
    url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (landing_url or oa_url)

    concepts = [
        c.get("display_name", "")
        for c in (work.get("concepts") or [])
        if c.get("display_name") and (c.get("score") or 0) >= 0.3
    ][:8]

    pub_date = work.get("publication_date") or (
        str(work.get("publication_year")) if work.get("publication_year") else ""
    )

    return {
        "id": canonical_id,
        "source": "openalex",
        "title": (work.get("title") or "").strip(),
        "authors": authors,
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
        "url": url,
        "published_date": pub_date,
        "categories": concepts,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "is_seed": False,
        "_raw": {
            "openalex_id": oa_id,
            "arxiv_id": arxiv_id,
            "doi": doi,
            "venue": venue,
            "citationCount": work.get("cited_by_count") or 0,
            "oa_url": oa_url,
            "referenced_works": [_short_openalex_id(r) for r in (work.get("referenced_works") or [])],
            "type": work.get("type") or "",
        },
    }


def search(
    query: str,
    limit: int = 25,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_citations: Optional[int] = None,
    sort: str = "relevance_score:desc",
    extra_filters: Optional[list[str]] = None,
) -> list[dict]:
    """Search OpenAlex works across all venues and publication years."""
    filters = ["type:article|preprint|conference-paper|book-chapter|review"]
    if date_from:
        filters.append(f"from_publication_date:{date_from}")
    if date_to:
        filters.append(f"to_publication_date:{date_to}")
    if min_citations is not None and min_citations > 0:
        filters.append(f"cited_by_count:>{min_citations - 1}")
    if extra_filters:
        filters.extend(extra_filters)

    params = {
        "search": query,
        "per-page": min(max(limit, 1), 100),
        "sort": sort,
        "filter": ",".join(filters),
        "select": _SELECT_FIELDS,
    }
    data = _request(f"{OPENALEX_BASE}/works", params)
    return [parse_work(w) for w in (data.get("results") or []) if w.get("title")]


def search_recent(query: str, days: int = 7, limit: int = 25) -> list[dict]:
    """Search works published within the last N days across all venues."""
    today = datetime.now(timezone.utc).date()
    date_from = (today - timedelta(days=days)).isoformat()
    date_to = today.isoformat()
    return search(
        query=query,
        limit=limit,
        date_from=date_from,
        date_to=date_to,
        sort="publication_date:desc",
    )


def search_foundational(
    query: str,
    limit: int = 20,
    min_citations: int = 20,
    year_to: Optional[int] = None,
) -> list[dict]:
    """Search landmark/foundational papers & surveys across all venues and past years."""
    date_to = f"{year_to}-12-31" if year_to else None
    return search(
        query=query,
        limit=limit,
        date_to=date_to,
        min_citations=min_citations,
        sort="cited_by_count:desc",
    )


def resolve_work(identifier: str) -> Optional[dict]:
    """Resolve an OpenAlex ID (W...), DOI, or arXiv ID to full work metadata."""
    ident = (identifier or "").strip()
    if not ident:
        return None
    if ident.startswith("oa-"):
        ident = ident[3:]
    if re.match(r"^W\d+$", ident):
        url = f"{OPENALEX_BASE}/works/{ident}"
        try:
            return _request(url, {"select": _SELECT_FIELDS})
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                return None
            raise
    if ident.lower().startswith("10.") or "doi.org/" in ident.lower():
        doi_clean = ident.split("doi.org/")[-1]
        try:
            return _request(f"{OPENALEX_BASE}/works/https://doi.org/{doi_clean}", {"select": _SELECT_FIELDS})
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                return None
            raise
    if re.match(r"^\d{4}\.\d{4,5}(?:v\d+)?$", ident):
        arxiv_clean = re.sub(r"v\d+$", "", ident)
        try:
            data = _request(
                f"{OPENALEX_BASE}/works",
                {"filter": f"doi:10.48550/arxiv.{arxiv_clean}", "per-page": 1, "select": _SELECT_FIELDS},
            )
            results = data.get("results") or []
            if results:
                return results[0]
        except requests.HTTPError:
            pass
    return None


def get_references(identifier: str, limit: int = 25) -> list[dict]:
    """Backward citation expansion: papers cited BY this work (foundational background)."""
    work = resolve_work(identifier)
    if not work:
        return []
    ref_ids = [_short_openalex_id(r) for r in (work.get("referenced_works") or []) if r][:limit]
    if not ref_ids:
        return []
    # OpenAlex supports pipe-separated OR filter (batch up to 50 IDs in one request!)
    data = _request(
        f"{OPENALEX_BASE}/works",
        {
            "filter": f"openalex_id:{'|'.join(ref_ids[:50])}",
            "per-page": min(len(ref_ids), 50),
            "sort": "cited_by_count:desc",
            "select": _SELECT_FIELDS,
        },
    )
    return [parse_work(w) for w in (data.get("results") or []) if w.get("title")]


def get_citations(identifier: str, limit: int = 25) -> list[dict]:
    """Forward citation expansion: newer papers CITING this work (follow-ups / SOTA)."""
    work = resolve_work(identifier)
    if not work:
        return []
    oa_id = _short_openalex_id(work.get("id", ""))
    if not oa_id:
        return []
    data = _request(
        f"{OPENALEX_BASE}/works",
        {
            "filter": f"cites:{oa_id}",
            "per-page": min(max(limit, 1), 100),
            "sort": "publication_date:desc",
            "select": _SELECT_FIELDS,
        },
    )
    return [parse_work(w) for w in (data.get("results") or []) if w.get("title")]
