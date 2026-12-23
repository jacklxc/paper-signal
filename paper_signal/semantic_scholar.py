"""
Semantic Scholar API wrapper for the Paper Discovery Agent.

Uses the Semantic Scholar API (REST + GraphQL endpoints).
No external dependency beyond stdlib + requests.
"""

import sys
import time
import requests
import random
import re
import os
from datetime import datetime, timezone
from typing import Optional

S2_API_BASE = "https://api.semanticscholar.org/graph/v1"
S2_RECOMMENDATIONS = "https://api.semanticscholar.org/recommendations/v1"
S2_API_KEY = os.environ.get("S2_API_KEY", "")
RATE_LIMIT_DELAY = 1.0 if S2_API_KEY else 5.0  # 1s with key, 5s without
MAX_RETRIES = 5         # max retries on 429 / 5xx

# Key fields we request from S2
_PAPER_FIELDS = (
    "paperId,externalIds,title,authors,abstract,url,"
    "venue,year,publicationDate,citationCount,fieldsOfStudy"
)
_AUTHOR_FIELDS = "authorId,name"


def _rate_limit():
    time.sleep(RATE_LIMIT_DELAY)


def _request_with_retry(url: str, params: dict, timeout: int = 30) -> dict:
    """GET request with exponential backoff on 429/5xx."""
    headers = {"x-api-key": S2_API_KEY} if S2_API_KEY else {}
    for attempt in range(1, MAX_RETRIES + 1):
        _rate_limit()
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code == 429:
            retry_hdr = resp.headers.get("Retry-After", "")
            try:
                wait = int(retry_hdr)
            except (ValueError, TypeError):
                wait = min(2 ** attempt + random.uniform(0, 1), 30)
            wait = min(wait, 60)
            print(f"[S2] 429 rate limit — retrying in {wait:.0f}s (attempt {attempt}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(wait)
            continue
        if resp.status_code >= 500:
            wait = 2 ** attempt
            print(f"[S2] {resp.status_code} server error — retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise requests.HTTPError(f"S2 API exhausted {MAX_RETRIES} retries", response=resp)


def _parse_paper(raw: dict) -> dict:
    """Convert S2 API paper JSON to our canonical format."""
    authors = []
    for a in raw.get("authors", []):
        authors.append(a.get("name", ""))

    published_date = raw.get("publicationDate", "") or str(raw.get("year", ""))

    return {
        "id": raw.get("paperId", ""),
        "source": "semantic_scholar",
        "title": raw.get("title", ""),
        "authors": authors,
        "abstract": raw.get("abstract", ""),
        "url": raw.get("url", ""),
        "published_date": published_date,
        "categories": raw.get("fieldsOfStudy", []),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "is_seed": False,
        "_raw": {  # keep raw fields that matter
            "citationCount": raw.get("citationCount", 0),
            "externalIds": raw.get("externalIds", {}),
            "venue": raw.get("venue", ""),
        },
    }


def search(query: str, limit: int = 20, year_from: Optional[int] = None,
           year_to: Optional[int] = None) -> list[dict]:
    """
    Search papers on Semantic Scholar.

    Parameters:
        query: free-text search query
        limit: max results (1-100)
        year_from: optional start year for recency filter (e.g. 2025)
        year_to: optional end year for recency filter (e.g. 2026)

    Returns list of paper dicts.
    """
    url = f"{S2_API_BASE}/paper/search"
    params = {
        "query": query,
        "limit": min(limit, 100),
        "fields": _PAPER_FIELDS,
    }
    # Add recency filter if requested (daily discovery uses this to avoid old papers)
    if year_from or year_to:
        yf = str(year_from) if year_from else ""
        yt = str(year_to) if year_to else ""
        params["year"] = f"{yf}-{yt}" if (yf or yt) else None
        if params["year"] is None:
            del params["year"]
    data = _request_with_retry(url, params)
    papers = data.get("data", [])
    return [_parse_paper(p) for p in papers]


def get_recommendations(
    paper_id: str, limit: int = 20
) -> list[dict]:
    """
    Get recommendations based on a seed paper.
    Uses Semantic Scholar's recommendation API.

    Parameters:
        paper_id: Semantic Scholar paper ID (or arXiv ID with 'ArXiv:' prefix)
        limit: max results

    Returns list of paper dicts.
    """
    url = f"{S2_RECOMMENDATIONS}/papers/forpaper/{paper_id}"
    params = {
        "limit": min(limit, 100),
        "fields": _PAPER_FIELDS,
    }
    data = _request_with_retry(url, params)
    papers = data.get("recommendedPapers", data.get("data", []))
    return [_parse_paper(p) for p in papers]


def get_paper_details(paper_id: str) -> Optional[dict]:
    """Fetch full details for a specific paper by its S2 paper ID."""
    url = f"{S2_API_BASE}/paper/{paper_id}"
    params = {"fields": _PAPER_FIELDS}
    try:
        data = _request_with_retry(url, params)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    return _parse_paper(data)


def get_citations(paper_id: str, limit: int = 20) -> list[dict]:
    """
    Get papers that cite this paper.

    Parameters:
        paper_id: Semantic Scholar paper ID (or 'ArXiv:<id>')
        limit: max results (1-100)
    """
    url = f"{S2_API_BASE}/paper/{paper_id}/citations"
    params = {
        "limit": min(limit, 100),
        "fields": _PAPER_FIELDS,
    }
    try:
        data = _request_with_retry(url, params)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return []
        raise
    papers = data.get("data", [])
    return [_parse_paper(p.get("citingPaper", p)) for p in papers]


def get_references(paper_id: str, limit: int = 20) -> list[dict]:
    """
    Get papers referenced (cited) by this paper.

    Parameters:
        paper_id: Semantic Scholar paper ID (or 'ArXiv:<id>')
        limit: max results (1-100)
    """
    url = f"{S2_API_BASE}/paper/{paper_id}/references"
    params = {
        "limit": min(limit, 100),
        "fields": _PAPER_FIELDS,
    }
    try:
        data = _request_with_retry(url, params)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return []
        raise
    papers = data.get("data", [])
    return [_parse_paper(p.get("citedPaper", p)) for p in papers]


def search_by_arxiv_id(arxiv_id: str) -> Optional[dict]:
    """
    Look up a paper on Semantic Scholar by its arXiv ID.
    Uses S2's external ID lookup.
    """
    url = f"{S2_API_BASE}/paper/ArXiv:{arxiv_id}"
    params = {"fields": _PAPER_FIELDS}
    try:
        data = _request_with_retry(url, params)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    return _parse_paper(data)


def search_by_title(title: str) -> Optional[dict]:
    """Search S2 by paper title, return best match with full metadata."""
    # Clean title for search
    clean = re.sub(r'\.pdf$', '', title)
    clean = re.sub(r'[_\-\d]+$', '', clean)  # strip trailing numbers like '2607.15273'
    clean = clean.strip()
    if len(clean) < 10:
        return None

    url = f"{S2_API_BASE}/paper/search"
    params = {
        "query": clean[:200],
        "limit": 3,
        "fields": _PAPER_FIELDS + ",authors.name,authors.authorId",
    }
    try:
        data = _request_with_retry(url, params)
        papers = data.get("data", [])
        if not papers:
            return None
        # Return best match (S2's ranking is usually good)
        return _parse_paper(papers[0])
    except requests.HTTPError:
        return None


def get_s2_structured(paper_id_or_arxiv: str) -> Optional[dict]:
    """Get full structured metadata from S2. Tries arXiv ID first, then direct ID.
    Returns dict with: title, authors, year, abstract, url, venue, citationCount,
    fieldsOfStudy, externalIds (including ArXiv ID).
    """
    # Try arXiv ID lookup first
    if re.match(r'^\d{4}\.\d{4,5}', paper_id_or_arxiv):
        paper = search_by_arxiv_id(paper_id_or_arxiv)
    else:
        paper = get_paper_details(paper_id_or_arxiv)

    if not paper:
        return None

    return {
        "title": paper.get("title", ""),
        "authors": paper.get("authors", []),
        "year": (paper.get("published_date", "") or "")[:4],
        "published_date": paper.get("published_date", ""),  # full ISO date from S2
        "abstract": paper.get("abstract", ""),
        "url": paper.get("url", ""),
        "venue": paper.get("_raw", {}).get("venue", ""),
        "citation_count": paper.get("_raw", {}).get("citationCount", 0),
        "fields_of_study": paper.get("categories", []),
        "arxiv_id": paper.get("_raw", {}).get("externalIds", {}).get("ArXiv", ""),
        "s2_id": paper.get("id", ""),
    }
