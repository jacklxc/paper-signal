"""
arXiv API wrapper for the Paper Discovery Agent.

Uses the arXiv API (search endpoint) directly via HTTP requests.
No external dependency beyond the stdlib + requests.
"""

import sys
import time
import requests
from datetime import datetime, timezone
from typing import Optional
import xml.etree.ElementTree as ET

ARXIV_BASE = "http://export.arxiv.org/api/query"
ARXIV_SEARCH = "http://export.arxiv.org/api/query"
MAX_RESULTS = 100
RATE_LIMIT_DELAY = 3.0  # arXiv requires 3-second delay between calls


def _ns(tag: str) -> str:
    """Qualify a tag with the arXiv Atom namespace."""
    return f"{{http://www.w3.org/2005/Atom}}{tag}"


def _ns2(tag: str) -> str:
    """Qualify a tag with the arXiv Opensearch namespace."""
    return f"{{http://a9.com/-/spec/opensearch/1.1/}}{tag}"


def search(
    query: str,
    max_results: int = 20,
    sort_by: str = "submittedDate",
    sort_order: str = "descending",
    start: int = 0,
) -> list[dict]:
    """
    Search arXiv via the query API.

    Parameters:
        query: arXiv search query (e.g. 'cat:cs.AI AND abs:reinforcement learning')
        max_results: papers to return (max 100)
        sort_by: 'relevance', 'submittedDate', 'updatedDate'
        sort_order: 'ascending', 'descending'

    Returns list of paper dicts with keys: id, title, authors, abstract, url,
    published_date, categories, comment.
    """
    import urllib.parse

    encoded = urllib.parse.quote(query)
    url = (
        f"{ARXIV_SEARCH}?search_query={encoded}"
        f"&start={start}&max_results={min(max_results, MAX_RESULTS)}"
        f"&sortBy={sort_by}&sortOrder={sort_order}"
    )

    for attempt in range(1, 4):
        time.sleep(RATE_LIMIT_DELAY)
        resp = requests.get(url, timeout=30)
        if resp.status_code == 503:
            retry_hdr = resp.headers.get("Retry-After", "30")
            try:
                wait = int(retry_hdr)
            except (ValueError, TypeError):
                wait = 30
            print(f"[arXiv] 503 — waiting {wait}s (attempt {attempt}/3)", file=sys.stderr)
            time.sleep(min(wait, 120))
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()  # will raise after exhausting retries

    root = ET.fromstring(resp.text)
    papers = []

    for entry in root.findall(_ns("entry")):
        id_elem = entry.find(_ns("id"))
        if id_elem is None or id_elem.text is None:
            continue
        # Detect arXiv in-band error entries
        if "error" in entry.tag.lower() or id_elem.text.strip().startswith("http://arxiv.org/api/errors"):
            continue
        paper_id_full = id_elem.text.strip()
        # Extract the arXiv ID from URL
        paper_id = paper_id_full.split("/")[-1] if paper_id_full else ""
        # Remove version suffix for canonical ID
        import re
        paper_id = re.sub(r"v\d+$", "", paper_id)

        title = ""
        title_elem = entry.find(_ns("title"))
        title_text = title_elem.text if title_elem is not None else None
        if title_text:
            title = title_text.strip().replace("\n", " ")

        abstract = ""
        abs_elem = entry.find(_ns("summary"))
        abs_text = abs_elem.text if abs_elem is not None else None
        if abs_text:
            abstract = abs_text.strip().replace("\n", " ")

        authors = []
        for author_elem in entry.findall(_ns("author")):
            name_elem = author_elem.find(_ns("name"))
            if name_elem is not None and name_elem.text:
                authors.append(name_elem.text.strip())

        published = ""
        pub_elem = entry.find(_ns("published"))
        if pub_elem is not None and pub_elem.text:
            published = pub_elem.text.strip()

        categories = []
        for cat_elem in entry.findall(_ns("category")):
            cat_term = cat_elem.get("term", "")
            if cat_term:
                categories.append(cat_term)

        papers.append({
            "id": paper_id,
            "source": "arxiv",
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "url": paper_id_full or f"https://arxiv.org/abs/{paper_id}",
            "published_date": published,
            "categories": categories,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "is_seed": False,
        })

    return papers


def search_by_keywords(
    keywords: list[str],
    categories: Optional[list[str]] = None,
    max_results: int = 20,
) -> list[dict]:
    """
    Convenience: build a query from keywords and optional category filters.

    Each keyword can be a simple term or a multi-word phrase.
    Multi-word phrases are automatically quoted for arXiv's API.

    Example:
        search_by_keywords(
            keywords=["reinforcement learning", "coding agent"],
            categories=["cs.AI", "cs.LG"],
            max_results=20,
        )
    """
    # Quote multi-word phrases
    quoted_kw = [
        f'"{kw}"' if " " in kw.strip() else kw
        for kw in keywords
    ]

    if categories:
        cat_part = "(" + "+OR+".join(f"cat:{c}" for c in categories) + ")"
        kw_part = "+AND+".join(f"abs:{kw}" for kw in quoted_kw)
        query = f"({cat_part})+AND+({kw_part})"
    else:
        query = "+AND+".join(f"all:{kw}" for kw in quoted_kw)

    return search(query, max_results=max_results)


def search_recent_by_category(
    category: str = "cs.AI", max_results: int = 20
) -> list[dict]:
    """Get most recent papers from a specific arXiv category."""
    return search(f"cat:{category}", max_results=max_results, sort_by="submittedDate")


def get_paper_metadata(arxiv_id: str) -> Optional[dict]:
    """Fetch metadata for a single arXiv paper by its ID."""
    results = search(
        f"id_list={arxiv_id}", max_results=1, sort_by="submittedDate"
    )
    return results[0] if results else None


if __name__ == "__main__":
    # Quick test
    papers = search_by_keywords(
        keywords=["reinforcement learning"],
        categories=["cs.AI", "cs.LG"],
        max_results=3,
    )
    print(f"Found {len(papers)} papers:")
    for p in papers:
        print(f"  - {p['id']}: {p['title'][:80]}...")
