"""arXiv search CLI tool.

Usage:
    python -m paper_signal.arxiv search --keywords "rl" "code agent" [--categories cs.AI cs.LG] [--max 10]
    python -m paper_signal.arxiv get --id 2607.12345

Output: JSON (always).
"""

import sys
import json
import argparse
from . import arxiv_search


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="arXiv paper search")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("search", help="Search arXiv by keywords")
    sp.add_argument("--keywords", nargs="+", required=True)
    sp.add_argument("--categories", nargs="*", default=None)
    sp.add_argument("--max", type=int, dest="max_results", default=20)

    sp = sub.add_parser("get", help="Get paper metadata by arXiv ID")
    sp.add_argument("--id", required=True, dest="paper_id")

    args = parser.parse_args()

    try:
        if args.command == "search":
            papers = arxiv_search.search_by_keywords(
                keywords=args.keywords,
                categories=args.categories,
                max_results=args.max_results,
            )
            _print_json(papers)

        elif args.command == "get":
            paper = arxiv_search.get_paper_metadata(args.paper_id)
            _print_json(paper)

    except Exception as e:
        _print_json({"error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
