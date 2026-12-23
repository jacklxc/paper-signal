"""Semantic Scholar CLI tool.

Usage:
    python -m paper_signal.scholar search --query "reinforcement learning coding agent" [--max 10]
    python -m paper_signal.scholar citations --id <paperId> [--max 20]
    python -m paper_signal.scholar references --id <paperId> [--max 20]
    python -m paper_signal.scholar recommendations --id <paperId> [--max 20]

Output: JSON (always).
"""

import sys
import json
import argparse
from . import semantic_scholar


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Semantic Scholar paper search")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("search", help="Search papers by query")
    sp.add_argument("--query", required=True)
    sp.add_argument("--max", type=int, dest="limit", default=10)

    sp = sub.add_parser("citations", help="Get papers citing this paper")
    sp.add_argument("--id", required=True, dest="paper_id")
    sp.add_argument("--max", type=int, dest="limit", default=20)

    sp = sub.add_parser("references", help="Get papers cited by this paper")
    sp.add_argument("--id", required=True, dest="paper_id")
    sp.add_argument("--max", type=int, dest="limit", default=20)

    sp = sub.add_parser("recommendations", help="Get recommended papers")
    sp.add_argument("--id", required=True, dest="paper_id")
    sp.add_argument("--max", type=int, dest="limit", default=20)

    args = parser.parse_args()

    try:
        if args.command == "search":
            papers = semantic_scholar.search(args.query, args.limit)
            _print_json(papers)

        elif args.command == "citations":
            papers = semantic_scholar.get_citations(args.paper_id, args.limit)
            _print_json(papers)

        elif args.command == "references":
            papers = semantic_scholar.get_references(args.paper_id, args.limit)
            _print_json(papers)

        elif args.command == "recommendations":
            papers = semantic_scholar.get_recommendations(args.paper_id, args.limit)
            _print_json(papers)

    except Exception as e:
        _print_json({"error": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
