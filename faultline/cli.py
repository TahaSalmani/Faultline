"""Command line entry point: index, search, eval."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evallib import evaluate, format_summary, load_cases, write_report
from .index import build_index
from .retrieval import search

DEFAULT_CORPUS = Path("corpus")
DEFAULT_DB = Path(".faultline/index.db")
DEFAULT_CASES = Path("evals")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="faultline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index = subparsers.add_parser("index", help="rebuild the retrieval index")
    index.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    index.add_argument("--db", type=Path, default=DEFAULT_DB)

    query = subparsers.add_parser("search", help="search the index")
    query.add_argument("text")
    query.add_argument("-k", type=int, default=8)
    query.add_argument("--db", type=Path, default=DEFAULT_DB)
    query.add_argument("--preview", type=int, default=160)

    run = subparsers.add_parser("eval", help="score retrieval against cases")
    run.add_argument("--split", default="dev", choices=["dev", "holdout"])
    run.add_argument("--k", type=int, default=5)
    run.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    run.add_argument("--db", type=Path, default=DEFAULT_DB)
    run.add_argument("--json", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "index":
        count = build_index(args.corpus, args.db)
        print(f"indexed {count} chunks into {args.db}")
        return 0

    if args.command == "search":
        hits = search(args.db, args.text, args.k)
        if not hits:
            print("no hits")
            return 0
        for hit in hits:
            first_line = hit.text.splitlines()[0][: args.preview]
            print(f"{hit.rank + 1:>2}  {hit.citation}  [{hit.status}]")
            print(f"    {first_line}")
        return 0

    if args.command == "eval":
        cases = load_cases(args.cases / args.split)
        report = evaluate(cases, args.db, args.k, args.split)
        print(format_summary(report))
        if args.json:
            write_report(report, args.json)
            print(f"report written to {args.json}")
        return 0

    return 2
