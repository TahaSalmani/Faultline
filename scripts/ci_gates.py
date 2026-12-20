"""Offline CI gates for retrieval quality and agent replay stability.

This module never calls an LLM or a network API. It only reads the local
corpus index, dev cases, and previously recorded JSON reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow direct invocation as `python scripts/ci_gates.py ...` from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from faultline.evallib import evaluate, load_cases

DEFAULT_CASES = Path("evals")
DEFAULT_DB = Path(".faultline/index.db")
DEFAULT_RECORDED = Path("fixtures/replay/agent-dev-v1.json")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rate(container: dict[str, Any], key: str) -> float:
    value = container.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"missing numeric {key!r}")
    return float(value)


def retrieval_gate(
    *,
    db_path: Path,
    cases_dir: Path,
    split: str,
    k: int,
    min_recall: float,
) -> bool:
    cases = load_cases(cases_dir / split)
    report = evaluate(cases, db_path, k, split)
    recall = _rate(report, "recall@k")
    passed = recall >= min_recall
    status = "PASS" if passed else "FAIL"
    print(
        f"retrieval {split} recall@{k}={recall:.3f} "
        f"threshold={min_recall:.3f} {status}"
    )
    if not passed:
        for miss in report.get("misses", []):
            print(f"  miss: {miss['case_id']} top={miss['top'][:3]}")
    return passed


def replay_gate(*, actual_path: Path, recorded_path: Path) -> bool:
    recorded = _load_json(recorded_path)
    actual = _load_json(actual_path)

    expected_pass = _rate(recorded, "pass_rate")
    expected_citation = _rate(recorded.get("citation_validity") or {}, "rate")
    actual_pass = _rate(actual, "pass_rate")
    actual_citation = _rate(actual.get("citation_validity") or {}, "rate")

    pass_ok = actual_pass >= expected_pass
    citation_ok = actual_citation >= expected_citation
    status = "PASS" if pass_ok and citation_ok else "FAIL"
    print(
        f"replay pass_rate={actual_pass:.3f} threshold={expected_pass:.3f} "
        f"{'ok' if pass_ok else 'FAIL'}"
    )
    print(
        f"replay citation_validity={actual_citation:.3f} "
        f"threshold={expected_citation:.3f} {'ok' if citation_ok else 'FAIL'}"
    )
    print(f"replay gate {status}")
    return pass_ok and citation_ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    retrieval = sub.add_parser("retrieval", help="gate dev retrieval recall@k")
    retrieval.add_argument("--db", type=Path, default=DEFAULT_DB)
    retrieval.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    retrieval.add_argument("--split", default="dev")
    retrieval.add_argument("--k", type=int, default=5)
    retrieval.add_argument("--min-recall", type=float, default=0.82)

    replay = sub.add_parser("replay", help="gate offline agent replay metrics")
    replay.add_argument("--actual", type=Path, required=True)
    replay.add_argument("--recorded", type=Path, default=DEFAULT_RECORDED)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "retrieval":
        passed = retrieval_gate(
            db_path=args.db,
            cases_dir=args.cases,
            split=args.split,
            k=args.k,
            min_recall=args.min_recall,
        )
    elif args.command == "replay":
        passed = replay_gate(actual_path=args.actual, recorded_path=args.recorded)
    else:  # pragma: no cover - argparse enforces choices
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
