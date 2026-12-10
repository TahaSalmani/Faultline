from __future__ import annotations

import json
from pathlib import Path

import yaml

from .retrieval import search


def load_cases(split_dir: Path) -> list[dict]:
    cases: list[dict] = []
    for path in sorted(split_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("id"):
            cases.append(data)
    return cases


def _split_target(target: str) -> tuple[str, str | None]:
    path, _, anchor = target.partition("#")
    return path, (anchor or None)


def evaluate(cases: list[dict], db_path: Path, k: int, split: str) -> dict:
    rows: list[dict] = []
    for case in cases:
        expect = case.get("expect") or {}
        required = expect.get("must_cite") or []
        forbidden = expect.get("must_not_cite") or []

        hits = search(db_path, case["input"], k)
        ranks: dict[str, int] = {}
        for position, hit in enumerate(hits):
            ranks.setdefault(hit.path, position)

        required_paths = {_split_target(target)[0] for target in required}
        matching_ranks = [
            rank for path, rank in ranks.items() if path in required_paths
        ]
        first_rank = min(matching_ranks) if matching_ranks else None

        anchor_targets = [
            pair for pair in map(_split_target, required) if pair[1] is not None
        ]
        anchor_hit = any(
            hit.path == path and hit.anchor == anchor
            for path, anchor in anchor_targets
            for hit in hits
        )

        distractors = [
            target
            for target in forbidden
            if _split_target(target)[0] in ranks
        ]

        rows.append(
            {
                "case_id": case["id"],
                "kind": case.get("kind", "unknown"),
                "evidence": bool(required),
                "first_rank": first_rank,
                "anchor_hit": anchor_hit if anchor_targets else None,
                "has_anchor_expectation": bool(anchor_targets),
                "matches_forbidden": distractors,
                "top": [hit.citation for hit in hits],
            }
        )

    evidence_rows = [row for row in rows if row["evidence"]]
    total = len(evidence_rows)

    def recall(limit: int) -> float:
        if not total:
            return 0.0
        found = sum(
            1 for row in evidence_rows
            if row["first_rank"] is not None and row["first_rank"] < limit
        )
        return found / total

    anchor_rows = [row for row in evidence_rows if row["has_anchor_expectation"]]
    anchor_rate = (
        sum(1 for row in anchor_rows if row["anchor_hit"]) / len(anchor_rows)
        if anchor_rows else None
    )

    by_kind: dict[str, dict] = {}
    for row in evidence_rows:
        bucket = by_kind.setdefault(
            row["kind"], {"cases": 0, "recall@1": 0, "recall@k": 0}
        )
        bucket["cases"] += 1
        if row["first_rank"] is not None and row["first_rank"] < 1:
            bucket["recall@1"] += 1
        if row["first_rank"] is not None:
            bucket["recall@k"] += 1
    for bucket in by_kind.values():
        bucket["recall@1"] = round(bucket["recall@1"] / bucket["cases"], 3)
        bucket["recall@k"] = round(bucket["recall@k"] / bucket["cases"], 3)

    return {
        "split": split,
        "k": k,
        "cases": len(rows),
        "evidence_cases": total,
        "recall@1": round(recall(1), 3),
        "recall@3": round(recall(3), 3),
        "recall@k": round(recall(k), 3),
        "anchor_hit_rate": round(anchor_rate, 3) if anchor_rate is not None else None,
        "cases_with_forbidden_hit": sum(
            1 for row in rows if row["matches_forbidden"]
        ),
        "by_kind": by_kind,
        "results": rows,
        "misses": [
            row for row in evidence_rows if row["first_rank"] is None
        ],
    }


def format_summary(report: dict) -> str:
    lines = [
        f"split={report['split']}  k={report['k']}  "
        f"cases={report['cases']}  evidence={report['evidence_cases']}",
        f"path recall: @1 {report['recall@1']:.2f}  "
        f"@3 {report['recall@3']:.2f}  @k {report['recall@k']:.2f}",
    ]
    if report["anchor_hit_rate"] is not None:
        lines.append(f"anchor hit rate: {report['anchor_hit_rate']:.2f}")
    lines.append(f"cases with a forbidden doc in top {report['k']}: "
                 f"{report['cases_with_forbidden_hit']}")
    for kind, bucket in sorted(report["by_kind"].items()):
        lines.append(
            f"  {kind:<12} n={bucket['cases']:<3} "
            f"@1 {bucket['recall@1']:.2f}  @k {bucket['recall@k']:.2f}"
        )
    for miss in report["misses"]:
        lines.append(f"miss: {miss['case_id']}  top={miss['top'][:3]}")
    return "\n".join(lines)


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
