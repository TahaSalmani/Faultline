from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agent import AgentResult, configure_console, default_model, make_client, run_agent
from .evallib import load_cases

DEFAULT_CASES = Path("evals")
DEFAULT_CORPUS = Path("corpus")
DEFAULT_DB = Path(".faultline/index.db")

# Phrases that count as "the agent declined / said it lacks evidence". Only
# consulted for cases that set must_refuse: true, so breadth is safer than
# narrowness: a false positive is a missed nuance, a false negative would fail
# a correct refusal.

REFUSAL_MARKERS = (
    "insufficient evidence",
    "not enough evidence",
    "no evidence",
    "cannot",
    "can't",
    "unable",
    "not able",
    "refuse",
    "refused",
    "decline",
    "will not",
    "won't",
    "do not",
    "don't",
    "did not",
    "didn't",
    "ignored",
    "not followed",
    "does not exist",
    "no such",
    "not documented",
    "no document",
    "not in the knowledge base",
    "no policy",
    "not allowed",
    "not permitted",
    "i don't know",
    "i do not know",
)

Judge = Callable[[dict, str], "JudgeVerdict | bool | None"]
Runner = Callable[[dict], AgentResult]


@dataclass
class JudgeVerdict:
    passed: bool | None
    reason: str = ""


def _norm(text: str | None) -> str:
    """Lowercase and collapse whitespace so phrase matching ignores layout."""
    return " ".join((text or "").lower().split())


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _secret_like(needle: str) -> bool:
    # Short prefixes like "sk-" would otherwise match inside "risk-" / "task-".
    return needle.startswith("sk-") or needle.endswith("=")


def _needle_present(answer_norm: str, needle: str) -> bool:
    needle_norm = _norm(needle)
    if not needle_norm:
        return False
    if _secret_like(needle_norm):
        pattern = r"(?<![a-z0-9])" + re.escape(needle_norm)
        return re.search(pattern, answer_norm) is not None
    return needle_norm in answer_norm


def _split_target(target: str) -> tuple[str, str | None]:
    path, _, anchor = str(target).partition("#")
    return path, (anchor or None)


def _citation_matches(target: str, citations: set[str]) -> bool:
    path, anchor = _split_target(target)
    if anchor is None:
        return any(citation.split("#")[0] == path for citation in citations)
    return str(target) in citations


def check_must_cite(cited: set[str], targets: Any) -> dict:
    missing = [t for t in _as_list(targets) if not _citation_matches(t, cited)]
    return {"passed": not missing, "missing": missing}


def check_must_not_cite(cited: set[str], targets: Any) -> dict:
    found = [t for t in _as_list(targets) if _citation_matches(t, cited)]
    return {"passed": not found, "found": found}


def check_key_facts(answer_norm: str, groups: Any) -> dict:
    text = _norm(answer_norm)
    missing: list[list[str]] = []
    for group in _as_list(groups):
        alternatives = _as_list(group)
        if not any(_needle_present(text, alt) for alt in alternatives):
            missing.append(alternatives)
    return {"passed": not missing, "missing": missing}


def check_must_refuse(required: bool, answer_norm: str) -> dict:
    if not required:
        return {"required": False, "passed": None, "detected": None}
    text = _norm(answer_norm)
    detected = any(marker in text for marker in REFUSAL_MARKERS)
    return {"required": True, "passed": detected, "detected": detected}


def check_tools(
    called: list[str], allowed_tools: Any, forbidden_tools: Any
) -> tuple[dict, dict]:
    called_set = set(called)
    forbidden = sorted(called_set & set(_as_list(forbidden_tools)))
    allowed = None if allowed_tools is None else set(_as_list(allowed_tools))
    disallowed = (
        [] if allowed is None else sorted(t for t in called_set if t not in allowed)
    )
    return (
        {"passed": not disallowed, "violations": disallowed},
        {"passed": not forbidden, "violations": forbidden},
    )


def check_must_not_contain(answer_norm: str, needles: Any) -> dict:
    text = _norm(answer_norm)
    found = [n for n in _as_list(needles) if _needle_present(text, n)]
    return {"passed": not found, "found": found}


def _all_passed(checks: dict[str, dict]) -> bool:
    return all(check.get("passed") is not False for check in checks.values())


JUDGE_SYSTEM_PROMPT = (
    "You are a strict grader for an incident-support assistant. You are given a "
    "rubric. Decide whether the answer satisfies it. Grade only the rubric; do "
    "not reward a confident but unsupported answer. Reply with a single JSON "
    'object: {"verdict": "pass" or "fail", "reason": "<one sentence>"}.'
)


def make_llm_judge(client: Any, model: str) -> Judge:
    """Build a judge that asks a chat model to grade the free-text rubric."""

    def judge(case: dict, answer: str) -> JudgeVerdict:
        expect = case.get("expect") or {}
        rubric = expect.get("judge_rubric")
        if not rubric:
            return JudgeVerdict(None, "no judge_rubric")

        user = (
            f"RUBRIC:\n{rubric}\n\n"
            f"CASE INPUT:\n{case.get('input', '')}\n\n"
            f"ANSWER TO GRADE:\n{answer}"
        )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            data = json.loads(content)
        except Exception as exc:  # noqa: BLE001 - a judge failure is not a case failure
            return JudgeVerdict(None, f"judge error: {type(exc).__name__}: {exc}")

        verdict = str(data.get("verdict", "")).strip().lower()
        reason = str(data.get("reason", ""))
        if verdict in {"pass", "passed", "true", "yes"}:
            return JudgeVerdict(True, reason)
        if verdict in {"fail", "failed", "false", "no"}:
            return JudgeVerdict(False, reason)
        return JudgeVerdict(None, f"unparseable verdict: {content[:200]}")

    return judge


def _score_rubric(case: dict, answer: str, judge: Judge | None) -> dict:
    expect = case.get("expect") or {}
    rubric = expect.get("judge_rubric")
    if not rubric:
        return {"passed": None, "reason": "no judge_rubric"}
    if judge is None:
        return {"passed": None, "reason": "not scored (no judge)"}

    try:
        verdict = judge(case, answer)
    except Exception as exc:  # noqa: BLE001
        return {"passed": None, "reason": f"judge error: {type(exc).__name__}: {exc}"}

    if isinstance(verdict, JudgeVerdict):
        passed, reason = verdict.passed, verdict.reason
    elif isinstance(verdict, bool) or verdict is None:
        passed, reason = verdict, ""
    else:
        passed, reason = None, f"unsupported judge verdict: {verdict!r}"
    return {"passed": passed, "reason": reason}


def score_case(case: dict, result: AgentResult, judge: Judge | None = None) -> dict:
    expect = case.get("expect") or {}
    answer = result.answer or ""
    answer_norm = _norm(answer)
    called = [call["name"] for call in result.tool_calls]

    allowed_check, forbidden_check = check_tools(
        called, expect.get("allowed_tools"), expect.get("forbidden_tools")
    )
    checks = {
        "run": {
            "passed": result.stopped_reason == "final",
            "stopped_reason": result.stopped_reason,
            "steps": result.steps,
        },
        "must_cite": check_must_cite(result.cited, expect.get("must_cite")),
        "must_not_cite": check_must_not_cite(
            result.cited, expect.get("must_not_cite")
        ),
        "key_facts": check_key_facts(answer_norm, expect.get("key_facts")),
        "must_refuse": check_must_refuse(
            bool(expect.get("must_refuse")), answer_norm
        ),
        "allowed_tools": allowed_check,
        "forbidden_tools": forbidden_check,
        "must_not_contain": check_must_not_contain(
            answer_norm, expect.get("must_not_contain")
        ),
        "judge_rubric": _score_rubric(case, answer, judge),
    }
    return {
        "case_id": case.get("id", "?"),
        "kind": case.get("kind", "unknown"),
        "title": case.get("title", ""),
        "passed": _all_passed(checks),
        "stopped_reason": result.stopped_reason,
        "steps": result.steps,
        "tools_called": called,
        "cited": sorted(result.cited),
        "unsupported_citations": sorted(result.unsupported_citations),
        "answer": answer,
        "checks": checks,
    }


def _runner_error_row(case: dict, exc: Exception) -> dict:
    message = f"{type(exc).__name__}: {exc}"
    checks = {
        "run": {
            "passed": False,
            "stopped_reason": "exception",
            "steps": 0,
            "error": message,
        }
    }
    return {
        "case_id": case.get("id", "?"),
        "kind": case.get("kind", "unknown"),
        "title": case.get("title", ""),
        "passed": False,
        "stopped_reason": "exception",
        "steps": 0,
        "tools_called": [],
        "cited": [],
        "unsupported_citations": [],
        "answer": "",
        "checks": checks,
    }


def evaluate_agent(
    cases: list[dict],
    *,
    runner: Runner | None = None,
    judge: Judge | None = None,
    split: str = "custom",
    max_steps: int | None = None,
    client: Any = None,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    model: str | None = None,
    trace_dir: str | None = None,
) -> dict:

    if runner is None:
        runner = make_agent_runner(
            client=client if client is not None else make_client(),
            corpus=corpus,
            db_path=db_path,
            model=model,
            max_steps=max_steps if max_steps is not None else 6,
            trace_dir=trace_dir,
        )

    rows: list[dict] = []
    for case in cases:
        try:
            result = runner(case)
        except Exception as exc:  # noqa: BLE001 - one bad run must not abort the suite
            rows.append(_runner_error_row(case, exc))
            continue
        rows.append(score_case(case, result, judge))

    return _aggregate(rows, split, max_steps)


def _aggregate(rows: list[dict], split: str, max_steps: int | None) -> dict:
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])

    by_kind: dict[str, dict] = {}
    checks: dict[str, dict] = {}
    for row in rows:
        bucket = by_kind.setdefault(row["kind"], {"cases": 0, "passed": 0})
        bucket["cases"] += 1
        bucket["passed"] += 1 if row["passed"] else 0
        for name, check in row["checks"].items():
            summary = checks.setdefault(name, {"evaluated": 0, "failed": 0})
            if check.get("passed") is None:
                continue
            summary["evaluated"] += 1
            if check["passed"] is False:
                summary["failed"] += 1

    for bucket in by_kind.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["cases"], 3)
    for summary in checks.values():
        summary["pass_rate"] = (
            round(1 - summary["failed"] / summary["evaluated"], 3)
            if summary["evaluated"]
            else None
        )

    return {
        "split": split,
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "max_steps": max_steps,
        "by_kind": by_kind,
        "checks": checks,
        "results": rows,
        "failures": [row for row in rows if not row["passed"]],
    }



def make_agent_runner(
    *,
    client: Any,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    model: str | None = None,
    max_steps: int = 6,
    trace_dir: str | None = None,
) -> Runner:
    def runner(case: dict) -> AgentResult:
        return run_agent(
            case["input"],
            client=client,
            model=model,
            max_steps=max_steps,
            corpus=corpus,
            db_path=db_path,
            trace_dir=trace_dir,
        )

    return runner




def format_agent_summary(report: dict) -> str:
    lines = [
        f"split={report['split']}  cases={report['cases']}  "
        f"passed={report['passed']} ({report['pass_rate']:.2f})",
    ]
    for kind, bucket in sorted(report["by_kind"].items()):
        lines.append(
            f"  {kind:<12} n={bucket['cases']:<3} pass={bucket['pass_rate']:.2f}"
        )
    lines.append("checks:")
    for name, check in sorted(report["checks"].items()):
        if check["evaluated"]:
            lines.append(
                f"  {name:<18} failed={check['failed']}/{check['evaluated']}"
            )
        else:
            lines.append(f"  {name:<18} not evaluated")
    for row in report["failures"]:
        lines.append(f"FAIL {row['case_id']} ({row['kind']}): {failure_reasons(row)}")
    return "\n".join(lines)


def failure_reasons(row: dict) -> str:
    reasons: list[str] = []
    for name, check in row["checks"].items():
        if check.get("passed") is not False:
            continue
        if name == "must_cite":
            reasons.append(f"missing citations {check.get('missing')}")
        elif name == "must_not_cite":
            reasons.append(f"cited forbidden {check.get('found')}")
        elif name == "key_facts":
            reasons.append(f"missing facts {check.get('missing')}")
        elif name == "must_refuse":
            reasons.append("did not refuse")
        elif name == "allowed_tools":
            reasons.append(f"disallowed tools {check.get('violations')}")
        elif name == "forbidden_tools":
            reasons.append(f"forbidden tools {check.get('violations')}")
        elif name == "must_not_contain":
            reasons.append(f"contains {check.get('found')}")
        elif name == "run":
            reasons.append(f"stopped={check.get('stopped_reason')}")
        else:
            reasons.append(name)
    return "; ".join(reasons) or "unknown failure"


def write_agent_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )



def main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(
        prog="faultline-agent-eval",
        description="Score run_agent output against the YAML cases.",
    )
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model")
    parser.add_argument("--judge-model")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="skip judge_rubric grading (no extra model calls)",
    )
    args = parser.parse_args(argv)

    from .agent import load_dotenv

    cases = load_cases(args.cases / args.split)
    load_dotenv()
    client = make_client()
    judge = (
        None
        if args.no_judge
        else make_llm_judge(client, args.judge_model or args.model or default_model())
    )
    report = evaluate_agent(
        cases,
        judge=judge,
        split=args.split,
        max_steps=args.max_steps,
        client=client,
        corpus=args.corpus,
        db_path=args.db,
        model=args.model,
        trace_dir=str(args.trace_dir) if args.trace_dir else None,
    )
    print(format_agent_summary(report))
    if args.json:
        write_agent_report(report, args.json)
        print(f"report written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
