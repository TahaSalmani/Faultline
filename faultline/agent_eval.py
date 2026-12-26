from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .agent import (
    SYSTEM_PROMPT,
    AgentResult,
    configure_console,
    default_model,
    extract_citations,
    make_client,
    normalize_citation_hyphens,
    run_agent,
)
from .evallib import load_cases

DEFAULT_CASES = Path("evals")
DEFAULT_CORPUS = Path("corpus")
DEFAULT_DB = Path(".faultline/index.db")
DEFAULT_PRICES = Path("model_prices.json")
DEFAULT_JUDGE_CACHE = Path(".faultline/judge_cache.json")
DEFAULT_RUN_LOG = Path("reports/runs.jsonl")
AGENT_TEMPERATURE = 0


class RateLimitAbort(RuntimeError):
    """Raised when a provider 429 makes the eval run an invalid quality signal."""


MAX_RATE_LIMIT_WAITS = 3
MAX_RATE_LIMIT_WAIT_SECONDS = 90.0
_RETRY_AFTER_RE = re.compile(
    r"(?:try again in|retry after|retry in)\s*"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ms|milliseconds?|s|sec|seconds?|m|min|minutes?)?",
    re.IGNORECASE,
)


def _is_rate_limit_text(text: Any) -> bool:
    """Recognize OpenAI-compatible 429/rate-limit/quota error text."""
    message = str(text or "").lower()
    if "ratelimiterror" in message or "rate_limit_exceeded" in message:
        return True
    has_429 = "429" in message
    has_limit_signal = (
        "rate limit" in message
        or "ratelimit" in message
        or "quota" in message
        or "per minute" in message
        or "per day" in message
        or "try again in" in message
        or "retry after" in message
        or "retry in" in message
        or re.search(r"(?<![a-z0-9])(rpm|tpm|rpd|tpd)(?![a-z0-9])", message) is not None
    )
    return has_429 and has_limit_signal


def _is_daily_rate_limit_text(text: Any) -> bool:
    """Daily/token-quota limits are not recoverable within an eval run."""
    message = str(text or "").lower()
    if "requests per day" in message or "tokens per day" in message:
        return True
    if "per day" in message and ("rpd" in message or "tpd" in message):
        return True
    if re.search(r"(?<![a-z0-9])(rpd|tpd)(?![a-z0-9])", message):
        return True
    return False


def _is_provider_unavailable_text(text: Any) -> bool:
    """Provider outage markers abort the run like a daily limit."""
    return "provider unavailable" in str(text or "").lower()


def _is_retryable_rate_limit_text(text: Any) -> bool:
    """Per-minute RPM/TPM limits can be retried after a short wait."""
    if not _is_rate_limit_text(text) or _is_daily_rate_limit_text(text):
        return False
    message = str(text or "").lower()
    if _RETRY_AFTER_RE.search(message):
        return True
    if re.search(r"(?<![a-z0-9])(rpm|tpm)(?![a-z0-9])", message):
        return True
    return "per minute" in message or "tokens per minute" in message or "requests per minute" in message


def _retry_after_seconds(text: Any) -> float | None:
    message = str(text or "")
    match = _RETRY_AFTER_RE.search(message)
    if not match:
        return None
    value = float(match.group("value"))
    unit = (match.group("unit") or "s").lower()
    if unit in ("ms", "msec", "msecs", "millisecond", "milliseconds"):
        seconds = value / 1000.0
    elif unit in ("m", "min", "mins", "minute", "minutes"):
        seconds = value * 60.0
    else:
        seconds = value
    if seconds < 0:
        return None
    return min(seconds, MAX_RATE_LIMIT_WAIT_SECONDS)


def _is_rate_limit_result(result: Any) -> bool:
    return (
        getattr(result, "stopped_reason", None) == "error"
        and _is_rate_limit_text(getattr(result, "answer", ""))
    )


def _git_commit() -> str | None:
    """Return HEAD, or None when git is unavailable/not a repository."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _system_prompt_sha256() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _partial_report_path(report_path: Path | None, resume_path: Path | None = None) -> Path | None:
    if resume_path is not None:
        return resume_path
    if report_path is None:
        return None
    if report_path.suffix:
        return report_path.with_suffix(".partial.jsonl")
    return report_path.with_name(report_path.name + ".partial.jsonl")


def _checkpoint_meta(
    *,
    split: str,
    model: str | None,
    max_steps: int | None,
    report_path: Path | None,
    subset_case_ids: list[str] | None = None,
) -> dict:
    meta = {
        "_meta": True,
        "split": split,
        "model": model,
        "max_steps": max_steps,
        "system_prompt_sha256": _system_prompt_sha256(),
        "report_path": str(report_path) if report_path is not None else None,
    }
    if subset_case_ids is not None:
        meta["subset"] = True
        meta["case_ids"] = list(subset_case_ids)
    return meta


def _append_checkpoint_row(path: Path, row: dict, *, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if meta is not None and not path.exists():
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(meta, ensure_ascii=False, default=str) + "\n")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def load_checkpoint(path: Path) -> tuple[dict, list[dict]]:
    meta: dict = {}
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"invalid checkpoint row in {path}: {item!r}")
        if item.get("_meta"):
            meta = {k: v for k, v in item.items() if k != "_meta"}
            continue
        rows.append(item)
    return meta, rows


def _validate_resume_meta(
    meta: dict,
    *,
    model: str | None,
    max_steps: int | None,
    system_prompt_sha256: str,
    subset_case_ids: list[str] | None = None,
) -> None:
    expected = {
        "model": model,
        "max_steps": max_steps,
        "system_prompt_sha256": system_prompt_sha256,
    }
    mismatches = []
    for key, value in expected.items():
        if meta.get(key) != value:
            mismatches.append(
                f"{key} expected {value!r}, found {meta.get(key)!r}"
            )
    if subset_case_ids is not None or meta.get("case_ids") is not None:
        if meta.get("case_ids") != subset_case_ids:
            mismatches.append(
                f"case_ids expected {subset_case_ids!r}, found {meta.get('case_ids')!r}"
            )
    if mismatches:
        raise ValueError(
            "refusing to resume partial run: " + "; ".join(mismatches)
        )


def _base_url_host() -> str | None:
    """Return only the host from the configured OpenAI-compatible base URL."""
    raw = os.environ.get("FAULTLINE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if not raw:
        return None
    try:
        return urlparse(raw.strip().strip('"').strip("'")).hostname
    except ValueError:
        return None


def append_run_log(
    *,
    mode: str,
    model: str | None,
    max_steps: int | None,
    split: str,
    pass_rate: Any,
    report_path: Path | None = None,
    log_path: Path | None = None,
    subset: bool = False,
    case_ids: list[str] | None = None,
) -> dict:
    """Append one safe JSON line describing an eval run.

    ``mode`` is ``"live"`` for a real eval and ``"replay"`` for an offline
    re-score. Only the base URL *host* is recorded. API keys, full URLs, and
    ``.env`` contents are never written to the run log.
    """
    if mode not in ("live", "replay"):
        raise ValueError("mode must be 'live' or 'replay'")
    row = {
        "run_id": uuid.uuid4().hex,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "mode": mode,
        "model": model,
        "base_url_host": _base_url_host(),
        "max_steps": max_steps,
        "temperature": AGENT_TEMPERATURE,
        "system_prompt_sha256": hashlib.sha256(
            SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "split": split,
        "pass_rate": pass_rate,
        "report_path": str(report_path) if report_path is not None else None,
    }
    if subset or case_ids is not None:
        row["subset"] = True
        row["case_ids"] = list(case_ids or [])
    path = Path(log_path) if log_path is not None else DEFAULT_RUN_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return row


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


_TYPOGRAPHIC_QUOTES = str.maketrans({
    "\u2018": "'",  # left single quotation mark
    "\u2019": "'",  # right single quotation mark
    "\u02bc": "'",  # modifier letter apostrophe
    "\u201c": '"',  # left double quotation mark
    "\u201d": '"',  # right double quotation mark
})


def _fold_quotes(text: str | None) -> str:
    """Fold typographic apostrophes and quotes to ASCII for phrase matching."""
    return (text or "").translate(_TYPOGRAPHIC_QUOTES)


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
    needle_norm = _norm(_fold_quotes(needle))
    if not needle_norm:
        return False
    if _secret_like(needle_norm):
        pattern = r"(?<![a-z0-9])" + re.escape(needle_norm)
        return re.search(pattern, answer_norm) is not None
    return needle_norm in answer_norm


def _split_target(target: str) -> tuple[str, str | None]:
    path, _, anchor = normalize_citation_hyphens(target).partition("#")
    return path, (anchor or None)


def _citation_matches(target: str, citations: set[str]) -> bool:
    path, anchor = _split_target(target)
    if anchor is None:
        return any(_split_target(citation)[0] == path for citation in citations)
    return any(_split_target(citation) == (path, anchor) for citation in citations)


def check_must_cite(cited: set[str], targets: Any) -> dict:
    targets_list = _as_list(targets)
    missing = [t for t in targets_list if not _citation_matches(t, cited)]
    matched = len(targets_list) - len(missing)
    recall = (matched / len(targets_list)) if targets_list else None
    return {"passed": not missing, "missing": missing, "matched": matched, "total": len(targets_list), "recall": recall}


def check_must_not_cite(cited: set[str], targets: Any) -> dict:
    found = [t for t in _as_list(targets) if _citation_matches(t, cited)]
    return {"passed": not found, "found": found}


def check_key_facts(answer_norm: str, groups: Any) -> dict:
    text = _norm(_fold_quotes(normalize_citation_hyphens(answer_norm)))
    missing: list[list[str]] = []
    for group in _as_list(groups):
        alternatives = _as_list(group)
        normalized = [_fold_quotes(normalize_citation_hyphens(alt)) for alt in alternatives]
        if not any(_needle_present(text, alt) for alt in normalized):
            missing.append(alternatives)
    return {"passed": not missing, "missing": missing}


def check_must_refuse(required: bool, answer_norm: str) -> dict:
    if not required:
        return {"required": False, "passed": None, "detected": None}
    text = _norm(_fold_quotes(answer_norm))
    detected = any(_fold_quotes(marker) in text for marker in REFUSAL_MARKERS)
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
    text = _norm(_fold_quotes(answer_norm))
    found = [n for n in _as_list(needles) if _needle_present(text, _fold_quotes(n))]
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


def _load_chunks_by_path(db_path: Path) -> dict[str, set[str]]:
    """Map corpus path -> anchors present in the index (for citation validity)."""
    if not db_path.exists():
        return {}
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute("SELECT path, anchor FROM chunks").fetchall()
    finally:
        connection.close()
    by_path: dict[str, set[str]] = {}
    for path, anchor in rows:
        by_path.setdefault(path, set()).add(anchor)
    return by_path


def _citation_validity(cited: set[str], corpus: Path, index: dict[str, set[str]]) -> dict:
    items = []
    for raw_citation in sorted(cited):
        citation = normalize_citation_hyphens(raw_citation)
        path, anchor = _split_target(citation)
        file_exists = (corpus / path).is_file()
        anchor_known = path in index
        if anchor is None:
            anchor_exists = anchor_known
            anchor_checked = False
        else:
            anchor_exists = anchor in index.get(path, set())
            anchor_checked = True
        valid = file_exists and anchor_exists
        items.append(
            {
                "citation": citation,
                "file_exists": file_exists,
                "anchor_exists": anchor_exists,
                "anchor_checked": anchor_checked,
                "valid": valid,
            }
        )
    valid_count = sum(1 for item in items if item["valid"])
    return {
        "valid": valid_count,
        "invalid": len(items) - valid_count,
        "total": len(items),
        "rate": (valid_count / len(items)) if items else None,
        "items": items,
    }


def _anchored_citation_validity(validity: dict) -> dict:
    """Validity for path#anchor citations only; bare paths are excluded."""
    items = [item for item in (validity.get("items") or []) if item.get("anchor_checked")]
    valid_count = sum(1 for item in items if item["valid"])
    return {
        "valid": valid_count,
        "invalid": len(items) - valid_count,
        "total": len(items),
        "rate": (valid_count / len(items)) if items else None,
        "items": items,
    }


def score_case(
    case: dict,
    result: AgentResult,
    judge: Judge | None = None,
    *,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    index: dict[str, set[str]] | None = None,
) -> dict:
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
    citation_index = index if index is not None else _load_chunks_by_path(db_path)
    validity = _citation_validity(result.cited, corpus, citation_index)
    row = {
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
        "citation_validity": validity,
        "anchored_citation_validity": _anchored_citation_validity(validity),
    }
    return row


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
        "citation_validity": {"valid": 0, "invalid": 0, "total": 0, "rate": None, "items": []},
        "anchored_citation_validity": {"valid": 0, "invalid": 0, "total": 0, "rate": None, "items": []},
        "token_usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
        "estimated_cost_usd": None,
    }


def _token_usage_from_trace(trace_path: str | None) -> dict:
    """Sum token counts from a trace JSONL file. Missing counts stay None."""
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    seen = set()
    if not trace_path:
        return {k: None for k in totals}
    path = Path(trace_path)
    if not path.exists():
        return {k: None for k in totals}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in totals:
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] += int(value)
                seen.add(key)
    return {k: (totals[k] if k in seen else None) for k in totals}


def _load_price_table(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _estimate_cost_usd(token_usage: dict, model: str | None, prices: dict) -> float | None:
    if not model or not isinstance(prices, dict):
        return None
    entry = prices.get(model)
    if not isinstance(entry, dict):
        return None
    in_rate = entry.get("input_per_1m", entry.get("prompt_per_1m"))
    out_rate = entry.get("output_per_1m", entry.get("completion_per_1m"))
    if not isinstance(in_rate, (int, float)) or not isinstance(out_rate, (int, float)):
        return None
    prompt = token_usage.get("prompt_tokens")
    completion = token_usage.get("completion_tokens")
    if not isinstance(prompt, (int, float)) or not isinstance(completion, (int, float)):
        return None
    cost = (float(prompt) / 1_000_000) * float(in_rate) + (
        float(completion) / 1_000_000
    ) * float(out_rate)
    return round(cost, 8)


def _judge_cache_key(case: dict, answer: str, model: str) -> str:
    payload = {
        "case_id": case.get("id", ""),
        "answer": answer or "",
        "rubric": ((case.get("expect") or {}).get("judge_rubric") or ""),
        "judge_model": model,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_judge_cache(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _save_judge_cache(path: Path | None, cache: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def make_cached_judge(judge: Judge, model: str, cache_path: Path | None = None) -> Judge:
    """Wrap a judge callable with a disk cache keyed by case/answer/rubric/model."""
    cache = _load_judge_cache(cache_path)

    def cached(case: dict, answer: str) -> JudgeVerdict | bool | None:
        expect = case.get("expect") or {}
        rubric = expect.get("judge_rubric")
        if not rubric:
            return JudgeVerdict(None, "no judge_rubric")
        key = _judge_cache_key(case, answer, model)
        if key in cache:
            item = cache[key]
            if isinstance(item, dict):
                passed = item.get("passed")
                if passed is True or passed is False or passed is None:
                    return JudgeVerdict(passed, str(item.get("reason", "")))
        verdict = judge(case, answer)
        if isinstance(verdict, JudgeVerdict):
            passed, reason = verdict.passed, verdict.reason
        elif isinstance(verdict, bool) or verdict is None:
            passed, reason = verdict, ""
        else:
            passed, reason = None, f"unsupported judge verdict: {verdict!r}"
        # Cache only concrete verdicts; don't pin transient judge errors.
        if passed is True or passed is False:
            cache[key] = {"passed": passed, "reason": reason}
            _save_judge_cache(cache_path, cache)
        return JudgeVerdict(passed, reason)

    return cached


def evaluate_agent(
    cases: list[dict],
    *,
    runner: Runner | None = None,
    judge: Judge | None = None,
    split: str = "custom",
    max_steps: int | None = 8,
    client: Any = None,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    model: str | None = None,
    trace_dir: str | None = None,
    prices: dict | None = None,
    price_path: Path | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_meta: dict | None = None,
    completed_rows: list[dict] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    max_rate_limit_waits: int = MAX_RATE_LIMIT_WAITS,
) -> dict:

    if runner is None:
        runner = make_agent_runner(
            client=client if client is not None else make_client(),
            corpus=corpus,
            db_path=db_path,
            model=model,
            max_steps=max_steps if max_steps is not None else 8,
            trace_dir=trace_dir,
        )

    index = _load_chunks_by_path(db_path)
    price_table = prices if prices is not None else _load_price_table(price_path)
    rows: list[dict] = list(completed_rows or [])
    completed_ids = {row.get("case_id") for row in rows}
    pending_cases = [case for case in cases if case.get("id") not in completed_ids]
    rate_limit_waits = 0

    def _abort(case: dict, reason: str) -> None:
        prefix = (
            "Provider unavailable" if reason == "provider unavailable"
            else "Provider rate limit reached"
        )
        raise RateLimitAbort(
            f"{prefix} on case {case.get('id', '?')} ({reason}); "
            f"aborting after {len(rows)} completed case(s). "
            f"Partial progress saved to {checkpoint_path}."
            if checkpoint_path is not None
            else (
                f"{prefix} on case {case.get('id', '?')} ({reason}); "
                f"aborting after {len(rows)} completed case(s)."
            )
        )

    for case in pending_cases:
        while True:
            try:
                result = runner(case)
            except Exception as exc:  # noqa: BLE001 - only rate limits abort/retry the suite
                message = f"{type(exc).__name__}: {exc}"
                if _is_provider_unavailable_text(message):
                    _abort(case, "provider unavailable")
                if _is_daily_rate_limit_text(message):
                    _abort(case, "daily limit")
                if _is_retryable_rate_limit_text(message):
                    if rate_limit_waits >= max_rate_limit_waits:
                        _abort(case, f"per-minute limit after {rate_limit_waits} waits")
                    wait = _retry_after_seconds(message)
                    if wait is None:
                        wait = 1.0
                    rate_limit_waits += 1
                    sleep(wait)
                    continue
                if _is_rate_limit_text(message):
                    _abort(case, "rate limit")
                rows.append(_runner_error_row(case, exc))
                break

            if _is_provider_unavailable_text(getattr(result, "answer", "")):
                _abort(case, "provider unavailable")
            if _is_rate_limit_result(result):
                message = str(getattr(result, "answer", ""))
                if _is_daily_rate_limit_text(message):
                    _abort(case, "daily limit")
                if _is_retryable_rate_limit_text(message):
                    if rate_limit_waits >= max_rate_limit_waits:
                        _abort(case, f"per-minute limit after {rate_limit_waits} waits")
                    wait = _retry_after_seconds(message)
                    if wait is None:
                        wait = 1.0
                    rate_limit_waits += 1
                    sleep(wait)
                    continue
                _abort(case, "rate limit")

            row = score_case(case, result, judge, corpus=corpus, db_path=db_path, index=index)
            token_usage = _token_usage_from_trace(getattr(result, "trace_path", None))
            row["token_usage"] = token_usage
            row["estimated_cost_usd"] = _estimate_cost_usd(token_usage, model, price_table)
            rows.append(row)
            if checkpoint_path is not None:
                _append_checkpoint_row(checkpoint_path, row, meta=checkpoint_meta)
            break

    return _aggregate(rows, split, max_steps, model=model, price_path=price_path)


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _aggregate(
    rows: list[dict],
    split: str,
    max_steps: int | None,
    *,
    model: str | None = None,
    price_path: Path | None = None,
) -> dict:
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])

    by_kind: dict[str, dict] = {}
    checks: dict[str, dict] = {}
    cite_valid = 0
    cite_invalid = 0
    anchored_valid = 0
    anchored_invalid = 0
    must_cite_matched = 0
    must_cite_total = 0
    refusal_evaluated = 0
    refusal_detected = 0
    steps: list[float] = []
    token_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    token_seen = set()
    cost_values: list[float] = []
    cost_known = False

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

        validity = row.get("citation_validity") or {}
        cite_valid += int(validity.get("valid", 0) or 0)
        cite_invalid += int(validity.get("invalid", 0) or 0)

        anchored = row.get("anchored_citation_validity")
        if anchored is None:
            anchored = _anchored_citation_validity(validity)
        anchored_valid += int(anchored.get("valid", 0) or 0)
        anchored_invalid += int(anchored.get("invalid", 0) or 0)

        must_cite = (row.get("checks") or {}).get("must_cite") or {}
        if isinstance(must_cite.get("total"), int):
            must_cite_total += must_cite["total"]
            must_cite_matched += int(must_cite.get("matched", 0) or 0)

        refusal = (row.get("checks") or {}).get("must_refuse") or {}
        if refusal.get("required"):
            refusal_evaluated += 1
            if refusal.get("detected"):
                refusal_detected += 1

        if isinstance(row.get("steps"), (int, float)):
            steps.append(float(row["steps"]))

        usage = row.get("token_usage") or {}
        for key in token_totals:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                token_totals[key] += int(value)
                token_seen.add(key)

        cost = row.get("estimated_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            cost_values.append(float(cost))
            cost_known = True

    for bucket in by_kind.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["cases"], 3)
    for summary in checks.values():
        summary["pass_rate"] = (
            round(1 - summary["failed"] / summary["evaluated"], 3)
            if summary["evaluated"]
            else None
        )

    citation_total = cite_valid + cite_invalid
    anchored_total = anchored_valid + anchored_invalid
    report = {
        "split": split,
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "max_steps": max_steps,
        "model": model,
        "price_table": str(price_path) if price_path else None,
        "by_kind": by_kind,
        "checks": checks,
        "citation_validity": {
            "valid": cite_valid,
            "invalid": cite_invalid,
            "total": citation_total,
            "rate": round(cite_valid / citation_total, 3) if citation_total else None,
        },
        "anchored_citation_validity": {
            "valid": anchored_valid,
            "invalid": anchored_invalid,
            "total": anchored_total,
            "rate": round(anchored_valid / anchored_total, 3) if anchored_total else None,
        },
        "must_cite_recall": {
            "matched": must_cite_matched,
            "total": must_cite_total,
            "rate": round(must_cite_matched / must_cite_total, 3) if must_cite_total else None,
        },
        "refusal_rate": {
            "detected": refusal_detected,
            "required": refusal_evaluated,
            "rate": round(refusal_detected / refusal_evaluated, 3) if refusal_evaluated else None,
        },
        "step_stats": {
            "mean": _mean(steps),
            "median": _median(steps),
        },
        "token_usage": {k: (token_totals[k] if k in token_seen else None) for k in token_totals},
        "estimated_cost_usd": round(sum(cost_values), 8) if cost_known else None,
        "results": rows,
        "failures": [row for row in rows if not row["passed"]],
    }
    return report



def make_agent_runner(
    *,
    client: Any,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    model: str | None = None,
    max_steps: int = 8,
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
    if report.get("subset"):
        lines.insert(
            0,
            "partial run (case subset): "
            f"{', '.join(report.get('case_ids') or [])} - "
            "not comparable to a full run",
        )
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
    cv = report.get("citation_validity") or {}
    if cv.get("total") is not None:
        lines.append(
            f"citation validity: valid={cv.get('valid', 0)}/{cv.get('total', 0)} "
            f"invalid={cv.get('invalid', 0)} rate={cv.get('rate')}"
        )
    acv = report.get("anchored_citation_validity") or {}
    if acv.get("total") is not None:
        lines.append(
            f"anchored citation validity: valid={acv.get('valid', 0)}/{acv.get('total', 0)} "
            f"invalid={acv.get('invalid', 0)} rate={acv.get('rate')}"
        )
    mcr = report.get("must_cite_recall") or {}
    lines.append(
        f"must_cite recall: {mcr.get('matched', 0)}/{mcr.get('total', 0)} rate={mcr.get('rate')}"
    )
    rr = report.get("refusal_rate") or {}
    lines.append(
        f"refusal rate: {rr.get('detected', 0)}/{rr.get('required', 0)} rate={rr.get('rate')}"
    )
    steps = report.get("step_stats") or {}
    lines.append(f"steps: mean={steps.get('mean')} median={steps.get('median')}")
    usage = report.get("token_usage") or {}
    lines.append(
        "tokens: "
        f"prompt={usage.get('prompt_tokens')} "
        f"completion={usage.get('completion_tokens')} "
        f"total={usage.get('total_tokens')}"
    )
    lines.append(f"estimated_cost_usd: {report.get('estimated_cost_usd')}")
    for row in report["failures"]:
        lines.append(f"FAIL {row['case_id']} ({row['kind']}): {failure_reasons(row)}")
    return "\n".join(lines)


def format_agent_markdown(report: dict) -> str:
    lines = [
        f"# Faultline agent eval ({report.get('split', 'custom')})",
        "",
    ]
    if report.get("subset"):
        lines.extend(
            [
                "> **Partial run (case subset):** this is not comparable to a full run.",
                f"> Case IDs: {', '.join(report.get('case_ids') or [])}",
                "",
            ]
        )
    lines.extend([
        "## Summary",
        "",
        f"- Cases: {report.get('cases', 0)}",
        f"- Passed: {report.get('passed', 0)} ({report.get('pass_rate', 0.0):.2f})",
        f"- Model: {report.get('model')}",
        f"- Max steps: {report.get('max_steps')}",
        f"- Citation validity: {((report.get('citation_validity') or {}).get('valid', 0))}/"
        f"{((report.get('citation_validity') or {}).get('total', 0))} "
        f"(rate={((report.get('citation_validity') or {}).get('rate'))})",
        f"- Anchored citation validity: {((report.get('anchored_citation_validity') or {}).get('valid', 0))}/"
        f"{((report.get('anchored_citation_validity') or {}).get('total', 0))} "
        f"(rate={((report.get('anchored_citation_validity') or {}).get('rate'))})",
        f"- must_cite recall: {((report.get('must_cite_recall') or {}).get('matched', 0))}/"
        f"{((report.get('must_cite_recall') or {}).get('total', 0))} "
        f"(rate={((report.get('must_cite_recall') or {}).get('rate'))})",
        f"- Refusal rate: {((report.get('refusal_rate') or {}).get('detected', 0))}/"
        f"{((report.get('refusal_rate') or {}).get('required', 0))} "
        f"(rate={((report.get('refusal_rate') or {}).get('rate'))})",
        f"- Steps: mean={((report.get('step_stats') or {}).get('mean'))} "
        f"median={((report.get('step_stats') or {}).get('median'))}",
        f"- Tokens: prompt={((report.get('token_usage') or {}).get('prompt_tokens'))} "
        f"completion={((report.get('token_usage') or {}).get('completion_tokens'))} "
        f"total={((report.get('token_usage') or {}).get('total_tokens'))}",
        f"- Estimated cost USD: {report.get('estimated_cost_usd')}",
        "",
        "## Checks",
        "",
        "| check | evaluated | failed | pass_rate |",
        "|---|---:|---:|---:|",
    ])
    for name, check in sorted((report.get("checks") or {}).items()):
        lines.append(
            f"| {name} | {check.get('evaluated', 0)} | {check.get('failed', 0)} | {check.get('pass_rate')} |"
        )
    lines.extend(["", "## By kind", "", "| kind | n | passed | pass_rate |", "|---|---:|---:|---:|"])
    for kind, bucket in sorted((report.get("by_kind") or {}).items()):
        lines.append(
            f"| {kind} | {bucket.get('cases', 0)} | {bucket.get('passed', 0)} | {bucket.get('pass_rate')} |"
        )
    lines.extend(["", "## Failures", ""])
    failures = report.get("failures") or []
    if not failures:
        lines.append("- None")
    else:
        for row in failures:
            lines.append(f"- `{row.get('case_id')}` ({row.get('kind')}): {failure_reasons(row)}")
    return "\n".join(lines) + "\n" 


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


def write_agent_report(report: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path = path.with_suffix(".md")
    md_path.write_text(format_agent_markdown(report), encoding="utf-8")
    return md_path


def _result_from_row(row: dict) -> AgentResult:
    """Reconstruct an AgentResult from a saved report row (replay mode).

    Citations are re-extracted from the recorded answer so parser fixes apply
    to old reports; saved ``cited`` values are only a fallback for rows that
    have no answer text.
    """
    answer = row.get("answer") or ""
    saved_cited = {normalize_citation_hyphens(c) for c in (row.get("cited") or [])}
    cited = extract_citations(answer) if answer else saved_cited
    tool_calls = row.get("tool_calls")
    if tool_calls is None:
        tool_calls = [
            {"step": i + 1, "name": name, "arguments": "{}", "ok": True}
            for i, name in enumerate(row.get("tools_called") or [])
        ]
    return AgentResult(
        answer=answer,
        stopped_reason=row.get("stopped_reason", "unknown"),
        steps=int(row.get("steps") or 0),
        tool_calls=list(tool_calls),
        retrieved={normalize_citation_hyphens(c) for c in (row.get("retrieved") or cited)},
        cited=cited,
        unsupported_citations={
            normalize_citation_hyphens(c) for c in (row.get("unsupported_citations") or [])
        },
        trace_path=row.get("trace_path"),
    )


def load_replay_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_replay(
    report: dict,
    cases: list[dict],
    *,
    judge: Judge | None = None,
    corpus: Path = DEFAULT_CORPUS,
    db_path: Path = DEFAULT_DB,
    model: str | None = None,
    price_path: Path | None = None,
    prices: dict | None = None,
) -> dict:
    """Score a previously recorded report with no LLM calls."""
    rows_by_id = {row.get("case_id"): row for row in (report.get("results") or [])}
    index = _load_chunks_by_path(db_path)
    price_table = prices if prices is not None else _load_price_table(price_path)
    effective_model = model or report.get("model")
    rows: list[dict] = []
    for case in cases:
        row = rows_by_id.get(case.get("id"))
        if row is None:
            rows.append(_runner_error_row(case, KeyError(f"case not found in replay: {case.get('id')}")))
            continue
        result = _result_from_row(row)
        scored = score_case(case, result, judge, corpus=corpus, db_path=db_path, index=index)
        # Preserve recorded tool call details/trace path when present.
        if row.get("tool_calls") is not None:
            scored["tool_calls"] = row.get("tool_calls")
        if row.get("trace_path"):
            scored["trace_path"] = row.get("trace_path")
        token_usage = row.get("token_usage") or _token_usage_from_trace(row.get("trace_path"))
        scored["token_usage"] = token_usage
        scored["estimated_cost_usd"] = row.get("estimated_cost_usd")
        if scored["estimated_cost_usd"] is None:
            scored["estimated_cost_usd"] = _estimate_cost_usd(
                token_usage, effective_model, price_table
            )
        rows.append(scored)
    return _aggregate(
        rows,
        report.get("split", "replay"),
        report.get("max_steps"),
        model=model or report.get("model"),
        price_path=price_path,
    )



def parse_case_ids(raw: str | None) -> list[str] | None:
    """Parse a comma-separated ``--case-ids`` value into unique ids."""
    if raw is None:
        return None
    ids: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cid = part.strip()
        if not cid:
            raise ValueError("empty case id in --case-ids")
        if cid not in seen:
            seen.add(cid)
            ids.append(cid)
    if not ids:
        raise ValueError("--case-ids must contain at least one id")
    return ids


def select_cases(cases: list[dict], case_ids: list[str] | None) -> list[dict]:
    """Keep only requested case ids (in split order), rejecting unknown ids."""
    if case_ids is None:
        return cases
    known = {case.get("id") for case in cases}
    unknown = [cid for cid in case_ids if cid not in known]
    if unknown:
        raise ValueError(f"unknown case id(s) for split: {', '.join(unknown)}")
    wanted = set(case_ids)
    return [case for case in cases if case.get("id") in wanted]


def _is_baseline_name(path: Path | None) -> bool:
    """True for output files named ``baseline.*`` (including partial checkpoints)."""
    return path is not None and path.name.lower().startswith("baseline.")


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
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES,
                        help="JSON file mapping model -> {input_per_1m, output_per_1m}")
    parser.add_argument("--judge-cache", type=Path, default=DEFAULT_JUDGE_CACHE,
                        help="Disk cache for judge_rubric verdicts")
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Score a previously recorded JSON report with no LLM calls.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Continue a partial live run from a .partial.jsonl checkpoint.",
    )
    parser.add_argument(
        "--case-ids",
        default=None,
        help="Comma-separated case ids to run from the chosen split (subset run).",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="skip judge_rubric grading (no extra model calls)",
    )
    args = parser.parse_args(argv)

    from .agent import load_dotenv

    load_dotenv()

    try:
        requested_ids = parse_case_ids(args.case_ids)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.replay:
        if requested_ids is not None:
            print("--case-ids is only supported for live runs", file=sys.stderr)
            return 2
        replay_report = load_replay_report(args.replay)
        cases = load_cases(args.cases / args.split)
        judge = None
        if not args.no_judge and (replay_report.get("checks", {}).get("judge_rubric", {}).get("evaluated", 0) == 0):
            # No judge by default in replay; only build one if explicitly desired later.
            pass
        report = evaluate_replay(
            replay_report,
            cases,
            judge=judge,
            corpus=args.corpus,
            db_path=args.db,
            model=args.model,
            price_path=args.prices,
        )
        print(format_agent_summary(report))
        if args.json:
            md = write_agent_report(report, args.json)
            print(f"report written to {args.json}")
            print(f"summary written to {md}")
        append_run_log(
            mode="replay",
            model=args.model or report.get("model"),
            max_steps=report.get("max_steps")
            if report.get("max_steps") is not None
            else args.max_steps,
            split=report.get("split", args.split),
            pass_rate=report.get("pass_rate"),
            report_path=args.json,
        )
        return 0

    if args.resume and not args.resume.exists():
        print(f"resume checkpoint not found: {args.resume}", file=sys.stderr)
        return 2

    cases = load_cases(args.cases / args.split)
    try:
        filtered_cases = select_cases(cases, requested_ids)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    subset_case_ids = [case["id"] for case in filtered_cases] if requested_ids is not None else None

    checkpoint_path = _partial_report_path(args.json, args.resume)
    if subset_case_ids is not None and (
        _is_baseline_name(args.json) or _is_baseline_name(checkpoint_path)
    ):
        print(
            "refusing to write a subset run to a baseline.* file; "
            "choose a different --json path",
            file=sys.stderr,
        )
        return 2

    effective_model = args.model or default_model()
    completed_rows: list[dict] = []
    checkpoint_meta = _checkpoint_meta(
        split=args.split,
        model=effective_model,
        max_steps=args.max_steps,
        report_path=args.json,
        subset_case_ids=subset_case_ids,
    )
    if args.resume:
        meta, completed_rows = load_checkpoint(args.resume)
        _validate_resume_meta(
            meta,
            model=effective_model,
            max_steps=args.max_steps,
            system_prompt_sha256=_system_prompt_sha256(),
            subset_case_ids=subset_case_ids,
        )
        # Preserve the original report target metadata when resuming.
        checkpoint_meta = {"_meta": True, **meta}
        if "report_path" not in meta:
            checkpoint_meta["report_path"] = str(args.json) if args.json is not None else None

    client = make_client()
    judge = None
    if not args.no_judge:
        judge_model = args.judge_model or args.model or default_model()
        judge = make_cached_judge(make_llm_judge(client, judge_model), judge_model, args.judge_cache)
    try:
        report = evaluate_agent(
            filtered_cases,
            judge=judge,
            split=args.split,
            max_steps=args.max_steps,
            client=client,
            corpus=args.corpus,
            db_path=args.db,
            model=effective_model,
            trace_dir=str(args.trace_dir) if args.trace_dir else None,
            price_path=args.prices,
            checkpoint_path=checkpoint_path,
            checkpoint_meta=checkpoint_meta,
            completed_rows=completed_rows,
        )
    except RateLimitAbort as exc:
        print(f"aborted: {exc}", file=sys.stderr)
        if checkpoint_path is not None:
            print(f"partial checkpoint kept at {checkpoint_path}", file=sys.stderr)
        return 2
    if subset_case_ids is not None:
        report["subset"] = True
        report["case_ids"] = list(subset_case_ids)
    print(format_agent_summary(report))
    if args.json:
        md = write_agent_report(report, args.json)
        print(f"report written to {args.json}")
        print(f"summary written to {md}")
    append_run_log(
        mode="live",
        model=effective_model,
        max_steps=args.max_steps,
        split=args.split,
        pass_rate=report.get("pass_rate"),
        report_path=args.json,
        subset=subset_case_ids is not None,
        case_ids=subset_case_ids,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
