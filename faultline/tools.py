from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .retrieval import search

MAX_QUERY_CHARS = 500
MAX_HITS = 20
MAX_SNIPPET_LINES = 120
MAX_OUTPUT_CHARS = 6000
CHECK_TIMEOUT_SECONDS = 30

_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")

# name -> argv suffix (run with sys.executable) and a one-line description.
SAFE_CHECKS: dict[str, tuple[list[str], str]] = {
    "docpipe-tests": (
        ["-m", "unittest", "discover", "-s", "tests", "-t", "."],
        "Run the docpipe unittest suite.",
    ),
    "docpipe-ingest-minimal": (
        ["-m", "docpipe", "ingest", "fixtures/ok", "--config", "config.minimal.json"],
        "Ingest fixtures/ok with config.minimal.json (missing keys are the point).",
    ),
    "docpipe-ingest-full": (
        ["-m", "docpipe", "ingest", "fixtures/ok", "--config", "config.example.json"],
        "Ingest fixtures/ok with a complete config.",
    ),
}


class ToolError(Exception):
    """A user/agent mistake, reported as an MCP tool error, not a crash."""


def search_docs(db_path: Path, query: str, k: int = 5) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string")
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise ToolError(f"query is limited to {MAX_QUERY_CHARS} characters")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_HITS:
        raise ToolError(f"k must be an integer between 1 and {MAX_HITS}")
    if not db_path.exists():
        raise ToolError(
            "retrieval index is missing; run `python -m faultline index` first"
        )

    hits = search(db_path, query, k)
    return {
        "query": query,
        "hits": [
            {
                "citation": hit.citation,
                "path": hit.path,
                "anchor": hit.anchor,
                "heading": hit.heading,
                "status": hit.status,
                "kind": hit.kind,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "preview": hit.text[:400],
            }
            for hit in hits
        ],
    }


def resolve_corpus_path(corpus: Path, raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("path must be a non-empty string")
    text = raw.strip().replace("\\", "/")
    if text.startswith("/") or text.startswith("~") or _WINDOWS_ABS.match(text):
        raise ToolError("path must be relative to the corpus root")

    root = corpus.resolve()
    candidate = (root / text).resolve()
    if not candidate.is_relative_to(root):
        raise ToolError("path escapes the corpus root")
    if not candidate.is_file():
        raise ToolError(f"no such file in corpus: {raw}")
    return candidate


def read_file_snippet(
    corpus: Path,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> dict:
    if isinstance(start_line, bool) or not isinstance(start_line, int):
        raise ToolError("start_line must be an integer")
    if end_line is not None and (
        isinstance(end_line, bool) or not isinstance(end_line, int)
    ):
        raise ToolError("end_line must be an integer")
    if start_line < 1:
        raise ToolError("start_line is 1-based and must be >= 1")
    if end_line is None:
        end_line = start_line + 79
    if end_line < start_line:
        raise ToolError("end_line must be >= start_line")

    target = resolve_corpus_path(corpus, path)
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    if start_line > total:
        raise ToolError(f"{path} has {total} lines; start_line is out of range")

    truncated = False
    if end_line > total:
        end_line = total
        truncated = True
    if end_line - start_line + 1 > MAX_SNIPPET_LINES:
        end_line = start_line + MAX_SNIPPET_LINES - 1
        truncated = True

    body = "\n".join(
        f"{number:>6}  {lines[number - 1]}"
        for number in range(start_line, end_line + 1)
    )
    rel = target.relative_to(corpus.resolve()).as_posix()
    return {
        "path": rel,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total,
        "truncated": truncated,
        "text": body,
    }


def _clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated {len(text) - limit} characters]"


def run_safe_check(corpus: Path, name: str) -> dict:
    if not isinstance(name, str) or name not in SAFE_CHECKS:
        allowed = ", ".join(sorted(SAFE_CHECKS))
        raise ToolError(f"unknown check; allowed checks: {allowed}")

    source = (corpus.resolve() / "repo")
    if not source.is_dir():
        raise ToolError("corpus/repo is missing; cannot run checks")

    argv_suffix, _ = SAFE_CHECKS[name]
    with tempfile.TemporaryDirectory(prefix="faultline-check-") as workdir:
        work = Path(workdir)
        shutil.copytree(
            source,
            work / "repo",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.db", "*.db-*"),
        )
        env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE")
            if key in os.environ
        }
        env["PYTHONPATH"] = str(work / "repo")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        timed_out = False
        try:
            completed = subprocess.run(
                [sys.executable, *argv_suffix],
                cwd=work / "repo",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=CHECK_TIMEOUT_SECONDS,
                shell=False,
                env=env,
            )
            code, stdout, stderr = (
                completed.returncode,
                completed.stdout,
                completed.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            code = None
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", "replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", "replace")

    def clean(text: str) -> str:
        return _clip(text.replace(str(work), "<workdir>").strip())

    return {
        "check": name,
        "command": ["python", *argv_suffix],
        "exit_code": code,
        "timed_out": timed_out,
        "stdout": clean(stdout),
        "stderr": clean(stderr),
    }
