from __future__ import annotations

import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "done", "for",
    "from", "had", "has", "have", "he", "her", "here", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "my",
    "no", "not", "now", "of", "on", "once", "only", "or", "other", "our",
    "out", "over", "should", "so", "some", "still", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "would", "you", "your",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
MAX_TERMS = 48

# Reciprocal-rank fusion constant. 20 keeps a single very good match from
# dominating the sum, so chunks that match several query terms rise.
RRF_K = 20
PER_TERM_LIMIT = 60

# bm25 column weights: text, heading, path.
BM25_WEIGHTS = (1.0, 3.0, 1.0)


@dataclass(frozen=True)
class Hit:
    path: str
    anchor: str
    heading: str
    start_line: int
    end_line: int
    kind: str
    status: str
    text: str
    rank: int

    @property
    def citation(self) -> str:
        return f"{self.path}#{self.anchor}"


def terms(query: str) -> list[str]:
    seen: list[str] = []
    for token in TOKEN_RE.findall(query.lower()):
        if len(token) < 2 or token in STOPWORDS or token in seen:
            continue
        seen.append(token)
        if len(seen) >= MAX_TERMS:
            break
    return seen


def build_match(query: str) -> str:
    return " OR ".join(f'"{term}"' for term in terms(query))


def _term_hits(connection: sqlite3.Connection, term: str) -> list[sqlite3.Row]:
    return connection.execute(
        """
        SELECT c.path, c.anchor, c.heading, c.start_line, c.end_line,
               c.kind, c.status, c.text,
               bm25(chunks_fts, ?, ?, ?) AS score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (*BM25_WEIGHTS, f'"{term}"', PER_TERM_LIMIT),
    ).fetchall()


def _idf(connection: sqlite3.Connection, term: str, total: int) -> float:
    df = connection.execute(
        "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
        (f'"{term}"',),
    ).fetchone()[0]
    return math.log(1.0 + total / max(df, 1))


def search(
    db_path: Path,
    query: str,
    k: int = 8,
    include_superseded: bool = False,
) -> list[Hit]:
    """Return the k best chunks. Lower rank is better; rank 0 is the best.

    One FTS query per term, fused with IDF-weighted reciprocal rank. A single
    OR query lets one common word ("data", "file", "context") outrank a chunk
    that covers the specific terms the question is actually about; fusing per
    term rewards term coverage and discounts words that are everywhere.

    Superseded documents are excluded by default: they are the evidence that
    got replaced, so surfacing them as remediation is how an agent ends up
    confidently recommending a fix the team already withdrew.
    """
    query_terms = terms(query)
    if not query_terms or k <= 0:
        return []

    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        total = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if not total:
            return []

        scores: dict[tuple[str, str], float] = defaultdict(float)
        chunks: dict[tuple[str, str], sqlite3.Row] = {}
        for term in query_terms:
            weight = _idf(connection, term, total)
            eligible = [
                row
                for row in _term_hits(connection, term)
                if include_superseded or row["status"] != "superseded"
            ]
            for position, row in enumerate(eligible):
                key = (row["path"], row["anchor"])
                chunks.setdefault(key, row)
                scores[key] += weight / (RRF_K + position + 1)
    finally:
        connection.close()

    ordered = sorted(scores, key=lambda key: (-scores[key], key[0], key[1]))
    results: list[Hit] = []
    for rank, key in enumerate(ordered[:k]):
        row = chunks[key]
        results.append(
            Hit(
                row["path"],
                row["anchor"],
                row["heading"],
                row["start_line"],
                row["end_line"],
                row["kind"],
                row["status"],
                row["text"],
                rank=rank,
            )
        )
    return results
