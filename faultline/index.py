from __future__ import annotations

import sqlite3
from pathlib import Path

from .chunking import Chunk, iter_chunks

DROP_SQL = """
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS chunks;
"""

SCHEMA_SQL = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    anchor TEXT NOT NULL,
    heading TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (path, anchor)
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    heading,
    path UNINDEXED,
    anchor UNINDEXED,
    tokenize = 'porter unicode61'
);
"""


def build_index(corpus: Path, db_path: Path) -> int:
    """Rebuild the index from scratch and return the chunk count."""
    chunks = list(iter_chunks(corpus))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(DROP_SQL + SCHEMA_SQL)
        _insert_chunks(connection, chunks)
        connection.commit()
    finally:
        connection.close()
    return len(chunks)


def _insert_chunks(connection: sqlite3.Connection, chunks: list[Chunk]) -> None:
    rows = []
    for chunk in chunks:
        cursor = connection.execute(
            "INSERT INTO chunks (path, anchor, heading, start_line, end_line, "
            "kind, status, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                chunk.path,
                chunk.anchor,
                chunk.heading,
                chunk.start_line,
                chunk.end_line,
                chunk.kind,
                chunk.status,
                chunk.text,
            ),
        )
        rows.append((cursor.lastrowid, chunk))
    connection.executemany(
        "INSERT INTO chunks_fts (rowid, text, heading, path, anchor) "
        "VALUES (?, ?, ?, ?, ?)",
        [(rowid, c.text, c.heading, c.path, c.anchor) for rowid, c in rows],
    )
