import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    chunk_no INTEGER NOT NULL,
    body TEXT NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (content_hash, chunk_no)
);
CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);
"""


def connect(db_path, timeout=5.0):
    """Open a connection and make sure the schema exists."""
    connection = sqlite3.connect(db_path, timeout=timeout)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(SCHEMA)
    return connection
