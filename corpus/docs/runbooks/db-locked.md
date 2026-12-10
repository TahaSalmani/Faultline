# Runbook: database is locked

Status: current. Owner: Data Platform.

## Symptom

    sqlite3.OperationalError: database is locked

The traceback points at the `INSERT INTO documents` call inside
`docpipe/pipeline.py`. The run may hang for about five seconds first.

## Root cause

SQLite with WAL allows many readers but only one writer. `docpipe/store.py`
opens the connection with `timeout=5.0`, so a second ingest, or any process
holding a write transaction, makes this run fail after that timeout.
`ingest_dir` writes the whole batch in one transaction, so the lock is held
from the first insert to the final commit.

Common triggers:

- two operators ingesting into the same database at once;
- a leftover `python -c` session with an open transaction;
- a backup or export job that opens a write transaction;
- a crash leaving a stale WAL file.

## Fix

Short term, for the current run:

1. Confirm no other ingest is running: check the process list for
   `python -m docpipe`.
2. If a stale process holds the lock, stop it; do not delete the WAL file
   while the database is open.
3. Raise `timeout` to 30 seconds and set `PRAGMA busy_timeout = 30000`, so
   short overlaps wait instead of failing.
4. Commit in batches of a few hundred rows instead of once per run, to shorten
   the write transaction.

Long term, serialise writers: one ingest worker, a queue in front of it, or
per-tenant databases. ADR-0001 records why SQLite was chosen and its
single-writer invariant; the invariant is not optional.

## Verification

With one ingest running, start a second one. It should wait and then complete,
not raise. Both runs must report the same chunk count as a single run.

## Do not

Do not switch the database to `journal_mode=DELETE` or disable WAL to "fix"
the lock. Readers will start blocking and the nightly export gets slower.
