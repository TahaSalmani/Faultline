# Runbook: UNIQUE constraint on re-ingest

Status: current. Owner: Data Platform.

## Symptom

    sqlite3.IntegrityError: UNIQUE constraint failed:
    documents.content_hash, documents.chunk_no

Raised on the first insert of a batch that was ingested before, even if the
files are unchanged.

## Root cause

The `documents` table declares `UNIQUE (content_hash, chunk_no)`, which is the
intended de-duplication rule. `ingest_dir` inserts with a plain `INSERT`, so
re-processing an unchanged directory violates the constraint. Because the
whole batch shares one transaction and there is no per-file error handling,
the violation aborts the entire run: nothing from the batch is committed,
including genuinely new files.

## Fix

Make ingest idempotent:

1. Change the insert to `INSERT ... ON CONFLICT (content_hash, chunk_no)
   DO NOTHING`.
2. Wrap each file in its own savepoint, so one malformed file does not roll
   back the rest of the batch. This also covers the abort-on-first-error
   problem in issue #214.
3. Report per-file counts: new, skipped, failed.

Do not delete and recreate the database to get past the error. It drops the
index for every tenant and the rebuild takes hours.

## Verification

Run the same directory twice. The second run must print `ingested 0 chunks`
and exit 0. Add a third file and run again: exactly the new file's chunks are
inserted.

## Related

`runbooks/chunking-contract.md` explains why a short file can produce zero
chunks, which looks similar in the report ("0 chunks ingested") but is a
different bug.
