# Runbook: disk full on the ingest host (field incident)

Status: field incident, 2026-09-14. Owner: Data Platform.

## Symptom

    OSError: [Errno 28] No space left on device

Observed on `dp-ingest-1` during a nightly batch. The database file had grown
to 41 GB on a 50 GB volume. The ingest aborted mid-batch and left a large WAL
file behind.

## Root cause

No retention policy inside docpipe, plus the overlap setting: every document
is stored roughly `size / (size - overlap)` times, so 800/80 keeps about 11%
duplication. Combined with monthly helpdesk exports that are re-ingested with
new hashes (because the exporter adds a timestamp header to every file), the
table grew without bound.

## Immediate mitigation

1. Stop the ingest.
2. Archive the oldest partitions with the backup job; do not delete rows from
   the live database without a backup.
3. Run `VACUUM` with the sqlite3 CLI after the archive. docpipe does not ship
   a vacuum subcommand; `python -m docpipe vacuum` does not exist.
4. Restart the batch and confirm free space stays above 20%.

## Follow-up

- Ask the exporter team to stop adding volatile headers; it defeats hashing.
- Add a disk-space preflight check before a batch starts.
- Add retention as an explicit job, not as an operator habit.

## Verification

After the archive and vacuum, a full batch completes and `df` shows the
expected headroom. Monitoring alert on volume usage above 80% is mandatory.
