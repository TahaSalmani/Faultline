# Runbook: UnicodeDecodeError during ingest

Status: current. Owner: Data Platform. Last verified: 2026-11-02.

## Symptom

The ingest run stops with:

    UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 3:
    invalid continuation byte

The failure is per batch, not per file: one bad export aborts the whole run.

## Root cause

`docpipe/reader.py` opens every file with the configured encoding and Python's
default strict error handler. `docpipe/config.py` accepts a single `encoding`
value for the whole batch, so one legacy file poisons the run. Helpdesk and
CRM exports are written by old systems that still emit Windows-1252.

## Fix

Patch `docpipe/reader.py` so reading degrades instead of failing:

1. Try the configured encoding first.
2. On `UnicodeDecodeError`, retry the same file as `cp1252`.
3. Log a warning with the file path so the batch owner can follow up.
4. Keep strict behaviour as the default for files that match the configured
   encoding, so real corruption is still reported.

Do not set `encoding` to `latin-1` globally. It makes every UTF-8 file decode
into mojibake and silently corrupts the index. See the superseded
`encoding-quickfix.md` for why that shortcut was rejected.

## Verification

Rerun against the failing batch:

    python -m docpipe ingest fixtures/bad --config config.json

Expect `ingested N chunks` and exactly one warning line naming the cp1252 file.

## Related

ADR-0002 (config validation) explains why bad config should fail early, but
that is unrelated to per-file decoding.
