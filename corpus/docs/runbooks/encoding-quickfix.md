# Runbook: encoding quick fix (SUPERSEDED)

Status: superseded on 2026-10-19. Do not use for new incidents.
Kept for the audit trail only.

## Original advice

For any `UnicodeDecodeError`, set `"encoding": "latin-1"` in the batch config
and rerun. latin-1 never raises, so the ingest always completes.

## Why it was rejected

latin-1 accepts every byte sequence, including valid UTF-8. Once the setting
is applied, UTF-8 files are read as latin-1 and the stored text becomes
mojibake. The corruption is invisible at ingest time and only shows up in
search results weeks later. One confirmed incident (2026-09-30) required a
full re-index.

Use `runbooks/encoding.md` instead: per-file fallback to cp1252 with a warning.

## Owner

Originally written by the 2026-Q2 contractor. Superseded by Data Platform.
