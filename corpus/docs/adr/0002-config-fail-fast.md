# ADR-0002: Validate configuration at startup

Status: accepted (2026-07-22), **not implemented yet** — tracked as #188.

## Context

Config files are edited by hand per environment. Missing and misspelled keys
currently surface as runtime exceptions deep inside the pipeline, after some
files have been read. Operators see one `KeyError` per run, fix one key, and
repeat.

## Decision

`load_config` must validate the whole file on startup and fail once:

1. Merge defaults, then overlay the file values.
2. Unknown keys are an error (catches typos like `chunk_sze`).
3. Missing required keys produce one error listing every missing key.
4. Type checks: `chunk_size` and `chunk_overlap` must be positive integers and
   `overlap < size`.
5. `db_path` must be writable by the current user.

## Consequences

Bad config fails in under a second instead of after partial ingestion.
Until #188 lands, `runbooks/config-validation.md` documents the workaround.
Do not describe this behaviour as implemented; today the code raises
`KeyError`.
