# Runbook: KeyError on a missing config key

Status: current. Owner: Data Platform.

## Symptom

    KeyError: 'chunk_size'

raised from `docpipe/config.py`, usually after a new environment was created
from a hand-written config file, or after a key was renamed.

## Root cause

`load_config` reads four keys with direct indexing:

    "chunk_size": raw["chunk_size"]
    "chunk_overlap": raw["chunk_overlap"]
    "db_path": raw["db_path"]
    "encoding": raw["encoding"]

`DEFAULTS` is defined at the top of the module but never used. Any key that is
missing from the JSON file raises before the first file is read, and the
traceback names only the first missing key, so fixing keys one by one can take
several runs.

## Fix

Build the settings dict by merging defaults with the file contents, and fail
with one explicit message that lists every missing key:

1. Start from `DEFAULTS`.
2. Overlay the keys present in the file.
3. Reject unknown keys, to catch typos such as `chunk_sze`.
4. If a required key is still missing, raise `ValueError` naming all of them.

This is the behaviour required by ADR-0002. That ADR is accepted but not yet
implemented (tracked as #188), so until then the runbook patch is the
workaround.

## Verification

Run with a minimal config that only sets `db_path`. Expect a single
`ValueError` that lists `chunk_size`, `chunk_overlap` and `encoding`, instead
of a `KeyError` for the first one.

Do not "fix" production by copying a full config from another environment:
`db_path` is environment specific and will point at the wrong database.
