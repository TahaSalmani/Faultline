# ADR-0003: Stream file hashing

Status: **proposed** (2026-10-30). Not implemented.

## Context

`docpipe/hashing.py` computes SHA-256 by reading the entire file into memory:

    hashlib.sha256(handle.read()).hexdigest()

Helpdesk exports are normally a few megabytes, but two cases of a multi-
gigabyte archive have already been seen. Those runs are at risk of exhausting
memory before the ingest starts, and they make the ingest host's memory
profile unpredictable.

## Proposal

Read in fixed-size blocks (1 MiB), update the hash per block, and reject files
above a configurable ceiling with an explicit error instead of attempting
them.

## Consequences

Constant memory per file, predictable behaviour on large exports, and a clean
error message. Cost: a small amount of extra code and one more config key.

## Status note

Until this is accepted and implemented, `file_hash` still reads the whole
file. Do not rely on this ADR when diagnosing production behaviour.
