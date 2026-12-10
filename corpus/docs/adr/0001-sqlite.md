# ADR-0001: Use SQLite as the ingest store

Status: accepted (2026-04-08). Applies to: docpipe.

## Context

docpipe runs on a single host, writes at most a few million chunks, and is
read by a search prototype. There is no multi-tenant requirement and no
high-availability budget. Audit requires that the same input directory
produces the same index, byte for byte.

## Decision

Use SQLite with WAL journaling, one database file per environment.

## Consequences

- **One writer at a time.** WAL lets readers proceed during writes, but two
  concurrent writers are not supported and the second one fails. This is an
  invariant, not a tuning problem. See `runbooks/db-locked.md`.
- Backups must checkpoint the WAL, or copy the `-wal` file together with the
  database.
- Storage ceiling is roughly 50 GB on current hosts; beyond that, revisit.
- Deterministic chunking is required, because the index must be reproducible
  for audits.

## Alternatives rejected

- **PostgreSQL**: adds an operational dependency for a single-node tool. The
  team already runs two databases; a third needs justification.
- **DuckDB**: strong for analytics, but concurrent write behaviour and
  upgrade churn were a worse fit for an always-on ingest.
