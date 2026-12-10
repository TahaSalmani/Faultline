# ADR-0004: Standard library only

Status: accepted (2026-04-15). Applies to: docpipe.

## Context

The tool is installed on locked-down ingest hosts where installing packages
requires a change request. The team wants the smallest possible supply-chain
surface for a component that touches customer exports.

## Decision

No third-party dependencies. Tests use `unittest`; no pytest, no linters
beyond `python -m compileall`.

## Consequences

- New features that would need a library get a design discussion first.
- Test ergonomics are worse, but the suite runs anywhere Python runs.
- The CLI stays an argparse script; no framework.
