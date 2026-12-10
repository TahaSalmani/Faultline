# Runbook: chunking contract failures

Status: current. Owner: Data Platform.

## Symptom

`python -m unittest discover -s tests -t .` fails with:

    FAIL: test_chunks_cover_entire_text
    FAIL: test_short_text_returns_single_chunk

or an ingest reports fewer chunks than the batch owner expects, often for
small notes.

## Root cause

`docpipe/splitter.py` uses

    while start + size < len(text):

Two problems follow from that condition:

1. The tail of a long document is never emitted. With `size=800` and
   `overlap=80`, the loop stops once fewer than `size` characters remain, so
   the last part of the file is silently dropped.
2. A document shorter than `size` returns an empty list, not one chunk. Short
   files are therefore not indexed at all, with no error.

## Contract

The splitter must guarantee:

- every character of the input appears in at least one chunk;
- consecutive chunks overlap by exactly `overlap` characters (or less on the
  final chunk);
- a non-empty input always produces at least one chunk;
- an empty input produces zero chunks;
- `overlap < size` and both are positive, otherwise raise `ValueError`.

## Fix

Change the loop to run while `start < len(text)`, append
`text[start:start + size]`, and stop when the slice reaches the end. Add the
`overlap < size` guard before the loop. Keep the function pure and
deterministic; the audit requirement in ADR-0001 depends on it.

## Verification

Run the unit suite: all splitter tests pass. Then ingest
`fixtures/ok` and confirm the short `note.txt` produces one chunk.

## Related

The dropped tail also explains why `chunking-contract` cases show a row count
that does not match `len(text) / (size - overlap)`.
