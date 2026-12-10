# Data Platform knowledge base

Start here when you are paged or when a ticket mentions `docpipe`.

| Symptom in the report | Read |
|---|---|
| `UnicodeDecodeError: 'utf-8' codec can't decode byte` | `runbooks/encoding.md` |
| `KeyError: 'chunk_size'` or any missing config key | `runbooks/config-validation.md` |
| `sqlite3.OperationalError: database is locked` | `runbooks/db-locked.md` |
| `UNIQUE constraint failed: documents.content_hash` | `runbooks/duplicate-hash.md` |
| `test_chunks_cover_entire_text` fails, or rows are missing | `runbooks/chunking-contract.md` |
| `OSError: [Errno 28] No space left on device` | `runbooks/disk-full.md` |
| Question about architecture choices | `adr/` |

Ownership: Data Platform on-call. Escalation: #data-platform.
Index ownership: whoever changes the pipeline must update this table.
