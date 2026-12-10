# docpipe

Internal CLI that ingests a directory of text documents into a local SQLite
database, split into chunks for downstream search.

Status: internal tool, pre-1.0. Owner: Data Platform.
Requires Python 3.12+. No third-party dependencies.

## Usage

    python -m docpipe ingest ./fixtures/ok --config config.json

    python -m unittest discover -s tests -t .

## Layout

    docpipe/    cli, config, reader, splitter, hashing, store, pipeline
    tests/      unittest suite
    fixtures/   sample inputs (ok/, bad/)
