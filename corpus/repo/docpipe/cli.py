import argparse

from .pipeline import ingest_dir


def build_parser():
    parser = argparse.ArgumentParser(prog="docpipe")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="ingest all files in a directory")
    ingest.add_argument("directory")
    ingest.add_argument("--config", default="config.json")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == "ingest":
        count = ingest_dir(args.directory, args.config)
        print(f"ingested {count} chunks")
        return 0

    return 2
