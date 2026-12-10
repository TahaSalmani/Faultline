import json

DEFAULTS = {
    "chunk_size": 800,
    "chunk_overlap": 80,
    "db_path": "docpipe.db",
    "encoding": "utf-8",
}


def load_config(path):
    """Read the JSON config file and return a flat settings dict."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    return {
        "chunk_size": raw["chunk_size"],
        "chunk_overlap": raw["chunk_overlap"],
        "db_path": raw["db_path"],
        "encoding": raw["encoding"],
    }
