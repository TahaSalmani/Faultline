def read_text(path, encoding="utf-8"):
    """Read a document as text using the configured encoding."""
    with open(path, "r", encoding=encoding) as handle:
        return handle.read()
