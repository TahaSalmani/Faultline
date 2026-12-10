import hashlib


def file_hash(path):
    """Return the SHA-256 digest of a file's content."""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()
