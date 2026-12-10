import os

from .config import load_config
from .hashing import file_hash
from .reader import read_text
from .splitter import split
from .store import connect


def ingest_dir(directory, config_path):
    """Ingest every regular file in `directory` into the configured database."""
    config = load_config(config_path)
    connection = connect(config["db_path"])
    chunk_count = 0

    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue

        digest = file_hash(path)
        text = read_text(path, config["encoding"])
        chunks = split(text, config["chunk_size"], config["chunk_overlap"])

        for index, body in enumerate(chunks):
            connection.execute(
                "INSERT INTO documents (path, content_hash, chunk_no, body) "
                "VALUES (?, ?, ?, ?)",
                (path, digest, index, body),
            )
            chunk_count += 1

    connection.commit()
    connection.close()
    return chunk_count
