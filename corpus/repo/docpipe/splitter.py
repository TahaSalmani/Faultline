def split(text, size, overlap):
    """Split text into overlapping chunks of roughly `size` characters."""
    chunks = []
    start = 0
    while start + size < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks
