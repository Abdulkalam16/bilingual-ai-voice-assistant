"""Overlapping word chunking."""


def chunk_pages(pages, size=120, overlap=30):
    """Split each page into overlapping word chunks, keeping file and page."""
    chunks = []
    for p in pages:
        words = p["text"].split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"file": p["file"], "page": p["page"],
                           "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks
