"""Embeddings, index build and cosine search."""
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from .chunker import chunk_pages
from .loader import extract_pages

DOCS_DIR = Path("documents")


def load_model():
    return TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir="embed_cache")


def build_index(model):
    """Read every PDF and turn each chunk into a unit-length vector."""
    chunks = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        chunks += chunk_pages(extract_pages(pdf))
    if not chunks:
        return [], None
    vectors = np.array(list(model.passage_embed([c["text"] for c in chunks])))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return chunks, vectors


def search(question, model, chunks, vectors, top_k=3):
    """Return the top_k (score, chunk) pairs by cosine similarity."""
    q = np.array(list(model.query_embed(question))[0])
    q /= np.linalg.norm(q)
    scores = vectors @ q
    best = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in best]
