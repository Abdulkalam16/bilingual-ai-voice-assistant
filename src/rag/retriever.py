"""Embeddings, cached index build and cosine search."""
import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from .chunker import chunk_pages
from .loader import extract_pages

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = "embed_cache"
DOCS_DIR = Path("documents")
INDEX_DIR = Path("index_cache")
VECTORS_FILE = INDEX_DIR / "vectors.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.json"
META_FILE = INDEX_DIR / "meta.json"


def load_model():
    return TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)


def fingerprint(docs_dir):
    """Changes whenever a PDF is added, removed or edited."""
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(Path(docs_dir).glob("*.pdf"))]


def build_index(model, docs_dir=DOCS_DIR, force_rebuild=False):
    """Load the saved index if the PDFs are unchanged; otherwise build and save it."""
    current = fingerprint(docs_dir)
    if (not force_rebuild and VECTORS_FILE.exists() and CHUNKS_FILE.exists()
            and META_FILE.exists()
            and json.loads(META_FILE.read_text(encoding="utf-8")) == current):
        vectors = np.load(VECTORS_FILE)
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        print(f"Loaded {len(chunks)} chunks from cache.")
        return chunks, vectors

    chunks = []
    for pdf in sorted(Path(docs_dir).glob("*.pdf")):
        chunks += chunk_pages(extract_pages(pdf))
    if not chunks:
        return [], None

    vectors = np.array(list(model.passage_embed([c["text"] for c in chunks])))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(VECTORS_FILE, vectors)
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    META_FILE.write_text(json.dumps(current), encoding="utf-8")
    print(f"Saved {len(chunks)} chunks to {INDEX_DIR}/")
    return chunks, vectors


def search(question, model, chunks, vectors, top_k=3):
    """Return the top_k (score, chunk) pairs by cosine similarity."""
    q = np.array(list(model.query_embed(question))[0])
    q /= np.linalg.norm(q)
    scores = vectors @ q
    best = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in best]