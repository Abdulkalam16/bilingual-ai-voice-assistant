"""Search, threshold check, answer and citations."""
import threading
import time

from .generator import NOT_FOUND, generate_answer
from .retriever import build_index, load_model, search

THRESHOLD = 0.56
_rag_lock = threading.Lock()
_rag_cache = None


def get_rag_data():
    """Load the model and PDF index once and share them."""
    global _rag_cache
    with _rag_lock:
        if _rag_cache is None:
            model = load_model()
            chunks, vectors = build_index(model)
            _rag_cache = (model, chunks, vectors)
        return _rag_cache


def answer(question, model, chunks, vectors):
    """Return (answer_text, sources). Sources come from the search, not the LLM."""
    results = search(question, model, chunks, vectors)
    if results[0][0] < THRESHOLD:
        return NOT_FOUND, []

    used = [c for score, c in results if score >= THRESHOLD]
    text = generate_answer(question, used)
    if NOT_FOUND.rstrip(".").lower() in text.lower():
        return NOT_FOUND, []

    sources = sorted({(c["file"], c["page"]) for c in used})
    return text, sources


def main():
    model = load_model()
    chunks, vectors = build_index(model)
    if not chunks:
        raise SystemExit("Put at least one PDF inside the 'documents' folder.")
    print("Type q to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "q":
            break
        if not question:
            continue
        start = time.time()
        try:
            text, sources = answer(question, model, chunks, vectors)
        except Exception as e:
            print(f"Could not get an answer. Is Ollama running? ({e})")
            continue
        print(f"\n{text}")
        for file, page in sources:
            print(f"  Source: {file}, page {page}")
        print(f"  Time: {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
