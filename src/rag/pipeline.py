"""Threshold check and command-line loop."""
from .retriever import build_index, load_model, search

THRESHOLD = 0.56
NOT_FOUND = "Information not found in uploaded documents."


def main():
    model = load_model()
    chunks, vectors = build_index(model)
    if not chunks:
        raise SystemExit("Put at least one PDF inside the 'documents' folder.")
    print(f"Indexed {len(chunks)} chunks. Type q to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "q":
            break
        if not question:
            continue
        results = search(question, model, chunks, vectors)
        if results[0][0] < THRESHOLD:
            print(NOT_FOUND)
            continue
        for score, c in results:
            print(f"\n[{score:.3f}] {c['file']} - page {c['page']}")
            print(c["text"][:250] + "...")


if __name__ == "__main__":
    main()
