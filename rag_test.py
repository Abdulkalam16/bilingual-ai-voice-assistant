"""Offline PDF Q&A - Step 1: extract text and split it into chunks."""
from pathlib import Path

import pymupdf

DOCS_DIR = Path("documents")


def extract_pages(pdf_path):
    """Return one record per page that has text."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = " ".join(page.get_text().split())  # remove extra spaces
            if text:
                pages.append({"file": Path(pdf_path).name, "page": number, "text": text})
    return pages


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


if __name__ == "__main__":
    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print("Put at least one PDF inside the 'documents' folder.")
    for pdf in pdfs:
        pages = extract_pages(pdf)
        chunks = chunk_pages(pages)
        print(f"{pdf.name}: {len(pages)} pages, {len(chunks)} chunks")
        for c in chunks[:3]:
            print(f"\n[page {c['page']}] {c['text'][:200]}...")