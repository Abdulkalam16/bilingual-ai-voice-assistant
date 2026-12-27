"""PDF text extraction."""
from pathlib import Path

import pymupdf


def extract_pages(pdf_path):
    """Return one record per page that has text."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = " ".join(page.get_text().split())  # remove extra spaces
            if text:
                pages.append({"file": Path(pdf_path).name, "page": number, "text": text})
    return pages
