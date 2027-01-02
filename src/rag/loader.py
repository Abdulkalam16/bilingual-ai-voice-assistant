"""PDF text extraction. Table rows are rewritten as separate labelled sentences."""
from pathlib import Path

import pymupdf


def _clean(value):
    return " ".join((value or "").split())


def _table_text(table):
    """One sentence per row: 'Column: value; Column: value.'"""
    rows = table.extract()
    if len(rows) < 2:
        return " ".join(_clean(c) for row in rows for c in row)
    header = [_clean(c) for c in rows[0]]
    lines = []
    for row in rows[1:]:
        parts = [f"{h}: {_clean(c)}" for h, c in zip(header, row) if _clean(c)]
        lines.append("; ".join(parts).rstrip(".") + ".")
    return " ".join(lines)


def _page_text(page):
    """Page text in reading order, with tables replaced by labelled rows."""
    tables = page.find_tables().tables
    areas = [pymupdf.Rect(t.bbox) for t in tables]
    items = [(area.y0, _table_text(t)) for t, area in zip(tables, areas)]
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if not any(area.contains(centre) for area in areas):
            items.append((y0, text))
    items.sort(key=lambda item: item[0])
    return " ".join(_clean(text) for _, text in items)


def extract_pages(pdf_path):
    """Return one record per page that has text."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = _page_text(page)
            if text:
                pages.append({"file": Path(pdf_path).name, "page": number, "text": text})
    return pages