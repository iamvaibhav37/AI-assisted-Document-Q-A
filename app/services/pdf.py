import re
import fitz  # PyMuPDF


def extract_pdf_pages(path: str) -> list[dict]:
    doc = fitz.open(path)
    pages = []
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            # normalize whitespace but keep paragraph breaks lightly
            text = re.sub(r"\r", "", text)
            text = re.sub(r"[ \t]+\n", "\n", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            pages.append({"page": i, "text": text})
    finally:
        doc.close()
    if not any(p["text"] for p in pages):
        raise ValueError("No extractable text found in PDF (text-only MVP).")
    return pages
