"""Inspection reports from PDF files (used by the GUI upload).

Only PDFs with a text layer are supported (e.g. exported from a form or a word processor).
Scanned PDFs contain images only and would need OCR, which is out of scope.
"""
import io
import re

from pypdf import PdfReader

MIN_TEXT_CHARS = 30


def extract_pdf_text(data: bytes) -> str:
    """Return the text of all pages, or raise ValueError if the PDF has no usable text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # broken or encrypted file
        raise ValueError(f"The PDF could not be read ({exc}).") from exc
    text = "\n".join(p.strip() for p in pages if p.strip())
    if len(text) < MIN_TEXT_CHARS:
        raise ValueError("The PDF contains no text layer (probably a scan). "
                         "Only PDFs with selectable text are supported.")
    return text


def find_serial(text: str, known_serials: list[str]) -> str | None:
    """Return the first known serial number that appears in the text, or None.

    Matching ignores case and spaces around hyphens, because PDF text extraction
    sometimes inserts them.
    """
    normalized = re.sub(r"\s*-\s*", "-", text).upper()
    for serial in sorted(known_serials, key=len, reverse=True):
        if serial.upper() in normalized:
            return serial
    return None
