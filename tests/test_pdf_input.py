"""Inspection reports from PDF (GUI upload)."""
import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from prototype.pdf_input import extract_pdf_text, find_serial

FIXTURE = Path(__file__).parent / "fixtures" / "report_tstd.pdf"


def test_text_and_serial_are_extracted_from_a_pdf():
    text = extract_pdf_text(FIXTURE.read_bytes())
    assert "Keyboard defective" in text
    assert find_serial(text, ["T-HIGH", "T-STD"]) == "T-STD"


def test_pdf_without_text_layer_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(ValueError, match="no text layer"):
        extract_pdf_text(buffer.getvalue())


def test_broken_file_is_rejected():
    with pytest.raises(ValueError, match="could not be read"):
        extract_pdf_text(b"not a pdf")


@pytest.mark.parametrize("text, found", [
    ("Serial: sp-n810-0415", "SP-N810-0415"),     # case-insensitive
    ("Serial: SP - N810 - 0415", "SP-N810-0415"),  # spaces from text extraction
    ("Serial: XX-0000-0000", None),
])
def test_find_serial(text, found):
    assert find_serial(text, ["SP-N810-0415", "LT-5420-0457"]) == found
