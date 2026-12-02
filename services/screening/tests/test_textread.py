import io
import sys
import zipfile
from pathlib import Path

import pytest

from screening import textread
from screening.textread import Refused, extract_text, is_english

FILES = Path(__file__).parent / "files"


def test_pdf_and_docx_keep_line_breaks():
    for name in ("resume_10004.pdf", "resume_10004.docx"):
        text, _ = extract_text((FILES / name).read_bytes())
        assert text.count("\n") > 20 and "Amira Khalil" in text


def test_a_renamed_png_is_refused():
    with pytest.raises(Refused, match="not a PDF or Word"):
        extract_text((FILES / "not_a_resume.pdf").read_bytes())


def test_an_empty_pdf_gives_no_text():
    assert extract_text((FILES / "empty.pdf").read_bytes())[0] == ""


def test_a_docx_that_expands_past_50_mb_is_refused():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", b"<w/>")
        z.writestr("word/padding.bin", b"\0" * (51 * 1024 * 1024))
    with pytest.raises(Refused, match="50 MB"):
        extract_text(buf.getvalue())


def test_reading_past_the_time_limit_is_refused(monkeypatch):
    monkeypatch.setattr(textread, "TIME_LIMIT_SECONDS", 0.01)
    with pytest.raises(Refused, match="60 seconds"):
        extract_text((FILES / "resume_10004.pdf").read_bytes())


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not enforce address-space limits")
def test_reading_past_the_memory_limit_is_refused(monkeypatch):
    monkeypatch.setattr(textread, "MEMORY_LIMIT_BYTES", 64 * 1024 * 1024)
    with pytest.raises(Refused, match="1 GB"):
        extract_text((FILES / "resume_10004.pdf").read_bytes())


def test_english_check():
    assert is_english((FILES / "resume_10004.txt").read_text())
    assert not is_english(extract_text((FILES / "resume_es.docx").read_bytes())[0])
