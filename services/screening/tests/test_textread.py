import io
import sys
import zipfile
import zlib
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


def bomb_pdf(mb):
    """A small PDF whose one page holds `mb` megabytes of text once its stream is decompressed."""
    stream = zlib.compress(b"BT /F1 12 Tf 72 712 Td (" + b"A" * (mb << 20) + b") Tj ET", 9)
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not enforce address-space limits")
def test_reading_past_the_memory_limit_is_refused(monkeypatch):
    monkeypatch.setattr(textread, "MEMORY_LIMIT_BYTES", 64 * 1024 * 1024)
    with pytest.raises(Refused, match="1 GB"):
        extract_text(bomb_pdf(100))  # 100 KB on disk, 100 MB of text inside


def test_english_check():
    assert is_english((FILES / "resume_10004.txt").read_text())
    assert not is_english(extract_text((FILES / "resume_es.docx").read_bytes())[0])


def test_lines_a_pdf_wrapped_are_joined_and_short_lines_kept():
    from screening.textread import unwrap
    page = ("Electrical Engineer\n"
            "Lead electrical design and engineering activities for industrial automation and power\n"
            "distribution projects across multiple facilities. Develop comprehensive electrical systems\n"
            "including variable frequency drives.\n"
            "Skills\n"
            "AutoCAD, Python")
    assert unwrap(page).split("\n") == [
        "Electrical Engineer",
        "Lead electrical design and engineering activities for industrial automation and power distribution projects "
        "across multiple facilities. Develop comprehensive electrical systems including variable frequency drives.",
        "Skills", "AutoCAD, Python"]


def test_a_pdf_resume_reads_back_as_whole_sentences():
    text, _ = extract_text((FILES / "resume_10004.pdf").read_bytes())
    assert "industrial automation and power distribution projects" in text
