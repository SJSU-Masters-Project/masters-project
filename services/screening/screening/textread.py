"""Reading resume files: type check, text extraction in a limited child process, and an English check.

Text keeps its line breaks, which the segmentation relies on. Limits match the careers API's: 50 PDF pages,
200,000 characters, DOCX files that expand to at most 50 MB. The child process is stopped after 60 seconds and
cannot use more than 1 GB of memory (enforced where the operating system supports address-space limits).
"""
import re
import subprocess
import sys
import zipfile
from io import BytesIO

MAX_TEXT_CHARS = 200_000
MAX_PDF_PAGES = 50
MAX_DOCX_UNCOMPRESSED = 50 * 1024 * 1024
TIME_LIMIT_SECONDS = 60
MEMORY_LIMIT_BYTES = 1 << 30


class Refused(Exception):
    """The file cannot be read; `reason` is shown to the candidate."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def sniff_type(data):
    """"pdf", "docx" or None, from the content rather than the file name."""
    if data[:5] == b"%PDF-":
        return "pdf"
    if zipfile.is_zipfile(BytesIO(data)):
        try:
            with zipfile.ZipFile(BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    return None
                if sum(i.file_size for i in zf.infolist()) > MAX_DOCX_UNCOMPRESSED:
                    raise Refused("the document expands to more than 50 MB")
                return "docx"
        except zipfile.BadZipFile:
            return None
    return None


FULL_LINE = 0.8  # a PDF line at least this share of the page's longest line was wrapped, not ended


def unwrap(page_text):
    """Join the lines a PDF wrapped at the page edge back into the line they belong to. A PDF stores every visual
    line on its own, so a sentence that wraps would otherwise be split at each wrap by the segmentation, which
    splits on line breaks. A line that fills the page width is joined to the next; one that ended a sentence is
    still split there by the segmentation's sentence punctuation."""
    lines = page_text.split("\n")
    longest = max((len(x.rstrip()) for x in lines), default=0)
    out, previous = [], ""
    for line in lines:
        if out and previous.strip() and line.strip() and len(previous.rstrip()) >= FULL_LINE * longest:
            out[-1] = out[-1].rstrip() + " " + line.lstrip()
        else:
            out.append(line)
        previous = line
    return "\n".join(out)


def _pdf_text(data):
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("encrypted PDF")
    return "\n".join(unwrap(page.extract_text() or "") for page in reader.pages[:MAX_PDF_PAGES])


def _docx_text(data):
    import docx

    document = docx.Document(BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _child(file_type, memory_limit):
    """Entry point of the child process: bytes on stdin, text on stdout. The parsers are imported before the limit
    is set, so the limit applies to reading the document."""
    import docx  # noqa: F401
    import pypdf  # noqa: F401

    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
    except (ImportError, ValueError, OSError):
        pass  # not enforceable on this system; the time limit still applies
    data = sys.stdin.buffer.read()
    text = _pdf_text(data) if file_type == "pdf" else _docx_text(data)
    sys.stdout.buffer.write(text.encode("utf-8"))


def extract_text(data):
    """(text, file_type). Raises Refused with a reason when the file cannot be read."""
    file_type = sniff_type(data)
    if file_type is None:
        raise Refused("the file is not a PDF or Word document")
    try:
        child = [sys.executable, "-m", "screening.textread", file_type, str(MEMORY_LIMIT_BYTES)]
        out = subprocess.run(child, input=data, capture_output=True, timeout=TIME_LIMIT_SECONDS)
    except subprocess.TimeoutExpired as e:
        raise Refused("reading the file took longer than 60 seconds") from e
    if out.returncode != 0:
        if b"MemoryError" in out.stderr:
            raise Refused("reading the file needed more than 1 GB of memory")
        if b"encrypted PDF" in out.stderr:
            raise Refused("the PDF is password protected")
        raise Refused("the file could not be read")
    text = out.stdout.decode("utf-8", errors="replace")
    text = "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()
    return text[:MAX_TEXT_CHARS], file_type


ENGLISH = set("""a about after all also an and any are as at be been but by can for from had has have he her his
i if in into is it its more my no not of on or our she so than that the their them they this to up was we were
what when which who will with you your""".split())
WORD = re.compile(r"[^\W\d_]+")


def is_english(text, threshold=0.06):
    """True when English function words make up at least `threshold` of the words. On TalentCLEF resumes English
    ones score 0.125 or more and Spanish ones 0.023 or less."""
    words = [w.lower() for w in WORD.findall(text)]
    if len(words) < 20:
        return True  # too short to judge; nothing is filtered either way
    return sum(w in ENGLISH for w in words) / len(words) >= threshold


if __name__ == "__main__":
    _child(sys.argv[1], int(sys.argv[2]))
