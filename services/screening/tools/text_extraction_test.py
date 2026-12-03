"""Text-extraction test: resumes rendered to PDF and Word and read back keep their linked skills.

    python tools/text_extraction_test.py <out dir> [--n 200]

Downloads TalentCLEF 2026 Task A (Zenodo record 19652670, checked by MD5; CC BY 4.0), takes n English development
resumes (fixed seed), renders each to PDF and DOCX with LibreOffice (`soffice --headless`), reads every file back
with the worker's own reader (screening.textread) and runs base extraction on the original text and on each read
back text. The mark: at least 95% of the linked skills of the original texts are still linked after reading back,
for each format. Writes report.json and per-resume rows to <out dir>.
"""
import hashlib
import json
import random
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD, FILE, MD5 = "19652670", "TaskA.zip", "431ec3b693ae1ba24fe04793f9c1f750"
SEED, MARK = 20261203, 0.95


def resumes(cache, n):
    zpath = cache / FILE
    if not zpath.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://zenodo.org/api/records/{RECORD}/files/{FILE}/content"
        urllib.request.urlretrieve(url, zpath)
    if hashlib.md5(zpath.read_bytes()).hexdigest() != MD5:
        raise SystemExit("TalentCLEF archive checksum mismatch")
    with zipfile.ZipFile(zpath) as z:
        names = sorted(f for f in z.namelist() if f.startswith("TaskA/development/en/corpus/") and not f.endswith("/"))
        picked = random.Random(SEED).sample(names, n)
        return {Path(f).name: z.read(f).decode("utf-8") for f in picked}


def render(text, rid, work):
    """PDF and DOCX made by LibreOffice from the plain text."""
    src = work / f"{rid}.txt"
    src.write_text(text, encoding="utf-8")
    out = {}
    for fmt, filt in (("pdf", "pdf"), ("docx", "docx:MS Word 2007 XML")):
        subprocess.run(["soffice", "--headless", "--convert-to", filt, "--outdir", str(work), str(src)],
                       check=True, capture_output=True, timeout=120)
        out[fmt] = (work / f"{rid}.{fmt}").read_bytes()
    return out


def linked(texts, taggers, linker):
    from screening.pipeline import documents
    ids = list(texts)
    spans = documents(ids, [texts[i] for i in ids], taggers, linker)
    ok = spans[spans.similarity > linker.threshold]
    return {i: set(ok[ok.doc_id == i].nearest) for i in ids}


def main(out, n=200):
    from screening.extract import Tagger
    from screening.link import Linker
    from screening.textread import Refused, extract_text
    out = Path(out)
    work = out / "files"
    work.mkdir(parents=True, exist_ok=True)
    originals = resumes(out / "cache", n)
    read_back = {"pdf": {}, "docx": {}}
    failures = []
    for rid, text in originals.items():
        files = render(text, rid, work)
        for fmt, data in files.items():
            try:
                read_back[fmt][rid] = extract_text(data)[0]
            except Refused as e:
                read_back[fmt][rid] = ""
                failures.append({"resume": rid, "format": fmt, "reason": e.reason})
    taggers, linker = [Tagger("skill_tagger", "cpu"), Tagger("knowledge_tagger", "cpu")], Linker(device="cpu")
    base = linked(originals, taggers, linker)
    report, rows = {"resumes": len(originals), "mark": f"at least {MARK:.0%} of linked skills kept, per format",
                    "refused": failures}, []
    for fmt in ("pdf", "docx"):
        got = linked(read_back[fmt], taggers, linker)
        total = sum(len(base[r]) for r in base)
        kept = sum(len(base[r] & got[r]) for r in base)
        report[fmt] = {"linked_in_originals": total, "kept": kept, "share": kept / total if total else 1.0,
                       "added": sum(len(got[r] - base[r]) for r in base)}
        rows += [{"resume": r, "format": fmt, "original": len(base[r]), "kept": len(base[r] & got[r])} for r in base]
    report["passed"] = all(report[f]["share"] >= MARK for f in ("pdf", "docx"))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(out / "resumes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps({k: v for k, v in report.items() if k != "refused"}, indent=2), f"\nrefused: {len(failures)}")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    main(a[0], int(a[a.index("--n") + 1]) if "--n" in a else 200)
