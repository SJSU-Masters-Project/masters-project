"""Retrieval equivalence: does Atlas Search, with the MiniLM re-rank, return the passages the study's SQLite FTS5
search returned? For every agent U prompt the study logged in its TalentCLEF calibration run, the search is run with
the prompt's term and the term's full sentence, and the ordered top 3 (title, first 1,200 characters of the lead) is
compared with the passages in the logged prompt. Terms for which the study found no passage must return nothing.
The same harness runs on the study's own SQLite index as the control, and the whole run is repeated once.

    python tools/retrieval_equivalence.py <calibration run dir> <resumes.parquet> <out dir> \
        [--sqlite <knowledge.sqlite> --study <what-screening-cannot-read checkout>] [--limit n]

Uses MONGODB_URI / KNOWLEDGE_DATABASE and the verified snapshot named in `knowledge.snapshots`. Writes
`report.json` (shares, sizes, latency) and `items.jsonl` (one line per prompt) under <out dir>.
"""
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

from screening.link import THRESHOLD, Linker
from screening.pipeline import context_of

U_PROMPT = re.compile(r"<term>(.*?)</term>\n<context>(.*?)</context>\n", re.S)
PASSAGE = re.compile(r'<passage id="p\d+" title="(.*?)">(.*?)</passage>', re.S)
U_MARK = "You classify a term"


def logged_prompts(run):
    """{(term, context[:600]): [(title, lead[:1200])]} for every logged agent U prompt."""
    out = {}
    with open(Path(run) / "llm_calls.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if not c["system"].startswith(U_MARK):
                continue
            m = U_PROMPT.match(c["user"])
            out.setdefault((m.group(1), m.group(2)), [(t, lead) for t, lead in PASSAGE.findall(c["user"])])
    return out


def full_contexts(run, resumes):
    """(term, context[:600]) -> the term's full sentence, and the (term, sentence) pairs with no passage."""
    spans = pd.read_parquet(Path(run) / "profile_spans.parquet")
    text = pd.read_parquet(resumes).set_index("id").text
    full = {}
    for r in spans[spans.similarity <= THRESHOLD].itertuples():
        ctx = context_of(text[r.doc_id], r.start)
        full.setdefault((r.text, ctx[:600]), ctx)
    res = pd.read_parquet(Path(run) / "resolutions.parquet")
    none = {(r.term, context_of(text[r.profile_id], r.start)) for r in res[res.path == "no_passages"].itertuples()}
    return full, sorted(none)


def top3(hits):
    return [(h["title"], (h["abstract"] or "")[:1200]) for h in hits]


def run_once(search, prompts, full, none):
    items, lat = [], []
    for (term, short), want in sorted(prompts.items()):
        ctx = full.get((term, short), short)
        start = time.perf_counter()
        got = top3(search(term, ctx))
        lat.append(time.perf_counter() - start)
        items.append({"term": term, "same": got == want, "got": [t for t, _ in got], "want": [t for t, _ in want]})
    empty = [{"term": t, "same": search(t, c) == []} for t, c in none]
    return items, empty, lat


def summary(items, empty, lat):
    same = sum(i["same"] for i in items)
    return {"prompts": len(items), "identical": same, "identical_share": same / len(items),
            "no_passage_pairs": len(empty), "no_passage_still_none": sum(e["same"] for e in empty),
            "latency_p50_s": statistics.median(lat), "latency_p95_s": statistics.quantiles(lat, n=20)[18],
            "digest": hashlib.sha256(json.dumps([items, empty], sort_keys=True).encode()).hexdigest()}


def main(argv):
    run, resumes, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    opts = {argv[i]: argv[i + 1] for i in range(3, len(argv) - 1, 2)}
    prompts = logged_prompts(run)
    if "--limit" in opts:  # a quick check of the harness on a few prompts
        prompts = dict(sorted(prompts.items())[: int(opts["--limit"])])
    full, none = full_contexts(run, resumes)
    linker = Linker(device="cpu")
    from screening.knowledge.search import KnowledgeSearch
    from screening.settings import knowledge_database
    kdb = knowledge_database()
    manifest = kdb.snapshots.find_one({"status": "verified"}, sort=[("verified_at", -1)])
    atlas = KnowledgeSearch(kdb[manifest["collection"]], linker.encode)
    report = {"snapshot": {k: manifest[k] for k in ("collection", "count", "content_sha256", "index_sha256",
                                                    "sizes")}, "runs": {}}
    engines = {"atlas": lambda t, c: atlas(t, c, 3)}
    if "--sqlite" in opts:
        sys.path.insert(0, str(Path(opts["--study"]) / "src"))
        from wscr import knowledge as study
        engines["sqlite"] = lambda t, c: study.search_in_context(t, c, linker.encode, 3, db=Path(opts["--sqlite"]))
    for name, search in engines.items():
        runs = []
        for attempt in (1, 2):
            items, empty, lat = run_once(search, prompts, full, none)
            runs.append(summary(items, empty, lat))
            with open(out / f"items-{name}-{attempt}.jsonl", "w", encoding="utf-8") as f:
                for i in items:
                    f.write(json.dumps(i, ensure_ascii=False) + "\n")
            print(name, attempt, json.dumps(runs[-1]), flush=True)
        report["runs"][name] = {"first": runs[0], "second": runs[1],
                                "repeat_identical": runs[0]["digest"] == runs[1]["digest"]}
    a = report["runs"]["atlas"]["first"]
    report["mark"] = "identical top 3 in at least 95% of prompts, nothing where the study found nothing"
    report["passed"] = (a["identical_share"] >= 0.95 and a["no_passage_still_none"] == a["no_passage_pairs"]
                        and report["runs"]["atlas"]["repeat_identical"])
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "snapshot"}, indent=2, default=str))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1:])
