"""Run one resume through base extraction and print what it shows.

    python -m screening.run_file resume.txt [--json]

Each line is a skill the resume shows, the ESCO skill it links to (similarity above 0.6), and the sentence it
was found in. Terms that do not link are listed after them; agent U works on those.
"""
import json
import sys
from pathlib import Path

from screening.assets import check_esco, esco_skills
from screening.extract import Tagger
from screening.link import THRESHOLD, Linker
from screening.pipeline import context_of, documents


def load_models(device=None):
    check_esco()
    return [Tagger("skill_tagger", device), Tagger("knowledge_tagger", device)], Linker(device=device)


def analyse(text, taggers, linker, threshold=THRESHOLD):
    """{"skills": [...], "unlinked": [...]} for one resume text."""
    label = dict(zip(*esco_skills()[["uri", "preferred_label"]].T.to_numpy()))
    spans = documents(["resume"], [text], taggers, linker)
    skills, unlinked = [], []
    for r in spans.itertuples(index=False):
        row = {"span": r.text, "start": r.start, "end": r.end, "kind": r.kind, "similarity": round(r.similarity, 4),
               "sentence": context_of(text, r.start)}
        if r.similarity > threshold:
            skills.append(dict(row, esco_uri=r.nearest, esco_label=label[r.nearest]))
        else:
            unlinked.append(dict(row, best_label=label[r.nearest]))
    return {"skills": skills, "unlinked": unlinked}


def main(argv):
    if not argv:
        sys.exit(__doc__)
    text = Path(argv[0]).read_text(encoding="utf-8")
    taggers, linker = load_models()
    out = analyse(text, taggers, linker)
    if "--json" in argv:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    print(f"Skills found: {len(out['skills'])}")
    for s in out["skills"]:
        print(f"  {s['span']!r:32} -> {s['esco_label']}  ({s['similarity']:.2f})")
        print(f"      in: {s['sentence'][:110]}")
    print(f"\nTerms not recognised as an ESCO skill: {len(out['unlinked'])}")
    print("  " + ", ".join(sorted({u['span'] for u in out['unlinked']}))[:600])


if __name__ == "__main__":
    main(sys.argv[1:])
