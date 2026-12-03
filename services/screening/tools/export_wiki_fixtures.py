"""Export the Wikipedia fixtures from the loaded snapshot (run on the host that loaded it).

    python tools/export_wiki_fixtures.py <calibration run dir> <out dir> [--n 2000]

Writes `dev_snapshot.parquet`: every article shown to agent U in the parity fixture's prompts, plus articles drawn
at random (fixed seed) from those shown in all of the calibration run's prompts, up to n in total, with their id,
title, short description, lead, link, Wikidata id and revision (CC BY-SA 4.0). It serves the local stack and CI
as a small snapshot loaded through the same loader and index, and gives the parity test the short descriptions the
logged prompts leave out.
"""
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from screening.settings import knowledge_database

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "parity"
PASSAGE = re.compile(r'<passage id="p\d+" title="(.*?)">', re.S)
SEED = 20261203


def fixture_titles():
    titles = set()
    with open(FIXTURE / "u_calls.jsonl", encoding="utf-8") as f:
        for line in f:
            titles.update(p["title"] for p in json.loads(line)["passages"])
    return titles


def run_titles(run):
    titles = set()
    with open(Path(run) / "llm_calls.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["system"].startswith("You classify a term"):
                titles.update(PASSAGE.findall(c["user"]))
    return titles


def main(run, out, n=2000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kdb = knowledge_database()
    manifest = kdb.snapshots.find_one({"status": "verified"}, sort=[("verified_at", -1)])
    coll = kdb[manifest["collection"]]
    coll.create_index("body.0")  # titles, for this export only
    must = sorted(fixture_titles())
    rest = sorted(run_titles(run) - set(must))
    chosen = must + random.Random(SEED).sample(rest, max(0, min(len(rest), n - len(must))))
    rows, missing = [], []
    for t in chosen:
        docs = list(coll.find({"body.0": t}).sort("_id", 1).limit(1))
        if not docs:
            missing.append(t)
            continue
        d = docs[0]
        rows.append({"id": d["_id"], "title": d["body"][0], "description": d["body"][1] or None,
                     "abstract": d["body"][2], "url": d.get("url"), "wikidata": d.get("wikidata"),
                     "revision": d.get("revision")})
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values("id")
    df.to_parquet(out / "dev_snapshot.parquet", index=False)
    (out / "export.json").write_text(json.dumps({"snapshot": manifest["collection"], "articles": len(df),
                                                  "fixture_titles": len(must), "missing_titles": missing},
                                                 indent=2) + "\n")
    print(f"{len(df)} articles ({len(must)} from the fixture prompts); {len(missing)} titles not found")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    main(a[0], a[1], int(a[a.index("--n") + 1]) if "--n" in a else 2000)
