"""Recorded agent answers: the decisions the validated model (Qwen3-14B-AWQ) made for the TalentCLEF development
resumes and jobs in the screening study's calibration run, used by the local prototype when no model is running.

A resume or job is recognised by its text (whitespace ignored); for a recognised document, agent U's resolution of
each unlinked term and agent T's inferences for each requirement are the stored ones. Unrecognised documents get
no agent answers in this mode. Files live under SCREENING_DATA/replay (not version controlled).
"""
from functools import lru_cache

import pandas as pd

from screening.assets import DATA
from screening.mechanisms import normalize

REPLAY = DATA / "replay"


def _key(text):
    return " ".join(text.split())


class Recorded:
    def __init__(self, root=REPLAY):
        self.root = root
        corpus = root / "corpus"
        self.texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(corpus.iterdir())}
        self.profile_by_text = {_key(t): pid for pid, t in self.texts.items()}
        self.jobs = pd.read_parquet(root / "jobs.parquet")
        self.job_by_text = {_key(t): jid for jid, t in zip(self.jobs.id, self.jobs.text)}
        res = pd.read_parquet(root / "resolutions.parquet")
        self.res_by_start = {(r.profile_id, int(r.start), r.term): r for r in res.itertuples(index=False)}
        self.res_by_term = {}
        for r in res.itertuples(index=False):
            self.res_by_term.setdefault((r.profile_id, normalize(r.term)), r)
        inf = pd.read_parquet(root / "inferences.parquet")
        self.inferences = {k: g for k, g in inf.groupby(["profile_id", "job_id"])}

    def profile_for(self, text):
        return self.profile_by_text.get(_key(text))

    def job_for(self, text):
        return self.job_by_text.get(_key(text))

    def resolution(self, profile_id, term, start):
        """The stored agent U record for a term of a recognised resume, or None."""
        r = self.res_by_start.get((profile_id, int(start), term)) or self.res_by_term.get((profile_id, normalize(term)))
        if r is None:
            return None
        return {"outcome": r.outcome, "uri": r.uri, "path": r.path, "passage": r.passage,
                "revision": None if pd.isna(r.revision) else int(r.revision), "confidence": r.confidence}

    def inferred(self, profile_id, job_id):
        """Accepted agent T inferences for a recognised pair: [{run, uri, evidence, relation, quote}]."""
        g = self.inferences.get((profile_id, job_id))
        if g is None:
            return []
        text = self.texts[profile_id]
        out = []
        for r in g[g.status == "inferred"].itertuples(index=False):
            out.append({"run": r.run, "uri": r.uri, "evidence": r.evidence, "relation": r.relation,
                        "quote": text[int(r.quote_start):int(r.quote_end)], "confidence": r.confidence})
        return out


@lru_cache(maxsize=1)
def recorded():
    return Recorded() if (REPLAY / "corpus").exists() else None
