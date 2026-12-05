"""Parity of the port with the screening study, on the fixture built from its TalentCLEF calibration run
(tools/build_fixture.py): 50 pairs, 45 resumes, 5 jobs.

    tier 1   scores rebuilt from the stored spans, term resolutions and inferences equal the stored scores exactly
    tier 2   agent T replayed: the port rebuilds every prompt, the study's logged reply is served by prompt hash,
             and the records equal the stored ones
    tier 3a  the fixture resumes and jobs re-extracted on this machine's CPU match the stored spans within the
             tolerance for GPU and CPU arithmetic (models marker)
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from screening import mechanisms
from screening.link import THRESHOLD
from screening.llm import prompt_hash
from screening.pipeline import job_requirements, linked_rows, profile_evidence, scores

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "parity"
TOL = 1e-4


def load(name):
    return pd.read_parquet(FIX / f"{name}.parquet")


@pytest.fixture(scope="module")
def fx():
    jobs, resumes = load("jobs"), load("resumes")
    job_spans, prof_spans = load("job_spans"), load("profile_spans")
    reqs, _ = job_requirements(jobs.set_index("id").text.to_dict(), job_spans)
    return {"jobs": jobs, "resumes": resumes.set_index("id").text.to_dict(), "job_spans": job_spans,
            "prof_spans": prof_spans, "reqs": reqs, "base_ev": profile_evidence(prof_spans),
            "res": load("resolutions"), "inf": load("inferences"), "scores": load("scores")}


def test_tier1_scores_from_stored_records_equal_the_stored_scores(fx):
    stored = fx["scores"]
    out, violations = scores(stored[["job_id", "profile_id", "in_category"]], fx["reqs"], fx["base_ev"],
                             fx["res"], fx["inf"], omega=0.5)
    assert violations == 0
    cols = ["score_B", "score_BU", "score_BT", "score_BTU"]
    pd.testing.assert_frame_equal(out[["job_id", "profile_id", *cols]].reset_index(drop=True),
                                  stored[["job_id", "profile_id", *cols]].reset_index(drop=True),
                                  check_exact=True, check_dtype=False)


class Replay:
    """Serves the study's logged reply for a prompt by its hash; an unknown prompt is a parity failure."""

    def __init__(self):
        self.replies = {}
        with open(FIX / "t_replies.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.replies[r["hash"]] = r["reply"]

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        h = prompt_hash(system, user)
        if h not in self.replies:
            raise AssertionError(f"the port built a prompt the study never sent ({h})")
        return self.replies[h]


def replay_inferences(fx, graph):
    """The study's two agent T runs for every fixture pair, rebuilt with the port (wscr.configurations.run)."""
    prof, res = fx["prof_spans"], fx["res"]
    held_text = {pid: {u: r.text for r, u in linked_rows(g, THRESHOLD) if u} for pid, g in prof.groupby("doc_id")}
    resolved = res[res.outcome == "esco_skill"].groupby("profile_id").uri.apply(set).to_dict()
    inferrer = mechanisms.Inferrer(graph, Replay())
    rows = []
    for jid, pid in fx["scores"][["job_id", "profile_id"]].itertuples(index=False):
        plus = dict(held_text.get(pid, {}))
        for row in res[(res.profile_id == pid) & (res.outcome == "esco_skill")].itertuples():
            plus.setdefault(row.uri, row.term)
        for r in sorted(set(fx["reqs"].get(jid, {})) - set(fx["base_ev"].get(pid, {}))):
            runs = [("base", held_text.get(pid, {}))] + ([("both", plus)] if resolved.get(pid) else [])
            for run, held in runs:
                rec = inferrer.infer(fx["resumes"][pid], r, held, None) or {"status": "no_licence"}
                rows.append(dict(job_id=jid, profile_id=pid, requirement=r, run=run, **rec))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def graph():
    from screening.assets import AssetError, check_esco
    from screening.esco_graph import EscoGraph
    try:
        check_esco()
    except AssetError as e:
        pytest.skip(f"ESCO files not present: {e}")
    return EscoGraph()


def _norm(df):
    cols = ["job_id", "profile_id", "requirement", "run", "status", "uri", "evidence", "relation", "quote_start",
            "quote_end", "confidence"]
    df = df.reindex(columns=cols).astype(object).where(df.reindex(columns=cols).notna(), None)
    for c in ("quote_start", "quote_end"):
        df[c] = df[c].map(lambda v: None if v is None else int(v))
    return df.sort_values(cols[:4]).reset_index(drop=True)


def test_tier2_agent_t_replay_gives_the_stored_records(fx, graph):
    pd.testing.assert_frame_equal(_norm(replay_inferences(fx, graph)), _norm(fx["inf"]))


def test_tier2_fails_when_the_agent_t_prompt_changes_by_one_character(fx, graph, monkeypatch):
    monkeypatch.setattr(mechanisms, "T_SYSTEM", mechanisms.T_SYSTEM + " ")
    with pytest.raises(AssertionError, match="never sent"):
        replay_inferences(fx, graph)


@pytest.mark.models
def test_tier3a_cpu_extraction_matches_the_stored_spans(fx):
    from screening.extract import Tagger
    from screening.link import Linker
    from screening.pipeline import documents

    linker = Linker(device="cpu")
    taggers = [Tagger("skill_tagger", "cpu"), Tagger("knowledge_tagger", "cpu")]
    texts = {**fx["resumes"], **fx["jobs"].set_index("id").text.to_dict()}
    stored = pd.concat([fx["prof_spans"], fx["job_spans"]])
    ours = documents(list(texts), list(texts.values()), taggers, linker)
    key = ["doc_id", "start", "end", "kind"]
    merged = stored.merge(ours, on=key, how="outer", suffixes=("_study", "_port"), indicator=True)
    missing = merged[merged._merge != "both"]
    assert missing.empty, f"spans differ in offsets or labels:\n{missing[key + ['_merge']].head(20)}"
    assert (merged.text_study == merged.text_port).all()
    gap = (merged.similarity_study - merged.similarity_port).abs()
    assert gap.max() <= TOL, f"largest similarity difference {gap.max():.2e}"
    other = merged[merged.nearest_study != merged.nearest_port]
    for r in other.itertuples():  # a different nearest skill is accepted only when the top two are within 1e-4
        (u1, s1), (u2, s2) = linker.top(r.text_port, 2)
        assert {u1, u2} == {r.nearest_study, r.nearest_port} and abs(s1 - s2) <= TOL, r
    flipped = merged[(merged.similarity_study > THRESHOLD) != (merged.similarity_port > THRESHOLD)]
    assert ((flipped.similarity_study - THRESHOLD).abs() <= TOL).all(), flipped


def _u_calls():
    with open(FIX / "u_calls.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _stored_resolutions(fx):
    """(term, sentence[:600]) -> the study's resolution record for it."""
    from screening.pipeline import context_of
    out = {}
    for r in fx["res"].itertuples():
        ctx = context_of(fx["resumes"][r.profile_id], r.start)[:600]
        out.setdefault((r.term, ctx), r)
    return out


def _text(value):
    """A missing short description as None, as the knowledge search returns it (pandas reads it as NaN)."""
    return None if pd.isna(value) else value


class LoggedReply:
    """Serves the study's logged reply and records the hash of the prompt the port built."""

    def __init__(self, reply, sent):
        self.reply, self.sent = reply, sent

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        self.sent["hash"] = prompt_hash(system, user)
        return self.reply


def replay_resolutions(fx, placement_floor=0.45):
    """Every fixture agent U prompt rebuilt by the port from its term, sentence and the exported articles, with the
    study's logged reply served: (prompts that differ from the logged one, records that differ from the stored,
    the similarity of each accepted placement)."""
    from screening.assets import esco_skills
    from screening.link import Linker
    snap = pd.read_parquet(FIX.parent / "wikipedia" / "dev_snapshot.parquet").set_index("title")
    linker = Linker(device="cpu")
    resolver = mechanisms.TermResolver(linker, esco_skills(), None, None, placement_floor=placement_floor,
                                       cheap=False)
    stored = _stored_resolutions(fx)
    bad_prompts, bad_records, placed = [], [], []
    for call in _u_calls():
        passages = [{"title": p["title"], "description": _text(snap.loc[p["title"], "description"]),
                     "abstract": snap.loc[p["title"], "abstract"], "revision": int(snap.loc[p["title"], "revision"])}
                    for p in call["passages"]]
        sent = {}
        resolver.client, resolver.search = LoggedReply(call["reply"], sent), (lambda t, c, k, p=passages: p)
        resolver.cache.clear()
        rec = resolver.resolve(call["term"], call["context"])
        best = _candidates(linker, call, passages)
        if sent.get("hash") != call["hash"] and not _tied(best):
            bad_prompts.append(call["term"])
        if rec["path"] == "agent" and rec["outcome"] == "esco_skill":
            placed.append(best[rec["uri"]])
        row = stored.get((call["term"], call["context"]))
        if row is not None and (rec["outcome"], rec["uri"] if rec["uri"] else None, rec["path"]) != (
                row.outcome, row.uri if isinstance(row.uri, str) else None, row.path):
            bad_records.append(call["term"])
    return bad_prompts, bad_records, placed


def _candidates(linker, call, passages):
    """The candidate skills and similarities, one more per list than shown, to see ties at the cut-off."""
    best = dict(linker.top(call["term"], 6))
    for p in passages:
        gloss = f"{p['title']}. {p.get('description') or ''}. {(p['abstract'] or '')[:200]}"
        for u, sim in linker.top(gloss, 4):
            best[u] = max(best.get(u, 0.0), sim)
    return best


def _tied(best):
    """A rebuilt prompt may differ only where candidate skills' similarities are within 1e-4 of each other."""
    sims = sorted(best.values(), reverse=True)
    return any(abs(a - b) <= TOL for a, b in zip(sims, sims[1:]))


@pytest.mark.models
def test_tier3b_agent_u_prompts_rebuilt_from_the_exported_articles_give_the_stored_resolutions(fx):
    bad_prompts, bad_records, _ = replay_resolutions(fx)
    assert bad_prompts == [], f"{len(bad_prompts)} prompts differ from the study's, e.g. {bad_prompts[:5]}"
    assert bad_records == [], f"{len(bad_records)} resolutions differ from the study's, e.g. {bad_records[:5]}"


@pytest.mark.models
def test_tier3b_fails_when_the_placement_threshold_is_raised_above_the_lowest_placement(fx):
    _, _, placed = replay_resolutions(fx)
    _, bad_records, _ = replay_resolutions(fx, placement_floor=min(placed) + 1e-3)
    assert bad_records, "raising the placement threshold changed no stored resolution"
