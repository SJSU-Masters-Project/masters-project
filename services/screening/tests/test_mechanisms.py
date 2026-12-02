"""Mechanism guardrails with stand-in models, and the nesting of the four evidence sets (carried over from the
study's tests)."""
import random

import pandas as pd

from screening.mechanisms import Inferrer, TermResolver, find_quote, normalize
from screening.pipeline import check_nesting, evidence_sets


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def json(self, system, user, schema, name="reply", max_tokens=400):
        self.calls += 1
        return dict(self.reply)


class FakeLinker:
    def top(self, phrase, k=5):
        if phrase.startswith("SQLite."):  # a passage gloss
            return [("u_sql", 0.71)][:k]
        return [("u_spine_anim", 0.62), ("u_anatomy", 0.40)][:k]


ESCO = pd.DataFrame({"uri": ["u_spine_anim", "u_anatomy", "u_css", "u_sql"],
                     "preferred_label": ["2D animation", "anatomy", "CSS", "SQL"],
                     "alt_labels": [[], [], ["cascading style sheets"], []], "hidden_labels": [[], [], [], []],
                     "description": ["animate", "body", "styles", "query language"]})
PASSAGES = [{"title": "Spine (software)", "abstract": "Spine is 2D skeletal animation software.", "revision": 7}]


def resolver(reply, passages=PASSAGES):
    return TermResolver(FakeLinker(), ESCO, FakeClient(reply), lambda q, ctx, k: passages)


def test_cheap_paths_run_before_the_agent():
    r = resolver({})
    assert r.resolve("CSS3", "Built pages with CSS3")["path"] == "version"
    assert r.resolve("Cascading Style Sheets", "")["uri"] == "u_css"
    assert r.client.calls == 0


def test_agent_placement_needs_citation_and_shown_candidate():
    ok = resolver({"outcome": "esco_skill", "esco_id": "s0", "passage_id": "p0", "confidence": "high"})
    assert ok.resolve("Spine", "Rigged characters in Spine")["uri"] == "u_spine_anim"
    no_cite = resolver({"outcome": "esco_skill", "esco_id": "s0", "passage_id": None, "confidence": "high"})
    assert no_cite.resolve("Spine", "x")["outcome"] == "unresolvable"
    below_floor = resolver({"outcome": "esco_skill", "esco_id": "s1", "passage_id": "p0", "confidence": "high"})
    assert below_floor.resolve("Spine", "x")["path"] == "placement_rejected"
    invented = resolver({"outcome": "esco_skill", "esco_id": "s9", "passage_id": "p0", "confidence": "high"})
    assert invented.resolve("Spine", "x")["outcome"] == "unresolvable"
    assert resolver({}, passages=[]).resolve("Zorbix", "x")["path"] == "no_passages"


class FakeGraph:
    label = {"req": "distributed systems", "held": "load balancing"}
    description = {"req": "", "held": ""}

    def licence(self, required, held, occupation=None):
        return "sibling" if held == "held" else None


RESUME = "Scaled the API to handle  50,000 requests a second with load balancing."


def test_inference_needs_licence_and_verbatim_quote():
    good = Inferrer(FakeGraph(), FakeClient({"supported": True, "evidence_id": "e0",
                                             "quote": "handle 50,000 requests a second", "confidence": "high"}))
    rec = good.infer(RESUME, "req", {"held": "load balancing"})
    assert rec["status"] == "inferred" and RESUME[rec["quote_start"]:rec["quote_end"]].startswith("handle")
    invented = Inferrer(FakeGraph(), FakeClient({"supported": True, "evidence_id": "e0",
                                                 "quote": "designed a consensus protocol", "confidence": "high"}))
    assert invented.infer(RESUME, "req", {"other": "x"}) is None and invented.client.calls == 0  # nothing licensed, no call
    assert invented.infer(RESUME, "req", {"held": "load balancing"})["status"] == "rejected_quote"


def test_evidence_sets_nest_and_a_recomputed_resolution_breaks_them():
    rng = random.Random(0)
    uris = [f"s{i}" for i in range(10)]
    for _ in range(2000):
        base = {u: 1.0 for u in rng.sample(uris, rng.randint(0, 4))}
        resolved = set(rng.sample(uris, rng.randint(0, 3)))
        inf_b, inf_both = rng.sample(uris, rng.randint(0, 3)), rng.sample(uris, rng.randint(0, 3))
        assert check_nesting(evidence_sets(base, resolved, inf_b, inf_both, rng.choice([0.25, 0.5])))
    sets = evidence_sets({}, {"s1", "s2"}, [], [], 0.5)
    sets["BTU"] = evidence_sets({}, {"s1"}, [], [], 0.5)["BTU"]  # resolution recomputed and changed in B+T+U
    assert not check_nesting(sets)


def test_quote_and_normalize():
    assert find_quote("a  b\nc", "a b c") == (0, 6)
    assert find_quote("abc", "") is None
    assert normalize("  (Python 3). ") == "python 3"


def test_resolution_records_share_one_confidence_type():
    r = resolver({"outcome": "esco_skill", "esco_id": "s0", "passage_id": "p0", "confidence": "medium"})
    recs = [r.resolve("CSS3", "Built pages with CSS3"), r.resolve("Spine", "Rigged characters in Spine")]
    assert all(isinstance(x["confidence"], str) for x in recs)
    import io

    pd.DataFrame(recs).to_parquet(io.BytesIO())  # mixed types would fail here


def test_passages_add_candidates_the_term_alone_would_miss():
    sqlite = [{"title": "SQLite", "description": "relational database engine", "abstract": "SQLite is a database.",
               "revision": 3}]
    seen = {}

    class Recorder(FakeClient):
        def json(self, system, user, schema, name="reply", max_tokens=400):
            seen["ids"] = schema["properties"]["esco_id"]["enum"]
            seen["user"] = user
            return {"outcome": "esco_skill", "esco_id": "s0", "passage_id": "p0", "confidence": "high"}
    r = TermResolver(FakeLinker(), ESCO, Recorder({}), lambda q, ctx, k: sqlite)
    out = r.resolve("SQLite", "Stored app data in SQLite.")
    assert "SQL: query language" in seen["user"] and out["outcome"] == "esco_skill" and out["uri"] == "u_sql"
    off = TermResolver(FakeLinker(), ESCO, Recorder({}), lambda q, ctx, k: sqlite, passage_candidates=0)
    off.resolve("SQLite", "Stored app data in SQLite.")
    assert "SQL: query language" not in seen["user"]


def test_empty_model_reply_is_an_llm_error(tmp_path):
    import pytest

    from screening.llm import Client, LLMError
    c = Client("m", log_path=tmp_path / "log.jsonl")
    c._post = lambda body, path="chat/completions": {"choices": [{"message": {"content": None}}]}
    with pytest.raises(LLMError):
        c.json("s", "u", {"type": "object"})
    assert c.usage["failures"] == 1 and "TypeError" in (tmp_path / "log.jsonl").read_text()
