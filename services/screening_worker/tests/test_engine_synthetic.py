"""Explicitly synthetic unit tests for LiveScreeningEngine (injected ML/LLM/KB fakes).

These tests verify scoring equations, nesting, max-credit decomposition, source
quote translation, budget limits, rejected quotes, not_needed, and partial states
without claiming live model execution.
"""

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.contract import (
    build_candidate_source,
    build_job_source,
    validate_screening_result,
)
from services.screening_worker.engine import LiveScreeningEngine
from services.screening_worker.llm_client import LLMError, RunScopedLLMClient
from services.screening_worker.vendor_wscr import EscoGraph, Span


class SyntheticExtractor:
    def __init__(self, terms_by_substring: list[str]):
        self.terms = terms_by_substring

    def extract(self, texts: list[str]) -> list[list[Span]]:
        out = []
        for text in texts:
            spans = []
            for term in self.terms:
                pos = text.find(term)
                if pos >= 0:
                    spans.append(Span(pos, pos + len(term), text[pos : pos + len(term)], "skill"))
            out.append(sorted(spans, key=lambda s: (s.start, s.end)))
        return out


class SyntheticLinker:
    resolved_revision = "synthetic-test-rev"

    def __init__(self, link_map: dict[str, tuple[str | None, float]], top_map: dict[str, list]):
        self.link_map = link_map
        self.top_map = top_map

    def link(self, phrases: list[str]) -> list[tuple[str | None, float]]:
        return [self.link_map.get(p, (None, 0.2)) for p in phrases]

    def top(self, phrase: str, k: int = 5) -> list[tuple[str, float]]:
        for key, vals in self.top_map.items():
            if key.lower() in phrase.lower():
                return vals[:k]
        return []

    def link_occupation(self, job_title: str) -> tuple[str | None, float | None]:
        return ("occ:dev", 0.9) if job_title else (None, None)


class SyntheticLLM:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def new_run_budget(self, max_calls: int) -> RunScopedLLMClient:
        return RunScopedLLMClient(self, max_calls=max_calls)

    def json_call(
        self,
        system: str,
        user: str,
        schema: dict,
        *,
        name: str = "reply",
        max_tokens: int = 200,
    ):
        self.calls += 1
        return self.handler(name, user, self.calls)


def _synthetic_graph() -> EscoGraph:
    skills = [
        {
            "uri": "s:py",
            "preferred_label": "Python",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Python programming",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:lang"],
            "broader_skills": [],
            "narrower_skills": [],
            "essential_skills": [],
            "optional_skills": [],
        },
        {
            "uri": "s:sql",
            "preferred_label": "SQL",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Structured query language",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:db"],
            "broader_skills": [],
            "narrower_skills": ["s:sqlite"],
            "essential_skills": [],
            "optional_skills": [],
        },
        {
            "uri": "s:sqlite",
            "preferred_label": "SQLite",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Embedded SQL DB",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:db"],
            "broader_skills": ["s:sql"],
            "narrower_skills": [],
            "essential_skills": [],
            "optional_skills": [],
        },
        {
            "uri": "s:django",
            "preferred_label": "Django",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Python web framework",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:lang"],
            "broader_skills": [],
            "narrower_skills": [],
            "essential_skills": [],
            "optional_skills": [],
        },
    ]
    return EscoGraph(skills, [], [])


def _synthetic_pair():
    profile = {
        "_id": "000000000000000000000002",
        "user_id": "000000000000000000000001",
        "career": {
            "headline": "Engineer",
            "skills": ["Python"],
            "resumeId": "000000000000000000000003",
        },
        "sections": [],
    }
    resume = {
        "_id": "000000000000000000000003",
        "user_id": "000000000000000000000001",
        "text_status": "done",
        "text": "Built   web APIs in Python and stored data with DuckDBEngine.",
        "deleted_at": None,
    }
    job = {
        "_id": "000000000000000000000004",
        "title": "Backend Engineer",
        "description": "Requirements:\nPython and SQL.\nNice to have:\nDjango.",
        "status": "open",
        "skills": [],
    }
    return build_candidate_source(profile, resume), build_job_source(job)


def test_synthetic_full_b_bu_bt_btu_contributions_and_quote_normalization():
    cand_src, job_src = _synthetic_pair()
    graph = _synthetic_graph()
    extractor = SyntheticExtractor(["Python", "SQL", "Django", "DuckDBEngine"])
    linker = SyntheticLinker(
        link_map={
            "Python": ("s:py", 0.95),
            "SQL": ("s:sql", 0.95),
            "Django": ("s:django", 0.90),
            "DuckDBEngine": (None, 0.30),  # unlinked -> triggers Stage U
        },
        top_map={"DuckDBEngine": [("s:sql", 0.72)], "SQL": [("s:sql", 0.72)]},
    )

    def kb_search(term, ctx, k):
        return [
            {
                "title": "SQLite",
                "description": "SQL DB",
                "abstract": "SQL database engine",
                "revision": 42,
            }
        ]

    def llm_handler(name, user, idx):
        if name == "resolution":
            reply = {
                "outcome": "esco_skill",
                "esco_id": "s0",
                "passage_id": "p0",
                "confidence": "high",
            }
            return reply, f"c-u-{idx}"
        # Inference for Django (sibling of Python in g:lang): return single-space quote
        # that matches multi-space text in resume -> must store exact original substring!
        return {
            "supported": True,
            "evidence_id": "e0",
            "quote": "Built web APIs in Python",
            "confidence": "high",
        }, f"c-t-{idx}"

    llm = SyntheticLLM(llm_handler)
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic-llm", max_calls_per_run=10),
        extractor=extractor,
        linker=linker,
        esco_graph=graph,
        llm_client=llm,
        knowledge_search=kb_search,
    )
    res = engine.screen_pair(cand_src, job_src, job_title="Backend Engineer")
    validate_screening_result(res, cand_src["sources"] + [job_src])

    # Weights: Python=1.0, SQL=1.0, Django=0.5 -> denominator = 2.5
    # B: Python=1.0 -> 1.0 / 2.5 = 0.4
    # BU: Python=1.0, SQL=1.0 (via U) -> 2.0 / 2.5 = 0.8
    # BT: Python=1.0, Django=0.5 (via T_base) -> (1.0 + 0.5*0.5) / 2.5 = 0.5
    # BTU: Python=1.0, SQL=1.0, Django=0.5 -> (1.0 + 1.0 + 0.25) / 2.5 = 0.9
    assert abs(res["configurations"]["B"]["score"] - 0.4) < 1e-6
    assert abs(res["configurations"]["BU"]["score"] - 0.8) < 1e-6
    assert abs(res["configurations"]["BT"]["score"] - 0.5) < 1e-6
    assert abs(res["configurations"]["BTU"]["score"] - 0.9) < 1e-6
    assert res["configurations"]["B"]["advances"] is True

    # Exact original multi-space substring preserved (not model's collapsed whitespace)
    t_ev = [e for e in res["evidence"] if e["origin"] == "T_base" and e["status"] == "accepted"]
    assert len(t_ev) == 1
    assert t_ev[0]["source"]["quote"] == "Built   web APIs in Python"
    assert t_ev[0]["source"]["source_kind"] == "resume"
    assert t_ev[0]["call_id"] is not None


def test_synthetic_partial_when_llm_and_kb_unavailable():
    cand_src, job_src = _synthetic_pair()
    graph = _synthetic_graph()
    extractor = SyntheticExtractor(["Python", "SQL", "Django", "DuckDBEngine"])
    linker = SyntheticLinker(
        link_map={
            "Python": ("s:py", 0.95),
            "SQL": ("s:sql", 0.95),
            "Django": ("s:django", 0.90),
            "DuckDBEngine": (None, 0.30),
        },
        top_map={},
    )
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=extractor,
        linker=linker,
        esco_graph=graph,
        llm_client=None,
        knowledge_search=None,
    )
    caps = engine.preflight()
    assert caps["worker_status"] == "partial"
    assert caps["stages"]["B"]["status"] == "ready"
    assert caps["stages"]["U"]["status"] == "unavailable"
    assert caps["stages"]["T"]["status"] == "unavailable"

    res = engine.screen_pair(cand_src, job_src, job_title="Backend Engineer")
    validate_screening_result(res, cand_src["sources"] + [job_src])
    assert res["configurations"]["B"]["status"] == "ready"
    unavail = {"status": "unavailable", "score": None, "advances": None}
    assert res["configurations"]["BU"] == unavail
    assert res["configurations"]["BT"] == unavail
    assert res["configurations"]["BTU"] == unavail


def test_synthetic_rejected_quote_and_budget_exceeded_never_credited():
    cand_src, job_src = _synthetic_pair()
    graph = _synthetic_graph()
    extractor = SyntheticExtractor(["Python", "Django"])
    linker = SyntheticLinker(
        link_map={"Python": ("s:py", 0.95), "Django": ("s:django", 0.90)},
        top_map={},
    )

    def bad_quote_llm(name, user, idx):
        return {
            "supported": True,
            "evidence_id": "e0",
            "quote": "FABRICATED QUOTE NOT IN RESUME",
            "confidence": "high",
        }, f"c-{idx}"

    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic-llm", max_calls_per_run=5),
        extractor=extractor,
        linker=linker,
        esco_graph=graph,
        llm_client=SyntheticLLM(bad_quote_llm),
        knowledge_search=lambda t, c, k: [],
    )
    res = engine.screen_pair(cand_src, job_src)
    validate_screening_result(res, cand_src["sources"] + [job_src])
    rejected = [e for e in res["evidence"] if e["status"] == "rejected_quote"]
    assert len(rejected) == 1
    assert rejected[0]["credit"] == 0.0
    assert rejected[0]["source"] is None
    # U was not_needed (no unlinked terms), T_both not_needed (no resolved skills)
    assert res["stages"]["U"]["status"] == "not_needed"
    assert res["stages"]["T_both"]["status"] == "not_needed"

    # Budget exceeded (max_calls_per_run=0) marks T_base budget_exceeded and BT/BTU unavailable
    engine_budget = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic-llm", max_calls_per_run=0),
        extractor=extractor,
        linker=linker,
        esco_graph=graph,
        llm_client=SyntheticLLM(bad_quote_llm),
        knowledge_search=lambda t, c, k: [],
    )
    res_b = engine_budget.screen_pair(cand_src, job_src)
    validate_screening_result(res_b, cand_src["sources"] + [job_src])
    assert res_b["stages"]["T_base"]["status"] == "budget_exceeded"
    assert res_b["configurations"]["BT"]["status"] == "unavailable"


def test_synthetic_zero_requirements_marks_all_unscorable_with_zero_llm_calls():
    cand_src, job_src = _synthetic_pair()
    graph = _synthetic_graph()
    llm = SyntheticLLM(lambda n, u, i: (_ for _ in ()).throw(LLMError("should_not_call")))
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic-llm"),
        extractor=SyntheticExtractor([]),
        linker=SyntheticLinker({}, {}),
        esco_graph=graph,
        llm_client=llm,
        knowledge_search=lambda t, c, k: [],
    )
    res = engine.screen_pair(cand_src, job_src)
    validate_screening_result(res, cand_src["sources"] + [job_src])
    assert llm.calls == 0
    unscorable = {"status": "unscorable", "score": None, "advances": None}
    for cfg in ("B", "BU", "BT", "BTU"):
        assert res["configurations"][cfg] == unscorable
