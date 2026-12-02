"""Explicitly synthetic unit tests for LiveScreeningEngine (injected ML/LLM/KB fakes).

These tests verify scoring equations, nesting, max-credit decomposition, source
quote translation, budget limits, rejected quotes, not_needed, and partial states
without claiming live model execution.
"""

import pytest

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
    # The SQL resolution changes no licensed evidence for Django: T_both asks
    # exactly the T_base question and must reuse its answer and call identity.
    both_ev = [e for e in res["evidence"] if e["origin"] == "T_both"]
    assert both_ev[0]["call_id"] == t_ev[0]["call_id"]
    assert llm.calls == 3  # U, shared Django T, and a new SQL T_both question
    assert res["provenance"]["llm"]["inference_cache"] == {"hits": 1, "misses": 2}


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


@pytest.mark.parametrize("term,path", [("sql", "alias"), ("SQL 3.0", "version")])
def test_synthetic_cheap_u_resolves_without_llm_or_knowledge(term, path):
    _, job_src = _synthetic_pair()
    # Keep the term unlinked even though the cheap ESCO alias/version map knows it.
    profile = {"_id": "p", "user_id": "u", "career": {"resumeId": "r"}, "sections": []}
    resume = {"_id": "r", "user_id": "u", "text_status": "done", "text": term}
    cand_src = build_candidate_source(profile, resume)
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=SyntheticExtractor([term, "Python", "SQL", "Django"]),
        linker=SyntheticLinker(
            {"Python": ("s:py", 0.9), "SQL": ("s:sql", 0.9), "Django": ("s:django", 0.9)}, {}
        ),
        esco_graph=_synthetic_graph(),
    )
    result = engine.screen_pair(cand_src, job_src)
    assert result["stages"]["U"]["status"] == "ready"
    evidence = [e for e in result["evidence"] if e["origin"] == "U"]
    assert len(evidence) == 1
    assert evidence[0]["relation"] == path
    assert evidence[0]["status"] == "accepted"
    assert evidence[0]["call_id"] is None
    assert evidence[0]["source"]["quote"] == term
    assert result["configurations"]["BU"]["score"] == 0.4


def test_synthetic_unresolved_u_stays_unavailable_after_offline_cheap_success():
    cand_src, job_src = _synthetic_pair()
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=SyntheticExtractor(["Python", "SQL", "Django", "DuckDBEngine"]),
        linker=SyntheticLinker({"SQL": ("s:sql", 0.9), "Django": ("s:django", 0.9)}, {}),
        esco_graph=_synthetic_graph(),
    )
    result = engine.screen_pair(cand_src, job_src)
    accepted = [e for e in result["evidence"] if e["origin"] == "U" and e["status"] == "accepted"]
    assert accepted and all(e["uri"] == "s:py" for e in accepted)
    assert result["stages"]["U"]["status"] == "unavailable"
    assert result["configurations"]["BU"]["score"] is None
    assert result["stages"]["T_both"]["status"] == "unavailable"


@pytest.mark.parametrize("missing", ["occupations.jsonl", "groups.jsonl"])
def test_preflight_b_requires_all_esco_files_needed_by_loader(tmp_path, missing):
    for name in ("skills.jsonl", "occupations.jsonl", "groups.jsonl"):
        if name != missing:
            (tmp_path / name).write_text("")
    engine = LiveScreeningEngine(
        ScreeningConfig(esco_dir=str(tmp_path)),
        extractor=SyntheticExtractor([]),
        linker=SyntheticLinker({}, {}),
    )
    assert engine.preflight()["stages"]["B"]["status"] == "unavailable"


class SyntheticFenceLost(RuntimeError):
    pass


def test_synthetic_fence_is_checked_before_u_knowledge_lookup():
    cand_src, job_src = _synthetic_pair()
    searches = []
    u_progress = []

    def progress(event):
        if event["stage"] == "U":
            u_progress.append(event)
            if len(u_progress) == 2:
                raise SyntheticFenceLost()

    llm = SyntheticLLM(lambda n, u, i: ({"outcome": "unresolvable", "passage_id": "p0"}, "c"))
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"),
        progress_callback=progress,
        extractor=SyntheticExtractor(["Python", "SQL", "DuckDBEngine"]),
        linker=SyntheticLinker({"Python": ("s:py", 0.9), "SQL": ("s:sql", 0.9)}, {}),
        esco_graph=_synthetic_graph(),
        llm_client=llm,
        knowledge_search=lambda *args: searches.append(args) or [{"title": "DB", "revision": 1}],
    )
    with pytest.raises(SyntheticFenceLost):
        engine.screen_pair(cand_src, job_src)
    assert searches == []
    assert llm.calls == 0


def test_synthetic_fence_loss_after_u_lookup_prevents_model_call():
    cand_src, job_src = _synthetic_pair()
    lost = False

    def lookup(*args):
        nonlocal lost
        lost = True
        return [{"title": "DB", "revision": 1}]

    def progress(event):
        if lost:
            raise SyntheticFenceLost()

    llm = SyntheticLLM(lambda n, u, i: ({"outcome": "unresolvable", "passage_id": "p0"}, "c"))
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"),
        progress_callback=progress,
        extractor=SyntheticExtractor(["Python", "SQL", "DuckDBEngine"]),
        linker=SyntheticLinker({"Python": ("s:py", 0.9), "SQL": ("s:sql", 0.9)}, {}),
        esco_graph=_synthetic_graph(),
        llm_client=llm,
        knowledge_search=lookup,
    )
    with pytest.raises(SyntheticFenceLost):
        engine.screen_pair(cand_src, job_src)
    assert llm.calls == 0


def test_synthetic_fence_loss_between_t_calls_stops_next_requirement():
    cand_src, job_src = _synthetic_pair()
    graph = _synthetic_graph()
    graph.groups["s:sql"].add("g:lang")  # Python now licenses both SQL and Django
    llm = SyntheticLLM(lambda n, u, i: ({"supported": False}, f"c-{i}"))

    def progress(event):
        if llm.calls:
            raise SyntheticFenceLost()

    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"),
        progress_callback=progress,
        extractor=SyntheticExtractor(["Python", "SQL", "Django"]),
        linker=SyntheticLinker(
            {"Python": ("s:py", 0.9), "SQL": ("s:sql", 0.9), "Django": ("s:django", 0.9)}, {}
        ),
        esco_graph=graph,
        llm_client=llm,
    )
    with pytest.raises(SyntheticFenceLost):
        engine.screen_pair(cand_src, job_src)
    assert llm.calls == 1


def test_synthetic_model_identities_never_claim_verified_pins_for_doubles():
    cand_src, job_src = _synthetic_pair()
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=SyntheticExtractor([]),
        linker=SyntheticLinker({}, {}),
        esco_graph=_synthetic_graph(),
    )
    result = engine.screen_pair(cand_src, job_src)
    assert result["provenance"]["minilm"]["verified"] is False
    assert result["provenance"]["minilm"]["revision"] is None
    assert result["provenance"]["taggers"]["skill"]["verified"] is False


def test_synthetic_model_identity_provenance_retains_verified_manifest_only():
    cand_src, job_src = _synthetic_pair()
    extractor, linker = SyntheticExtractor([]), SyntheticLinker({}, {})
    identity = {
        "checkpoint": "owner/model",
        "revision": "pinned",
        "verified": True,
        "asset_sha256": {"config.json": "a" * 64},
        "local_path": "/private/model",
    }
    linker.identity = identity
    extractor.provenance = {"skill": identity, "knowledge": identity}
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=extractor,
        linker=linker,
        esco_graph=_synthetic_graph(),
    )
    provenance = engine.screen_pair(cand_src, job_src)["provenance"]
    for model in (provenance["minilm"], *provenance["taggers"].values()):
        assert model == {
            "checkpoint": "owner/model",
            "revision": "pinned",
            "verified": True,
            "asset_sha256": {"config.json": "a" * 64},
        }


def test_synthetic_nonboolean_supported_never_creates_inference_credit():
    cand_src, job_src = _synthetic_pair()
    llm = SyntheticLLM(
        lambda n, u, i: (
            {
                "supported": "false",
                "evidence_id": "e0",
                "quote": "Python",
            },
            "bad-boolean",
        )
    )
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"),
        extractor=SyntheticExtractor(["Python", "Django"]),
        linker=SyntheticLinker({"Python": ("s:py", 0.9), "Django": ("s:django", 0.9)}, {}),
        esco_graph=_synthetic_graph(),
        llm_client=llm,
    )
    result = engine.screen_pair(cand_src, job_src)
    assert not [
        e for e in result["evidence"] if e["origin"].startswith("T") and e["status"] == "accepted"
    ]
    assert result["configurations"]["BT"]["score"] is None
    assert result["stages"]["T_base"]["status"] == "model_error"


@pytest.mark.parametrize("change", ["held_text", "occupation", "source", "model", "schema"])
def test_synthetic_inference_cache_binds_prompt_and_context(change, monkeypatch):
    from dataclasses import replace

    from services.screening_worker import engine as engine_module

    llm = SyntheticLLM(lambda n, u, i: ({"supported": False}, f"c-{i}"))
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"), esco_graph=_synthetic_graph()
    )
    budget = llm.new_run_budget(10)
    cache, stats = {}, {"hits": 0, "misses": 0}
    arguments = dict(
        resume_text="Built with Python.",
        requirement="s:django",
        held_map={"s:py": "Python"},
        licensed=[("s:py", "sibling")],
        run_llm=budget,
        occupation_uri="occ:dev",
        origin="T_base",
        cache=cache,
        cache_stats=stats,
    )
    first = engine._infer_one_requirement(**arguments)
    assert engine._infer_one_requirement(**arguments)["call_id"] == first["call_id"]
    if change == "held_text":
        arguments["held_map"] = {"s:py": "Python programming"}
    elif change == "occupation":
        arguments["occupation_uri"] = "occ:other"
    elif change == "source":
        arguments["resume_text"] += " Different current input."
    elif change == "model":
        engine.config = replace(engine.config, llm_model="different-model")
    else:
        monkeypatch.setattr(engine_module, "SCHEMA_VERSION", "screening.future")
    changed = engine._infer_one_requirement(**arguments)
    assert changed["call_id"] != first["call_id"]
    assert llm.calls == 2
    assert stats == {"hits": 1, "misses": 2}


def test_synthetic_inference_cache_never_survives_screen_pair_run():
    cand_src, job_src = _synthetic_pair()
    llm = SyntheticLLM(lambda n, u, i: ({"supported": False}, f"c-{i}"))
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"),
        extractor=SyntheticExtractor(["Python", "Django"]),
        linker=SyntheticLinker({"Python": ("s:py", 0.9), "Django": ("s:django", 0.9)}, {}),
        esco_graph=_synthetic_graph(),
        llm_client=llm,
    )
    first = engine.screen_pair(cand_src, job_src)
    second = engine.screen_pair(cand_src, job_src)
    assert first["evidence"][-1]["call_id"] != second["evidence"][-1]["call_id"]
    assert llm.calls == 2
    assert second["provenance"]["llm"]["inference_cache"] == {"hits": 0, "misses": 1}


def test_synthetic_identical_failed_inference_is_not_retried_in_same_run():
    def unavailable_model(name, user, index):
        raise LLMError("synthetic outage")

    llm = SyntheticLLM(unavailable_model)
    engine = LiveScreeningEngine(
        ScreeningConfig(llm_model="synthetic"), esco_graph=_synthetic_graph()
    )
    cache, stats = {}, {"hits": 0, "misses": 0}
    arguments = dict(
        resume_text="Python",
        requirement="s:django",
        held_map={"s:py": "Python"},
        licensed=[("s:py", "sibling")],
        run_llm=llm.new_run_budget(10),
        occupation_uri=None,
        origin="T_base",
        cache=cache,
        cache_stats=stats,
    )
    assert engine._infer_one_requirement(**arguments)["status"] == "model_error"
    assert engine._infer_one_requirement(**arguments)["status"] == "model_error"
    assert llm.calls == 1
