"""Live B/U/T screening engine implementing the screening.v1 contract.

Public interface:
  - LiveScreeningEngine.from_env(progress_callback=None)
  - engine.preflight() -> safe capabilities dict
  - engine.screen_pair(candidate_source, job_source, *, job_title="", trace_id=None) -> dict

Every returned result is strictly verified with `validate_screening_result` before
leaving this module. Missing LLM or Wikipedia knowledge assets produce explicit
`unavailable` / `partial` states — never silent frozen-score fallback.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.contract import (
    CONFIG_ORIGINS,
    CONFIG_STAGES,
    CONFIGURATIONS,
    OMEGA,
    SCHEMA_VERSION,
    THRESHOLD,
    configuration_result,
    validate_screening_result,
)
from services.screening_worker.llm_client import (
    BudgetExceededError,
    LLMError,
    OpenAICompatibleClient,
)
from services.screening_worker.models import (
    DualJobBERTExtractor,
    MiniLMEscoLinker,
    load_esco_assets,
)
from services.screening_worker.vendor_wscr import (
    LINKER_THRESHOLD,
    OCCUPATION_THRESHOLD,
    OPTIONAL_WEIGHT,
    OUTCOMES,
    PASSAGE_CANDIDATES,
    PLACEMENT_FLOOR,
    T_SYSTEM,
    U_CANDIDATE_SKILLS,
    U_SYSTEM,
    U_TOP_K_PASSAGES,
    cheap_alias_lookup,
    check_knowledge_db,
    context_of,
    find_quote,
    normalize,
    requirements_with_mentions,
    search_knowledge_in_context,
    t_schema,
    u_schema,
)


def _source_quote(source: dict, start: int, end: int) -> dict:
    return {
        "source_kind": source["kind"],
        "source_id": str(source["source_id"]),
        "text_sha256": source["text_sha256"],
        "quote": source["text"][start:end],
        "start": int(start),
        "end": int(end),
    }


def _find_quote_in_sources(candidate_sources: list[dict], quote: str) -> dict | None:
    """Locate `quote` in candidate sources (resume first), returning exact original text."""
    for src in candidate_sources:
        span = find_quote(src["text"], quote)
        if span is not None:
            return _source_quote(src, span[0], span[1])
    return None


def _public_model_identity(identity: dict | None) -> dict:
    """Publish verified asset identities without local runtime configuration."""
    identity = identity or {}
    return {
        "checkpoint": identity.get("checkpoint"),
        "revision": identity.get("revision"),
        "verified": identity.get("verified") is True,
        "asset_sha256": dict(identity.get("asset_sha256") or {}),
    }


class LiveScreeningEngine:
    """Actual current-input B/U/T screening engine."""

    def __init__(
        self,
        config: ScreeningConfig,
        *,
        progress_callback: Callable[[dict], None] | None = None,
        extractor: Any = None,
        linker: Any = None,
        esco_graph: Any = None,
        esco_provenance: dict | None = None,
        llm_client: Any = None,
        knowledge_search: Callable[[str, str, int], list[dict]] | None = None,
    ):
        self.config = config
        self.progress_callback = progress_callback
        self._extractor = extractor
        self._linker = linker
        self._esco_graph = esco_graph
        self._esco_provenance = esco_provenance or {}
        self._llm_client = llm_client
        self._knowledge_search = knowledge_search
        self._loaded_assets = False

    @classmethod
    def from_env(
        cls, *, progress_callback: Callable[[dict], None] | None = None
    ) -> "LiveScreeningEngine":
        return cls(ScreeningConfig.from_env(), progress_callback=progress_callback)

    def _emit_progress(self, stage: str, detail: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback({"stage": stage, "detail": detail})

    def preflight(self) -> dict:
        """Check local asset & runtime availability without leaking paths or secrets."""
        # Stage B check: ESCO skills + JobBERT taggers + MiniLM (or injected components)
        b_ok = True
        b_reason = None
        if self._extractor is None:
            if not self.config.tagger_dir:
                b_ok, b_reason = False, "tagger_dir_unconfigured"
            else:
                tdir = Path(self.config.tagger_dir)
                if not (
                    (tdir / "jobbert_skill_extraction").is_dir()
                    and (tdir / "jobbert_knowledge_extraction").is_dir()
                ):
                    b_ok, b_reason = False, "tagger_models_missing"

        if b_ok and (self._esco_graph is None or self._linker is None):
            if not self.config.esco_dir:
                b_ok, b_reason = False, "esco_dir_unconfigured"
            else:
                for name in ("skills", "occupations", "groups"):
                    if not (Path(self.config.esco_dir) / f"{name}.jsonl").is_file():
                        b_ok, b_reason = False, f"esco_{name}_missing"
                        break

        if b_ok and self._linker is None and self.config.minilm_path:
            if not Path(self.config.minilm_path).is_dir():
                b_ok, b_reason = False, "minilm_path_missing"

        # LLM availability check (for U and T)
        llm_ok = self._llm_client is not None or bool(
            self.config.llm_base_url and self.config.llm_model
        )
        llm_reason = None if llm_ok else "llm_endpoint_unconfigured"

        # Knowledge DB availability check (for U)
        if self._knowledge_search is not None:
            kb_ok, kb_reason = True, None
        elif not self.config.knowledge_db:
            kb_ok, kb_reason = False, "knowledge_db_unconfigured"
        else:
            kb_ok, kb_reason = check_knowledge_db(self.config.knowledge_db)

        # ESCO graph files (occupations + groups) for T
        t_esco_ok = self._esco_graph is not None or bool(
            self.config.esco_dir
            and (Path(self.config.esco_dir) / "occupations.jsonl").is_file()
            and (Path(self.config.esco_dir) / "groups.jsonl").is_file()
        )

        # Stage U status
        if not b_ok:
            u_stage = {"status": "unavailable", "reason": "stage_b_unavailable"}
        elif not llm_ok and not kb_ok:
            u_stage = {"status": "unavailable", "reason": "llm_and_knowledge_unavailable"}
        elif not llm_ok:
            u_stage = {"status": "unavailable", "reason": llm_reason}
        elif not kb_ok:
            u_stage = {"status": "unavailable", "reason": kb_reason}
        else:
            u_stage = {"status": "ready", "reason": None}

        # Stage T status
        if not b_ok:
            t_stage = {"status": "unavailable", "reason": "stage_b_unavailable"}
        elif not t_esco_ok:
            t_stage = {"status": "unavailable", "reason": "esco_graph_files_missing"}
        elif not llm_ok:
            t_stage = {"status": "unavailable", "reason": llm_reason}
        else:
            t_stage = {"status": "ready", "reason": None}

        b_stage = {"status": "ready" if b_ok else "unavailable", "reason": b_reason}

        if not b_ok:
            worker_status = "unavailable"
        elif u_stage["status"] == "ready" and t_stage["status"] == "ready":
            worker_status = "ready"
        else:
            worker_status = "partial"

        return {
            "schema_version": SCHEMA_VERSION,
            "worker_status": worker_status,
            "stages": {"B": b_stage, "U": u_stage, "T": t_stage},
        }

    def _ensure_loaded(self) -> None:
        if self._loaded_assets:
            return
        if self._esco_graph is None or self._linker is None:
            if not self.config.esco_dir:
                raise RuntimeError("SCREENING_ESCO_DIR is required.")
            skills, _groups, occs, graph, prov = load_esco_assets(Path(self.config.esco_dir))
            if self._esco_graph is None:
                self._esco_graph = graph
            self._esco_provenance = prov
            if self._linker is None:
                self._linker = MiniLMEscoLinker(self.config, skills_rows=skills, occ_rows=occs)
        if self._extractor is None:
            self._extractor = DualJobBERTExtractor(self.config)
        if self._llm_client is None and self.config.llm_base_url and self.config.llm_model:
            self._llm_client = OpenAICompatibleClient(
                base_url=self.config.llm_base_url,
                model=self.config.llm_model,
                api_key=self.config.llm_api_key,
                timeout=self.config.llm_timeout_seconds,
                max_calls=self.config.max_calls_per_run,
            )
        if self._knowledge_search is None and self.config.knowledge_db:
            ok, _ = check_knowledge_db(self.config.knowledge_db)
            if ok:
                db_path = self.config.knowledge_db
                linker = self._linker
                self._knowledge_search = lambda term, ctx, k: search_knowledge_in_context(
                    term, ctx, linker.encode, db_path, k=k
                )
        self._loaded_assets = True

    def screen_pair(
        self,
        candidate_source: dict,
        job_source: dict,
        *,
        job_title: str = "",
        trace_id: str | None = None,
    ) -> dict:
        """Execute live B, U, T_base, and T_both screening on current sources."""
        caps = self.preflight()
        if caps["stages"]["B"]["status"] != "ready":
            raise RuntimeError(f"stage_b_unavailable:{caps['stages']['B']['reason']}")

        self._ensure_loaded()
        cand_sources = list(candidate_source["sources"])
        all_sources = cand_sources + [job_source]

        # ------------------------------------------------------------------
        # Stage B: JobBERT extraction + ESCOX/MiniLM linking + section weights
        # ------------------------------------------------------------------
        self._emit_progress("B", "Extracting and linking job and candidate skills")
        texts_to_extract = [job_source["text"], *(s["text"] for s in cand_sources)]
        extracted = self._extractor.extract(texts_to_extract)
        job_spans = extracted[0]
        cand_spans_by_src = extracted[1:]

        all_phrases = [s.text for s in job_spans] + [
            s.text for spans in cand_spans_by_src for s in spans
        ]
        all_links = self._linker.link(all_phrases) if all_phrases else []
        job_links = all_links[: len(job_spans)]
        cand_links_flat = all_links[len(job_spans) :]

        req_weights, req_mentions_map = requirements_with_mentions(
            job_source["text"],
            [(sp, u) for sp, (u, _sim) in zip(job_spans, job_links, strict=True)],
            optional_weight=OPTIONAL_WEIGHT,
        )

        requirements_out = []
        for uri in sorted(req_weights):
            mentions = [_source_quote(job_source, sp.start, sp.end) for sp in req_mentions_map[uri]]
            requirements_out.append(
                {
                    "uri": uri,
                    "label": self._esco_graph.label.get(uri, uri),
                    "weight": float(req_weights[uri]),
                    "source_mentions": mentions,
                }
            )

        evidence_out: list[dict] = []
        ev_counter = 0

        def _next_eid(prefix: str) -> str:
            nonlocal ev_counter
            ev_counter += 1
            return f"{prefix}-{ev_counter}"

        base_ev: dict[str, float] = {}
        held_base_text: dict[str, str] = {}
        unlinked_cand_spans: list[tuple[dict, Any]] = []

        cursor = 0
        for src, spans in zip(cand_sources, cand_spans_by_src, strict=True):
            for sp in spans:
                uri, _sim = cand_links_flat[cursor]
                cursor += 1
                if uri is not None:
                    base_ev[uri] = 1.0
                    held_base_text.setdefault(uri, sp.text)
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("B"),
                            "origin": "B",
                            "uri": uri,
                            "credit": 1.0,
                            "status": "accepted",
                            "source": _source_quote(src, sp.start, sp.end),
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": None,
                            "knowledge_citation": None,
                        }
                    )
                else:
                    unlinked_cand_spans.append((src, sp))

        stages_out: dict[str, dict] = {
            "B": {"status": "ready", "reason": None},
            "U": {"status": "unavailable", "reason": None},
            "T_base": {"status": "unavailable", "reason": None},
            "T_both": {"status": "unavailable", "reason": None},
        }

        run_llm = (
            self._llm_client.new_run_budget(self.config.max_calls_per_run)
            if self._llm_client is not None
            else None
        )
        # Deliberately pair/run-local: never share replies between source revisions.
        inference_cache: dict[str, dict] = {}
        inference_cache_stats = {"hits": 0, "misses": 0}

        # If there are no job requirements, skip U and T cleanly (no wasted LLM calls)
        if not req_weights:
            stages_out["U"] = {"status": "not_needed", "reason": "no_requirements"}
            stages_out["T_base"] = {"status": "not_needed", "reason": "no_requirements"}
            stages_out["T_both"] = {"status": "not_needed", "reason": "no_requirements"}
            return self._finalize_result(
                all_sources=all_sources,
                candidate_source=candidate_source,
                job_source=job_source,
                job_title=job_title,
                trace_id=trace_id,
                requirements_out=requirements_out,
                req_weights=req_weights,
                evidence_out=evidence_out,
                stages_out=stages_out,
                occupation_uri=None,
                run_llm=run_llm,
                inference_cache_stats=inference_cache_stats,
            )

        # ------------------------------------------------------------------
        # Stage U: Profile-scoped term resolution on unlinked candidate spans
        # ------------------------------------------------------------------
        resolved_uris: set[str] = set()
        resolved_text: dict[str, str] = {}

        if not unlinked_cand_spans:
            stages_out["U"] = {"status": "not_needed", "reason": "no_unlinked_terms"}
        else:
            self._emit_progress("U", f"Resolving {len(unlinked_cand_spans)} unlinked terms")
            u_cache: dict[tuple[str, str], dict] = {}
            u_status = "ready"
            u_reason: str | None = None

            for src, sp in unlinked_cand_spans:
                ctx = context_of(src["text"], sp.start)
                cache_key = (normalize(sp.text), ctx)
                if cache_key not in u_cache:
                    u_cache[cache_key] = self._resolve_one_term(sp.text, ctx, run_llm)
                rec = u_cache[cache_key]
                outcome = rec["outcome"]
                path = rec["path"]

                if path == "unavailable":
                    if u_status == "ready":
                        u_status, u_reason = "unavailable", rec["reason"]
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("U"),
                            "origin": "U",
                            "uri": None,
                            "credit": 0.0,
                            "status": "unavailable",
                            "source": None,
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": None,
                            "knowledge_citation": None,
                        }
                    )
                    continue

                if path == "budget_exceeded":
                    u_status, u_reason = "budget_exceeded", "max_calls_per_run_exceeded"
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("U"),
                            "origin": "U",
                            "uri": None,
                            "credit": 0.0,
                            "status": "budget_exceeded",
                            "source": None,
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": None,
                        }
                    )
                    continue
                if path == "model_error":
                    u_status, u_reason = "model_error", "llm_call_failed"
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("U"),
                            "origin": "U",
                            "uri": None,
                            "credit": 0.0,
                            "status": "model_error",
                            "source": None,
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": None,
                        }
                    )
                    continue

                if outcome == "esco_skill" and rec.get("uri"):
                    uri = rec["uri"]
                    resolved_uris.add(uri)
                    resolved_text.setdefault(uri, sp.text)
                    citation = (
                        {"title": rec["passage"], "revision": rec["revision"]}
                        if rec.get("passage")
                        else None
                    )
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("U"),
                            "origin": "U",
                            "uri": uri,
                            "credit": 1.0,
                            "status": "accepted",
                            "source": _source_quote(src, sp.start, sp.end),
                            "relation": path,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": citation,
                        }
                    )
                else:
                    citation = (
                        {"title": rec["passage"], "revision": rec["revision"]}
                        if rec.get("passage")
                        else None
                    )
                    rej_paths = {"no_citation", "placement_rejected", "no_passages"}
                    ev_status = path if path in rej_paths else outcome
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid("U"),
                            "origin": "U",
                            "uri": None,
                            "credit": 0.0,
                            "status": ev_status,
                            "source": None,
                            "relation": path,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": citation,
                        }
                    )

            stages_out["U"] = {"status": u_status, "reason": u_reason}

        # ------------------------------------------------------------------
        # Stage T: Pair/requirement-scoped unstated-skill inference (T_base & T_both)
        # ------------------------------------------------------------------
        uncovered = sorted(set(req_weights) - set(base_ev))
        occ_uri, _occ_sim = self._linker.link_occupation(job_title)

        def _run_t_context(
            origin: str,
            held_map: dict[str, str],
        ) -> dict:
            if not uncovered:
                return {"status": "not_needed", "reason": "all_requirements_covered_by_base"}
            licensed_tasks: list[tuple[str, list[tuple[str, str]]]] = []
            for req_uri in uncovered:
                licensed = sorted(
                    (u, rel)
                    for u in held_map
                    if (rel := self._esco_graph.licence(req_uri, u, occ_uri))
                )
                if licensed:
                    licensed_tasks.append((req_uri, licensed))

            if not licensed_tasks:
                return {"status": "not_needed", "reason": "no_licensed_inferences"}
            if caps["stages"]["T"]["status"] != "ready" or run_llm is None:
                return dict(caps["stages"]["T"])

            self._emit_progress(origin, f"Inferring {len(licensed_tasks)} licensed requirements")
            stage_status = "ready"
            stage_reason: str | None = None
            resume_text = candidate_source["text"]

            for req_uri, licensed in licensed_tasks:
                rec = self._infer_one_requirement(
                    resume_text,
                    req_uri,
                    held_map,
                    licensed,
                    run_llm,
                    occupation_uri=occ_uri,
                    origin=origin,
                    cache=inference_cache,
                    cache_stats=inference_cache_stats,
                )
                st = rec["status"]
                if st == "budget_exceeded":
                    stage_status, stage_reason = "budget_exceeded", "max_calls_per_run_exceeded"
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid(origin),
                            "origin": origin,
                            "uri": req_uri,
                            "credit": 0.0,
                            "status": "budget_exceeded",
                            "source": None,
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": None,
                        }
                    )
                    continue
                if st == "model_error":
                    stage_status, stage_reason = "model_error", "llm_call_failed"
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid(origin),
                            "origin": origin,
                            "uri": req_uri,
                            "credit": 0.0,
                            "status": "model_error",
                            "source": None,
                            "relation": None,
                            "supporting_uri": None,
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": None,
                        }
                    )
                    continue

                if st == "inferred":
                    src_quote = _find_quote_in_sources(cand_sources, rec["raw_quote"])
                    if src_quote is None:
                        evidence_out.append(
                            {
                                "evidence_id": _next_eid(origin),
                                "origin": origin,
                                "uri": req_uri,
                                "credit": 0.0,
                                "status": "rejected_quote",
                                "source": None,
                                "relation": rec.get("relation"),
                                "supporting_uri": rec.get("supporting_uri"),
                                "call_id": rec.get("call_id"),
                                "knowledge_citation": None,
                            }
                        )
                    else:
                        evidence_out.append(
                            {
                                "evidence_id": _next_eid(origin),
                                "origin": origin,
                                "uri": req_uri,
                                "credit": OMEGA,
                                "status": "accepted",
                                "source": src_quote,
                                "relation": rec.get("relation"),
                                "supporting_uri": rec.get("supporting_uri"),
                                "call_id": rec.get("call_id"),
                                "knowledge_citation": None,
                            }
                        )
                else:
                    evidence_out.append(
                        {
                            "evidence_id": _next_eid(origin),
                            "origin": origin,
                            "uri": req_uri,
                            "credit": 0.0,
                            "status": st,
                            "source": None,
                            "relation": rec.get("relation"),
                            "supporting_uri": rec.get("supporting_uri"),
                            "call_id": rec.get("call_id"),
                            "knowledge_citation": None,
                        }
                    )
            return {"status": stage_status, "reason": stage_reason}

        stages_out["T_base"] = _run_t_context("T_base", held_base_text)

        if stages_out["U"]["status"] not in {"ready", "not_needed"}:
            stages_out["T_both"] = {
                "status": "unavailable",
                "reason": f"stage_u_{stages_out['U']['status']}",
            }
        elif not resolved_uris:
            stages_out["T_both"] = {"status": "not_needed", "reason": "no_resolved_skills"}
        else:
            held_both_text = dict(held_base_text)
            for u, txt in resolved_text.items():
                held_both_text.setdefault(u, txt)
            stages_out["T_both"] = _run_t_context("T_both", held_both_text)

        return self._finalize_result(
            all_sources=all_sources,
            candidate_source=candidate_source,
            job_source=job_source,
            job_title=job_title,
            trace_id=trace_id,
            requirements_out=requirements_out,
            req_weights=req_weights,
            evidence_out=evidence_out,
            stages_out=stages_out,
            occupation_uri=occ_uri,
            run_llm=run_llm,
            inference_cache_stats=inference_cache_stats,
        )

    def _resolve_one_term(self, term: str, context: str, run_llm) -> dict:
        uri, path = cheap_alias_lookup(term, self._esco_graph.alias)
        if uri:
            return {
                "outcome": "esco_skill",
                "uri": uri,
                "path": path,
                "passage": None,
                "revision": None,
                "confidence": "high",
                "call_id": None,
            }
        if run_llm is None or self._knowledge_search is None:
            reason = (
                "llm_and_knowledge_unavailable"
                if run_llm is None and self._knowledge_search is None
                else "llm_endpoint_unconfigured"
                if run_llm is None
                else "knowledge_unavailable"
            )
            return {"outcome": "unresolvable", "uri": None, "path": "unavailable", "reason": reason}
        self._emit_progress("U", "Searching knowledge for an unresolved term")
        passages = self._knowledge_search(term, context, U_TOP_K_PASSAGES)
        if not passages:
            return {
                "outcome": "unresolvable",
                "uri": None,
                "path": "no_passages",
                "passage": None,
                "revision": None,
                "confidence": None,
                "call_id": None,
            }
        best = dict(self._linker.top(term, U_CANDIDATE_SKILLS))
        for p in passages:
            gloss = f"{p['title']}. {p.get('description') or ''}. {(p.get('abstract') or '')[:200]}"
            for u, sim in self._linker.top(gloss, PASSAGE_CANDIDATES):
                best[u] = max(best.get(u, 0.0), sim)
        cands = sorted(best.items(), key=lambda x: (-x[1], x[0]))
        ids = {f"s{i}": (u, s) for i, (u, s) in enumerate(cands)}
        pids = {f"p{i}": p for i, p in enumerate(passages)}
        user_prompt = (
            f"<term>{term}</term>\n"
            f"<context>{context[:600]}</context>\n"
            + "\n".join(
                f'<skill id="{i}">{self._esco_graph.label.get(u, u)}: '
                f"{self._esco_graph.description.get(u, '')[:200]}</skill>"
                for i, (u, _) in ids.items()
            )
            + "\n"
            + "\n".join(
                f'<passage id="{i}" title="{p["title"]}">'
                f"{(p.get('abstract') or '')[:1200]}</passage>"
                for i, p in pids.items()
            )
        )
        self._emit_progress("U", "Resolving an unresolved term with the model")
        try:
            reply, call_id = run_llm.json_call(
                U_SYSTEM,
                user_prompt,
                u_schema(list(ids), list(pids)),
                name="resolution",
                max_tokens=120,
            )
        except BudgetExceededError:
            return {
                "outcome": "unresolvable",
                "uri": None,
                "path": "budget_exceeded",
                "call_id": None,
            }
        except LLMError:
            return {"outcome": "unresolvable", "uri": None, "path": "model_error", "call_id": None}

        outcome = reply.get("outcome")
        cited = pids.get(reply.get("passage_id") or "")
        base = {
            "passage": cited["title"] if cited else None,
            "revision": cited.get("revision") if cited else None,
            "confidence": reply.get("confidence"),
            "uri": None,
            "path": "agent",
            "call_id": call_id,
        }
        if outcome not in OUTCOMES or cited is None:
            return {**base, "outcome": "unresolvable", "path": "no_citation"}
        if outcome == "esco_skill":
            choice = ids.get(reply.get("esco_id") or "")
            if choice is None or choice[1] < PLACEMENT_FLOOR:
                return {**base, "outcome": "unresolvable", "path": "placement_rejected"}
            return {**base, "outcome": "esco_skill", "uri": choice[0]}
        return {**base, "outcome": outcome}

    def _infer_one_requirement(
        self,
        resume_text: str,
        requirement: str,
        held_map: dict[str, str],
        licensed: list[tuple[str, str]],
        run_llm,
        *,
        occupation_uri: str | None,
        origin: str,
        cache: dict[str, dict],
        cache_stats: dict[str, int],
    ) -> dict:
        g = self._esco_graph
        ids = {f"e{i}": (u, rel) for i, (u, rel) in enumerate(licensed)}
        user_prompt = (
            f"<resume>{resume_text[:6000]}</resume>\n"
            f"<required_skill>{g.label.get(requirement, requirement)}: "
            f"{g.description.get(requirement, '')[:300]}</required_skill>\n"
            + "\n".join(
                f'<held_skill id="{i}" relation="{rel}">{g.label.get(u, u)} '
                f'(resume: "{held_map[u]}")</held_skill>'
                for i, (u, rel) in ids.items()
            )
        )
        schema = t_schema(list(ids))
        # Full source text guards truncation collisions; the actual prompt binds
        # held span text, labels, descriptions, ordering, relations and schemas.
        cache_key = hashlib.sha256(
            json.dumps(
                [
                    SCHEMA_VERSION,
                    self.config.llm_model,
                    occupation_uri,
                    requirement,
                    resume_text,
                    T_SYSTEM,
                    user_prompt,
                    schema,
                ],
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if cache_key in cache:
            cache_stats["hits"] += 1
            return dict(cache[cache_key])
        cache_stats["misses"] += 1

        def remember(record: dict) -> dict:
            cache[cache_key] = record
            return dict(record)

        self._emit_progress(origin, "Inferring one licensed requirement with the model")
        try:
            reply, call_id = run_llm.json_call(
                T_SYSTEM,
                user_prompt,
                schema,
                name="inference",
                max_tokens=200,
            )
        except BudgetExceededError:
            return remember({"status": "budget_exceeded", "call_id": None})
        except LLMError:
            return remember({"status": "model_error", "call_id": None})

        if type(reply.get("supported")) is not bool:
            return remember({"status": "model_error", "call_id": call_id})
        if reply["supported"] is not True:
            return remember({"status": "not_supported", "call_id": call_id})
        ev = ids.get(reply.get("evidence_id") or "")
        raw_quote = reply.get("quote") or ""
        if ev is None:
            return remember({"status": "rejected_evidence", "call_id": call_id})
        if not raw_quote.strip():
            return remember(
                {
                    "status": "rejected_quote",
                    "supporting_uri": ev[0],
                    "relation": ev[1],
                    "call_id": call_id,
                }
            )
        return remember(
            {
                "status": "inferred",
                "uri": requirement,
                "supporting_uri": ev[0],
                "relation": ev[1],
                "raw_quote": raw_quote,
                "confidence": reply.get("confidence"),
                "call_id": call_id,
            }
        )

    def _finalize_result(
        self,
        *,
        all_sources: list[dict],
        candidate_source: dict,
        job_source: dict,
        job_title: str,
        trace_id: str | None,
        requirements_out: list[dict],
        req_weights: dict[str, float],
        evidence_out: list[dict],
        stages_out: dict[str, dict],
        occupation_uri: str | None,
        run_llm,
        inference_cache_stats: dict[str, int],
    ) -> dict:
        accepted = [e for e in evidence_out if e["status"] == "accepted"]
        denominator = sum(req_weights.values())

        configurations_out: dict[str, dict] = {}
        credits_by_req: dict[str, dict[str, float | None]] = {
            uri: {} for uri in sorted(req_weights)
        }

        for cfg_name in CONFIGURATIONS:
            stage_ok = all(
                stages_out[st]["status"] in {"ready", "not_needed"}
                for st in CONFIG_STAGES[cfg_name]
            )
            if not stage_ok:
                configurations_out[cfg_name] = configuration_result(None, status="unavailable")
                for uri in credits_by_req:
                    credits_by_req[uri][cfg_name] = None
                continue
            if not denominator:
                configurations_out[cfg_name] = configuration_result(None, status="unscorable")
                for uri in credits_by_req:
                    credits_by_req[uri][cfg_name] = None
                continue

            numerator = 0.0
            for uri, weight in sorted(req_weights.items()):
                credit = max(
                    (
                        float(e["credit"])
                        for e in accepted
                        if e["uri"] == uri and e["origin"] in CONFIG_ORIGINS[cfg_name]
                    ),
                    default=0.0,
                )
                credits_by_req[uri][cfg_name] = credit
                numerator += weight * credit
            configurations_out[cfg_name] = configuration_result(
                numerator / denominator, status="ready"
            )

        contributions_out = [
            {
                "requirement_uri": uri,
                "requirement_weight": float(req_weights[uri]),
                "credits": credits_by_req[uri],
            }
            for uri in sorted(req_weights)
        ]

        provenance = {
            "trace_id": trace_id,
            "candidate_revision": candidate_source["revision"],
            "job_revision": job_source["revision"],
            "job_title_linked_occupation": occupation_uri,
            "constants": {
                "linker_threshold": LINKER_THRESHOLD,
                "occupation_threshold": OCCUPATION_THRESHOLD,
                "optional_weight": OPTIONAL_WEIGHT,
                "omega": OMEGA,
                "advance_threshold": THRESHOLD,
                "placement_floor": PLACEMENT_FLOOR,
            },
            "truncation": {
                "tagger_max_words_per_segment": 128,
                "tagger_max_tokens": 512,
                "u_context_max_chars": 600,
                "t_resume_max_chars": 6000,
            },
            "minilm": _public_model_identity(getattr(self._linker, "identity", None)),
            "taggers": {
                kind: _public_model_identity(
                    (getattr(self._extractor, "provenance", None) or {}).get(kind)
                )
                for kind in ("skill", "knowledge")
            },
            "esco": self._esco_provenance,
            "llm": {
                "model": self.config.llm_model,
                "calls_used": run_llm.calls_used if run_llm is not None else 0,
                "failures": run_llm.failures if run_llm is not None else 0,
                "max_calls_per_run": self.config.max_calls_per_run,
                "inference_cache": dict(inference_cache_stats),
            },
        }

        limitations = [
            (
                "Weighted requirement coverage scores are study design fractions in [0, 1], "
                "not calibrated hiring probabilities."
            ),
            "The 0.25 advance threshold and omega=0.5 T credit are frozen study constants.",
            (
                "Accepted T quotes verify literal presence in the candidate source, "
                "not semantic support or human ground truth."
            ),
        ]

        result = {
            "schema_version": SCHEMA_VERSION,
            "execution_mode": "live",
            "method": "weighted_requirement_coverage",
            "threshold": THRESHOLD,
            "omega": OMEGA,
            "configurations": configurations_out,
            "stages": stages_out,
            "requirements": requirements_out,
            "evidence": evidence_out,
            "contributions": contributions_out,
            "provenance": provenance,
            "limitations": limitations,
        }
        validate_screening_result(result, all_sources)
        return result
