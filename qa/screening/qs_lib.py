"""Black-box screening QA harness (real HTTP + real Mongo + real worker process).

Reuses the matching harness *by import only* (qa/matching is not modified): HTTP client, Djinni
subset helpers, DOCX builder and the server lifecycle. Adds:

* a database guard: only ``careers_screening_qa_*`` databases are ever created or dropped;
* the screening worker launcher (``python -m services.screening_worker``);
* independent checkers for the screening.v1 result (weighted-score recomputation from
  contributions, max-not-sum credits, rejected-not-credited, quote offsets/hashes);
* an optional counting LLM proxy (``llm_proxy.py``) so "an LLM call really happened" is
  established by an independent observer, not by the engine's own report.

Nothing here imports the application or engine; the system under test is driven through its
real interfaces only. Required env: see README (QA_REPO, QA_BACKEND_PY, QA_WORKER_PY, ...).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matching"))
import qa_lib as m  # noqa: E402  (matching harness, imported read-only)

DB_PREFIX = "careers_screening_qa_"
CONFIGS = ("B", "BU", "BT", "BTU")
ORIGINS = {
    "B": {"B"},
    "BU": {"B", "U"},
    "BT": {"B", "T_base"},
    "BTU": {"B", "U", "T_base", "T_both"},
}
OMEGA = 0.5
THRESHOLD = 0.25
TERMINAL = {"done", "partial", "failed"}
Client, Resp, oid, make_docx = m.Client, m.Resp, m.oid, m.make_docx


class DatabaseGuardError(RuntimeError):
    pass


def guard_db_name(name: str) -> str:
    if not name.startswith(DB_PREFIX) or name in {"admin", "local", "config"}:
        raise DatabaseGuardError(f"refusing database {name!r}: only {DB_PREFIX}* is allowed")
    return name


class ScreeningStack(m.Stack):
    """Real Django server + screening worker on a guarded dedicated database."""

    def __init__(self, cfg, db_name: str, log_dir: Path):
        super().__init__(cfg, guard_db_name(db_name), log_dir)

    def drop_db(self):
        guard_db_name(self.db_name)
        super().drop_db()

    def worker_env(self, **extra) -> dict:
        env = super().worker_env(**extra)
        env.pop("MATCHING_MINILM_PATH", None)
        return env

    def run_worker(self, mode="--drain", timeout=1800, **env_extra):
        t0 = time.time()
        cp = subprocess.run(
            [self.cfg.worker_py, "-m", "services.screening_worker", mode],
            cwd=self.cfg.repo,
            env=self.worker_env(**env_extra),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        cp.elapsed = time.time() - t0  # type: ignore[attr-defined]
        with (self.log_dir / "screening_worker.log").open("a") as fh:
            fh.write(f"\n--- {mode} rc={cp.returncode} {cp.elapsed:.1f}s\n{cp.stdout[-4000:]}\n")
            fh.write(cp.stderr[-3000:])
        return cp

    def run_matching_worker(self, timeout=900):
        """Existing MiniLM matching worker, so CareerMatch has ranked jobs (View fit cards)."""
        return subprocess.run(
            [self.cfg.worker_py, "-m", "services.matching_worker", "--drain"],
            cwd=self.cfg.repo,
            env=self.worker_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def spawn_worker(self, **env_extra) -> subprocess.Popen:
        """Long-running polling worker (for async-execution tests). Caller must terminate."""
        return self._spawn_polling_worker("screening_worker", **env_extra)

    def spawn_matching_worker(self) -> subprocess.Popen:
        """Keep serving MiniLM recompute requests while the demo is open."""
        return self._spawn_polling_worker("matching_worker")

    def _spawn_polling_worker(self, module, **env_extra) -> subprocess.Popen:
        with (self.log_dir / f"{module}_poll.log").open("ab") as log:
            return subprocess.Popen(
                [self.cfg.worker_py, "-m", f"services.{module}"],
                cwd=self.cfg.repo,
                env=self.worker_env(**env_extra),
                stdout=log,
                stderr=subprocess.STDOUT,
            )


# ------------------------------------------------------------------- seeding (real Djinni)
def seed_screening_world(stack, cfg, n_jobs=3, n_candidates=2, ns="qs"):
    """Employer + development Djinni jobs + candidates with raw CV text only (no chips)."""
    c = stack.client
    employer = (f"{ns}-employer@example.test", "employer")
    r = c.post("/v1/companies", user=employer, body={"name": f"{ns} Djinni Screening Co"})
    assert r.status in (200, 201), r.raw
    jobs = []
    for i, row in enumerate(m.pick_jobs(cfg, n_jobs)):
        payload = m.job_payload(row, i)
        r = c.post("/v1/jobs", user=employer, body=payload)
        assert r.status == 201, r.raw
        jid = r.body["id"]
        assert c.post(f"/v1/jobs/{jid}/publish", user=employer).status == 200
        jobs.append({"portal_id": jid, "djinni_id": row["id"], "payload": payload})
    cands = {}
    for label, row in zip("ABCDEF"[:n_candidates], m.pick_cvs(cfg, n_candidates), strict=False):
        user = (f"{ns}-cand-{label.lower()}@example.test", "candidate")
        cands[label] = m.upload_candidate(stack, user, row, label)
    id_map = {
        "note": "native Djinni UUID -> portal ObjectId; never used as portal ids",
        "jobs": {j["djinni_id"]: j["portal_id"] for j in jobs},
        "cvs": {v["djinni_cv_id"]: v["resume_id"] for v in cands.values()},
    }
    stack.db.djinni_import_map.delete_many({})
    stack.db.djinni_import_map.insert_one({"_id": "map", **id_map})
    return {"employer": employer, "jobs": jobs, "candidates": cands, "id_map": id_map}


# --------------------------------------------------------------------------- HTTP helpers
def request_screening(stack, user, job_id) -> Resp:
    return stack.client.post("/v1/me/screening-runs", user=user, body={"job_id": job_id})


def get_run(stack, user, run_id) -> Resp:
    return stack.client.get(f"/v1/me/screening-runs/{run_id}", user=user)


def capabilities(stack, user) -> Resp:
    return stack.client.get("/v1/me/screening-capabilities", user=user)


def request_and_run(stack, user, job_id, **worker_env):
    r = request_screening(stack, user, job_id)
    assert r.status == 202, r.raw
    run_id = r.body["run_id"]
    cp = stack.run_worker("--drain", **worker_env)
    return run_id, get_run(stack, user, run_id), cp


# ---------------------------------------------------------- independent result checkers
def recompute_score(result: dict, config: str):
    """sum(weight*credit)/sum(weights) from contributions; None when not ready."""
    if result["configurations"][config]["status"] != "ready":
        return None
    reqs = {r["uri"]: r["weight"] for r in result["requirements"]}
    by_uri = {c["requirement_uri"]: c for c in result["contributions"]}
    den = sum(reqs.values())
    num = sum(w * by_uri[u]["credits"][config] for u, w in reqs.items())
    return num / den if den else None


def expected_credit(result: dict, requirement_uri: str, config: str) -> float:
    """MAX (never sum) over ACCEPTED evidence for this requirement with an eligible origin."""
    return max(
        (
            e["credit"]
            for e in result["evidence"]
            if e["status"] == "accepted"
            and e["uri"] == requirement_uri
            and e["origin"] in ORIGINS[config]
        ),
        default=0.0,
    )


def check_result_equations(result: dict) -> list[str]:
    """Return a list of violations (empty == the result is internally consistent)."""
    bad = []
    if result.get("execution_mode") != "live":
        bad.append("execution_mode_not_live")
    if set(result["configurations"]) != set(CONFIGS):
        bad.append("configurations_not_exactly_B_BU_BT_BTU")
        return bad
    reqs = {r["uri"]: r["weight"] for r in result["requirements"]}
    if any(w not in (0.5, 1.0) for w in reqs.values()):
        bad.append("requirement_weight_not_1_or_0.5")
    by_uri = {c["requirement_uri"]: c for c in result["contributions"]}
    if set(by_uri) != set(reqs):
        bad.append("contributions_do_not_cover_requirements")
        return bad
    for cfg in CONFIGS:
        c = result["configurations"][cfg]
        if not reqs and c["status"] == "ready":
            bad.append(f"{cfg}:ready_without_requirements")
        if reqs and c["status"] == "unscorable":
            bad.append(f"{cfg}:unscorable_with_requirements")
        if c["status"] != "ready":
            if c["score"] is not None or c["advances"] is not None:
                bad.append(f"{cfg}:non_ready_has_score_or_advance")
            if any(by_uri[u]["credits"][cfg] is not None for u in reqs):
                bad.append(f"{cfg}:non_ready_has_credits")
            continue
        for u in reqs:
            got = by_uri[u]["credits"][cfg]
            if abs(got - expected_credit(result, u, cfg)) > 1e-9:
                bad.append(f"{cfg}:credit_not_max_of_accepted_evidence")
        score = recompute_score(result, cfg)
        if score is None or abs(score - c["score"]) > 1e-9:
            bad.append(f"{cfg}:score_not_weighted_contribution_mean")
        if c["advances"] != (c["score"] >= THRESHOLD):
            bad.append(f"{cfg}:advance_flag_wrong")
    for lo, hi in (("B", "BU"), ("B", "BT"), ("BU", "BTU"), ("BT", "BTU")):
        a, b = result["configurations"][lo], result["configurations"][hi]
        if a["status"] == b["status"] == "ready" and a["score"] > b["score"] + 1e-9:
            bad.append(f"nesting:{lo}>{hi}")
    for e in result["evidence"]:
        if e["status"] != "accepted" and e["credit"] != 0:
            bad.append("rejected_evidence_credited")
        if e["status"] == "accepted":
            want = 1.0 if e["origin"] in ("B", "U") else OMEGA
            if e["credit"] != want:
                bad.append("accepted_credit_not_1_or_omega")
            if not e.get("source"):
                bad.append("accepted_without_source_quote")
    return bad


def rebuild_sources(db, candidate_id: str, job_id: str, backend_dir) -> list[dict]:
    """Current canonical sources (candidate sources + job) via the shared matching builders."""
    sys.path.insert(0, str(backend_dir))
    from api.matching_contract import build_candidate_source, build_job_source

    profile = db.profiles.find_one({"user_id": oid(candidate_id)})
    resume_id = (profile.get("career") or {}).get("resumeId")
    resume = db.resumes.find_one({"_id": oid(str(resume_id))}) if resume_id else None
    cand = build_candidate_source(profile, resume)
    job = build_job_source(db.jobs.find_one({"_id": oid(job_id)}))
    return cand["sources"] + [job]


def check_quotes(result: dict, sources: list[dict]) -> list[str]:
    """Every exposed quote == source[start:end], hash == sha256(source), same-pair sources."""
    by_key = {(s["kind"], s["source_id"]): s for s in sources}
    bad = []
    quotes = [mn for r in result["requirements"] for mn in (r.get("source_mentions") or [])]
    quotes += [e["source"] for e in result["evidence"] if e.get("source")]
    for q in quotes:
        src = by_key.get((q["source_kind"], str(q["source_id"])))
        if src is None:
            bad.append("quote_source_not_in_this_pair")
            continue
        text = src["text"]
        if q["text_sha256"] != hashlib.sha256(text.encode()).hexdigest():
            bad.append("quote_hash_mismatch")
        if (
            not (0 <= q["start"] < q["end"] <= len(text))
            or text[q["start"] : q["end"]] != q["quote"]
        ):
            bad.append("quote_offsets_do_not_match_source")
    return bad


def llm_call_ids(result: dict) -> set:
    return {e["call_id"] for e in result["evidence"] if e.get("call_id")}


def classify_live_acceptance(result: dict, proxy_calls: int | None) -> dict:
    """Strict classification. Only `full_live_ut` satisfies the full U/T acceptance."""
    stages = result["stages"]
    calls = llm_call_ids(result)
    ut = ("U", "T_base", "T_both")
    if stages["B"]["status"] != "ready":
        verdict = "b_unavailable"
    elif all(stages[k]["status"] == "not_needed" for k in ut):
        verdict = "not_needed_no_llm"  # does NOT satisfy full live U/T acceptance
    elif (
        all(stages[k]["status"] in ("ready", "not_needed") for k in ut)
        and any(stages[k]["status"] == "ready" for k in ut)
        and calls
        and (proxy_calls is None or proxy_calls > 0)
    ):
        verdict = "full_live_ut"
    elif any(stages[k]["status"] in ("unavailable", "model_error") for k in ut):
        verdict = "partial_live"
    else:
        verdict = "incomplete"
    return {
        "verdict": verdict,
        "stages": {k: v["status"] for k, v in stages.items()},
        "reported_call_ids": len(calls),
        "independently_observed_llm_requests": proxy_calls,
    }


def note(msg: str):
    print(f"[qs] {msg}", file=sys.stderr)


def env_snapshot() -> dict:
    """Safe environment facts (names only; never values of keys/URLs/paths)."""
    names = sorted(k for k in os.environ if k.startswith("SCREENING_"))
    return {
        "screening_env_names": names,
        "llm_configured": bool(os.environ.get("SCREENING_LLM_BASE_URL")),
    }


def json_dumps(o) -> str:
    return json.dumps(o, indent=2, sort_keys=True, default=str)
