"""Live engine acceptance: real worker process, real extraction/linking and (when configured)
real LLM calls, on exact Djinni development text. No stubs, no frozen replay.

Honesty rules enforced here:
* a run that is `failed` / has unavailable stages is reported as such and FAILS the test that
  needs a working runtime; nothing is skipped to look green;
* `not_needed` / `unavailable` U/T never satisfies the full live U/T acceptance;
* "an LLM call happened" requires the engine's reported call ids AND, when a counting proxy is in
  front of the endpoint, requests actually observed by that independent proxy.
"""

import time
from pathlib import Path

import pytest
import qs_lib as qs

OUT = Path(__file__).resolve().parent / "out"
RUNTIME_HINT = (
    "worker runtime/stage unavailable (see out/session-*/screening_worker.log and the run's "
    "error/stages); this is a runtime blocker, not a pass"
)


@pytest.fixture(scope="module")
def live_cands(stack, cfg):
    """Two extra candidates with raw Djinni CV text only (no headline/chips)."""
    out = {}
    for label, row in zip(("L1", "L2"), qs.m.pick_cvs(cfg, 4)[2:4], strict=True):
        user = (f"qs-live-{label.lower()}@example.test", "candidate")
        out[label] = qs.m.upload_candidate(stack, user, row, label)
    return out


@pytest.fixture(scope="module")
def live(stack, world, live_cands, proxy, worker_env):
    """Request every (candidate, job) pair, then run the REAL worker once to drain the queue."""
    t0 = time.time()
    pairs = []
    for cand in live_cands.values():
        for job in world["jobs"]:
            r = qs.request_screening(stack, cand["user"], job["portal_id"])
            assert r.status == 202, r.raw
            pairs.append({"cand": cand, "job": job, "run_id": r.body["run_id"]})
    cp = stack.run_worker("--drain", **worker_env)
    for p in pairs:
        p["resp"] = qs.get_run(stack, p["cand"]["user"], p["run_id"])
    return {"pairs": pairs, "cp": cp, "t0": t0}


def _terminal(live):
    return [p for p in live["pairs"] if p["resp"].body["status"] in qs.TERMINAL]


def test_worker_process_drains_the_queue_to_terminal_states(live, stack):
    cp = live["cp"]
    assert cp.returncode == 0, cp.stderr[-1500:]
    for p in live["pairs"]:
        b = p["resp"].body
        assert p["resp"].status == 200, p["resp"].raw
        assert b["status"] in qs.TERMINAL, (b["status"], b.get("error"))
        assert b["started_at"] and b["finished_at"] and b["finished_at"] >= b["started_at"]
        assert b["execution_mode"] == "live"
    left = stack.db.screening_runs.count_documents({"status": {"$in": ["requested", "running"]}})
    assert left == 0, f"{left} run(s) still queued/running after a --drain worker exit"


def test_runtime_is_usable_for_stage_b(live):
    """Stage B (real extraction + ESCO linking) must have executed, or nothing else means much."""
    ready = [
        p
        for p in _terminal(live)
        if (p["resp"].body.get("result") or {}).get("stages", {}).get("B", {}).get("status")
        == "ready"
    ]
    errs = {
        p["resp"].body["status"]: (p["resp"].body.get("error") or {}).get("code")
        for p in live["pairs"]
    }
    assert ready, f"{RUNTIME_HINT}; run states/errors: {errs}"


def _results(live):
    return [
        (p, p["resp"].body["result"])
        for p in _terminal(live)
        if p["resp"].body.get("result") is not None
    ]


def test_every_result_satisfies_the_scoring_equations_independently(live):
    rs = _results(live)
    assert rs, RUNTIME_HINT
    for p, r in rs:
        assert qs.check_result_equations(r) == [], (p["run_id"], qs.check_result_equations(r))
        assert r["schema_version"] == "screening.v1" and r["execution_mode"] == "live"
        assert set(r["configurations"]) == set(qs.CONFIGS)
        assert (r["method"], r["threshold"], r["omega"]) == (
            "weighted_requirement_coverage",
            0.25,
            0.5,
        )


def test_every_exposed_quote_matches_the_same_pair_current_sources(live, stack, cfg):
    rs = _results(live)
    assert rs, RUNTIME_HINT
    n_quotes = 0
    for p, r in rs:
        sources = qs.rebuild_sources(
            stack.db, p["cand"]["user_id"], p["job"]["portal_id"], cfg.backend_dir
        )
        assert qs.check_quotes(r, sources) == [], p["run_id"]
        n_quotes += sum(len(q.get("source_mentions") or []) for q in r["requirements"])
        for e in r["evidence"]:
            if e["status"] == "accepted":
                assert e["source"]["source_kind"] in ("resume", "profile"), (
                    "candidate evidence only"
                )
    assert n_quotes > 0, "no requirement mention was extracted at all: nothing was verified"


def test_shared_contract_validator_accepts_every_live_result(live, stack, cfg):
    import sys

    sys.path.insert(0, str(cfg.backend_dir))
    from api.screening_contract import validate_screening_result

    for p, r in _results(live):
        sources = qs.rebuild_sources(
            stack.db, p["cand"]["user_id"], p["job"]["portal_id"], cfg.backend_dir
        )
        assert validate_screening_result(r, sources) is True


def test_partial_is_never_advertised_as_full_and_unavailable_is_never_zero_filled(live):
    for p, r in _results(live):
        status = p["resp"].body["status"]
        non_ready = [
            k for k, v in r["stages"].items() if v["status"] not in ("ready", "not_needed")
        ]
        assert (status == "done") == (not non_ready), (p["run_id"], status, non_ready)
        for cfg_name, c in r["configurations"].items():
            if c["status"] != "ready":
                assert c["score"] is None and c["advances"] is None
                assert all(k["credits"][cfg_name] is None for k in r["contributions"]), (
                    "unavailable configuration must not be zero-filled"
                )
        for k, v in r["stages"].items():
            if v["status"] != "ready":
                assert v["reason"], f"stage {k} is {v['status']} without a reason"


def test_responses_do_not_leak_private_sources_or_internals(live, stack):
    for p in _terminal(live):
        raw = p["resp"].raw
        resume = stack.db.resumes.find_one({"_id": qs.oid(p["cand"]["resume_id"])})["text"]
        job = stack.db.jobs.find_one({"_id": qs.oid(p["job"]["portal_id"])})["description"]
        assert resume[:300] not in raw and job[:300] not in raw, "full source text leaked"
        low = raw.lower()
        for bad in (
            "claim_token",
            "lease_until",
            "/users/",
            "api_key",
            "traceback",
            "authorization",
        ):
            assert bad not in low, bad


def test_private_isolation_other_candidate_cannot_read_a_live_run(live, stack, A):
    p = live["pairs"][0]
    assert qs.get_run(stack, A["user"], p["run_id"]).status == 404


def test_llm_calls_are_real_and_independently_observed(live, proxy):
    """Evidence call ids must be backed by requests seen by the independent counting proxy."""
    ids = set()
    for _, r in _results(live):
        ids |= qs.llm_call_ids(r)
    if not ids:
        pytest.fail("no evidence carries a call_id: no LLM call is reported for any live run")
    assert proxy is not None, "LLM calls reported but no independent observer is configured"
    observed = proxy.count(since=live["t0"], ok_only=True)
    assert observed >= 1 and observed >= len(ids), (observed, len(ids), proxy.summary(live["t0"]))


def test_full_live_ut_acceptance_requires_a_real_llm_call(live, proxy):
    """The ONLY test that can certify full live U/T. not_needed/unavailable/partial => FAIL."""
    seen = []
    for p, r in _results(live):
        calls = proxy.count(since=live["t0"], ok_only=True) if proxy else None
        seen.append({"run_id": p["run_id"], **qs.classify_live_acceptance(r, calls)})
    OUT.mkdir(exist_ok=True)
    (OUT / "acceptance_status.json").write_text(
        qs.json_dumps(
            {
                "runs": seen,
                "proxy": proxy.summary(live["t0"]) if proxy else None,
                "environment": qs.env_snapshot(),
            }
        )
    )
    verdicts = [s["verdict"] for s in seen]
    assert "full_live_ut" in verdicts, (
        f"NO full live U/T pass. verdicts={verdicts}. Software ran B without a full U/T LLM "
        "execution; not_needed/unavailable/partial do not satisfy this acceptance."
    )


def test_async_execution_is_observed_through_the_api(stack, world, live_cands, worker_env):
    """A POST returns requested immediately; a separate polling worker claims and finishes it."""
    cand, job = live_cands["L1"], world["jobs"][-1]
    # make the input fresh so a new request is allowed (previous run is terminal)
    r = qs.request_screening(stack, cand["user"], job["portal_id"])
    assert r.status == 202 and r.body["status"] == "requested", r.raw
    rid, seen = r.body["run_id"], ["requested"]
    worker = stack.spawn_worker(**worker_env)
    try:
        deadline = time.time() + 1500
        while time.time() < deadline:
            s = qs.get_run(stack, cand["user"], rid).body["status"]
            if s != seen[-1]:
                seen.append(s)
            if s in qs.TERMINAL:
                break
            time.sleep(0.5)
    finally:
        worker.terminate()
        worker.wait(30)
    assert seen[0] == "requested" and seen[-1] in qs.TERMINAL, seen
    row = stack.db.screening_runs.find_one({"_id": qs.oid(rid)})
    assert row["started_at"] is not None and row["finished_at"] is not None, "never claimed"
    qs.note(f"async status sequence: {seen}")
