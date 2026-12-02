"""Repeatable live screening demo: Djinni development pair -> authenticated 202 -> real worker
(real B/U/T; LLM only if configured) -> persisted four configurations -> source edit -> stale
-> rerun with new revisions.

    python qa/screening/demo.py                       # reset the demo DB, run everything
    python qa/screening/demo.py --keep-serving --port 8766 --candidates 2   # for the UI

Prints structure only (statuses, scores, counts, ids). Never prints pair texts, quotes, prompts
or replies. Uses ONLY the database `careers_screening_qa_demo` (guarded); it is dropped and
recreated on each run. If a runtime piece is missing the demo reports it as such: it never
substitutes frozen results or mock scores.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qs_lib as qs  # noqa: E402
from llm_proxy import CountingProxy  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def summarize(body):
    r = body.get("result")
    print(f"  run {body['run_id']} status={body['status']} mode={body['execution_mode']}")
    if body.get("error"):
        print(f"    error: {body['error']}")
    if not r:
        print("    (no result)")
        return
    print("    stages:", {k: v["status"] for k, v in r["stages"].items()})
    for c, v in r["configurations"].items():
        score = "-" if v["score"] is None else f"{v['score']:.3f}"
        print(f"    {c:>3}: {v['status']:<11} score={score:<6} advances={v['advances']}")
    ev = {}
    for e in r["evidence"]:
        ev[(e["origin"], e["status"])] = ev.get((e["origin"], e["status"]), 0) + 1
    calls = len({e["call_id"] for e in r["evidence"] if e.get("call_id")})
    print(f"    requirements={len(r['requirements'])} evidence={ev} reported_call_ids={calls}")
    print(f"    equation check: {qs.check_result_equations(r) or 'consistent'}")


def reorder_resume(stack, cand):
    """A user edit on the imported local copy: same words, different order (no invented text)."""
    cur = stack.db.resumes.find_one({"_id": qs.oid(cand["resume_id"])})["text"]
    cut = cur.index(" ", len(cur) // 2)
    docx = qs.make_docx(cur[cut + 1 :] + " " + cur[:cut])
    up = stack.client.post(
        "/v1/resumes",
        user=cand["user"],
        files={"file": ("reordered.docx", docx, "application/octet-stream")},
    )
    prof = stack.client.get("/v1/profiles/me", user=cand["user"]).body
    body = {
        "personal": prof["personal"],
        "career": {**prof["career"], "resumeId": up.body["id"]},
        "jobPreferences": prof["jobPreferences"],
    }
    assert stack.client.put("/v1/profiles/me", user=cand["user"], body=body).status == 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=f"{qs.DB_PREFIX}demo")
    ap.add_argument("--keep-serving", action="store_true")
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--with-matching", action="store_true", help="also run matching (UI cards)")
    args = ap.parse_args()
    cfg = qs.m.Config()
    stack = qs.ScreeningStack(cfg, args.db, OUT / f"demo-{int(time.time())}")
    if args.port:
        stack.port = args.port
        stack.client = qs.Client(f"http://127.0.0.1:{args.port}/api")
    stack.drop_db()  # guarded: only careers_screening_qa_*
    stack.start()
    upstream = os.environ.get("SCREENING_LLM_BASE_URL")
    proxy = CountingProxy(upstream).start() if upstream else None
    wenv = {"SCREENING_LLM_BASE_URL": proxy.base_url} if proxy else {}
    polling_workers = []
    try:
        w = qs.seed_screening_world(stack, cfg, n_jobs=args.jobs, n_candidates=args.candidates)
        OUT.mkdir(exist_ok=True)
        (OUT / "demo-id-map.json").write_text(json.dumps(w["id_map"], indent=2))
        cand = w["candidates"]["A"]
        print(f"API http://127.0.0.1:{stack.port}/api  db={args.db}  repo={cfg.repo}")
        print(f"LLM endpoint configured: {bool(upstream)}  (counting proxy: {bool(proxy)})")
        print(f"candidate dev token: Bearer dev:{cand['user'][0]}:{cand['user'][1]}")

        t0, runs = time.time(), []
        for job in w["jobs"]:
            r = qs.request_screening(stack, cand["user"], job["portal_id"])
            assert r.status == 202, r.raw
            runs.append((job, r.body["run_id"]))
        cp = stack.run_worker("--drain", **wenv)
        print(f"\nworker rc={cp.returncode} in {cp.elapsed:.1f}s")
        caps = qs.capabilities(stack, cand["user"]).body
        print(
            "capabilities:",
            caps["worker_status"],
            {k: v["status"] for k, v in caps["stages"].items()},
        )
        verdicts = []
        observed = proxy.count(since=t0, ok_only=True) if proxy else None
        for job, rid in runs:
            body = qs.get_run(stack, cand["user"], rid).body
            print(f"\njob {job['portal_id']} (native Djinni {job['djinni_id'][:8]}...)")
            summarize(body)
            if body.get("result"):
                verdicts.append(qs.classify_live_acceptance(body["result"], observed)["verdict"])
        print("\nlive acceptance verdicts:", verdicts or "no results")
        if "full_live_ut" not in verdicts:
            print("NOT a full live U/T pass (needs real LLM calls on an eligible pair).")
        if proxy:
            print("LLM proxy (metadata only):", proxy.summary(t0))

        first = qs.get_run(stack, cand["user"], runs[0][1]).body if runs else None
        if first and first["status"] not in qs.TERMINAL:
            print(
                "\nWorker produced no terminal run: skipping the edit/rerun step (runtime missing)."
            )
        elif runs:
            job, rid = runs[0]
            old = first
            reorder_resume(stack, cand)
            print("\nafter a source edit the previous run reads:",
                  qs.get_run(stack, cand["user"], rid).body["status"])  # fmt: skip
            time.sleep(1.1)
            rid2, resp2, _ = qs.request_and_run(stack, cand["user"], job["portal_id"], **wenv)
            new = resp2.body
            print("rerun:", rid2, new["status"], "| candidate_revision changed:",
                  new["candidate_revision"] != old["candidate_revision"])  # fmt: skip

        if args.keep_serving:
            for label, c in w["candidates"].items():
                if label != "A":
                    for job in w["jobs"]:
                        qs.request_screening(stack, c["user"], job["portal_id"])
            stack.run_worker("--drain", **wenv)
            if args.with_matching:
                for c in w["candidates"].values():
                    stack.client.post("/v1/me/matching-runs", user=c["user"], body={})
                cp = stack.run_matching_worker()
                print(f"matching worker rc={cp.returncode}")
                polling_workers.append(stack.spawn_matching_worker())
            # Keep new UI requests executable after the initial demonstration drain.
            polling_workers.append(stack.spawn_worker(**wenv))
            users = {k: c["user"][0] for k, c in w["candidates"].items()}
            (OUT / "ui_users.json").write_text(json.dumps(users))
            print("UI_USERS=" + json.dumps(users), flush=True)
            print("Serving; Ctrl-C to stop.", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        for polling_worker in polling_workers:
            if polling_worker.poll() is not None:
                continue
            polling_worker.terminate()
            try:
                polling_worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                polling_worker.kill()
                polling_worker.wait(timeout=5)
        if proxy:
            proxy.stop()
        stack.stop()


if __name__ == "__main__":
    main()
