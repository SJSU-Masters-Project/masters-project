"""Reproducible local demo: real Djinni subset -> real API -> real worker -> real MiniLM.

No mocks, no replayed scores. It starts a real Django server on a DEDICATED database
(``careers_matching_qa_demo`` by default; never the app's default database), seeds a small
deterministic Djinni subset through the public API, runs the real worker, prints server-ranked
results and evidence, then edits an input and shows a NEW run with a new source revision.

    python qa/matching/demo.py                    # reset demo DB, seed, run, edit, rerun
    python qa/matching/demo.py --keep-serving     # leave the API up for the browser/UI

Environment: see qa_lib.py (QA_REPO, QA_BACKEND_PY, QA_WORKER_PY, QA_MONGO_URI, ...).
Native Djinni ids are kept in the ``djinni_import_map`` collection and out/demo-id-map.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_lib as q  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def show(title, stack, user, run_id, n=5):
    r = stack.client.get(f"/v1/me/matches?run_id={run_id}&limit={n}", user=user).body
    print(f"\n== {title}: run {run_id} status={r['status']} model={r['model']['name']}")
    for it in r["items"]:
        print(f"  #{it['rank']:>2}  score={it['score']:.4f}  {it['job']['title'][:60]}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="careers_matching_qa_demo")
    ap.add_argument("--keep-serving", action="store_true")
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--port", type=int, default=0, help="fixed API port (default: free port)")
    args = ap.parse_args()
    cfg = q.Config()
    stack = q.Stack(cfg, args.db, OUT / f"demo-{int(time.time())}")
    if args.port:
        stack.port = args.port
        stack.client = q.Client(f"http://127.0.0.1:{args.port}/api")
    stack.drop_db()  # only ever this dedicated demo database
    stack.start()
    try:
        w = q.seed_world(stack, cfg, n_jobs=8, n_candidates=args.candidates)
        cand = w.candidates["A"]
        OUT.mkdir(exist_ok=True)
        (OUT / "demo-id-map.json").write_text(json.dumps(w.id_map, indent=2))
        print(f"API: http://127.0.0.1:{stack.port}/api   db={args.db}   repo={cfg.repo}")
        print(f"candidate dev token: Bearer dev:{cand['user'][0]}:{cand['user'][1]}")

        run1, got, cp = q.run_and_wait(stack, cand["user"])
        print(f"worker rc={cp.returncode} in {cp.elapsed:.1f}s; run {run1} -> {got.body['status']}")
        r1 = show("FIRST RUN", stack, cand["user"], run1)
        top = r1["items"][0]["job"]["id"]
        e = q.explanation(stack, cand["user"], run1, top, cand["user_id"]).body
        print(
            f"  explanation: {e['explanation_status']} {e['evidence_kind']}/"
            f"{e['attribution_method']} matched={e['matched_skills']} "
            f"not_evidenced={e['not_evidenced_skills']} evidence_items={len(e['evidence'])}"
        )
        rev1 = stack.db.match_scores.find_one({"run_id": q.oid(run1)})["candidate_revision"]

        # user edit on the imported local copy: select a reordered copy of the CV (same words)
        cur = stack.db.resumes.find_one({"_id": q.oid(cand["resume_id"])})["text"]
        up = stack.client.post(
            "/v1/resumes",
            user=cand["user"],
            files={
                "file": (
                    "edited.docx",
                    q.make_docx(cur[len(cur) // 2 :] + " " + cur[: len(cur) // 2]),
                    "application/octet-stream",
                )
            },
        )
        prof = stack.client.get("/v1/profiles/me", user=cand["user"]).body
        body = {
            "personal": prof["personal"],
            "career": {**prof["career"], "resumeId": up.body["id"]},
            "jobPreferences": prof["jobPreferences"],
        }
        assert stack.client.put("/v1/profiles/me", user=cand["user"], body=body).status == 200
        old = stack.client.get(f"/v1/me/matching-runs/{run1}", user=cand["user"]).body["status"]
        print(f"\nafter edit, previous run reads as: {old}")
        time.sleep(1.1)
        run2, got2, _ = q.run_and_wait(stack, cand["user"])
        show("RERUN AFTER EDIT", stack, cand["user"], run2)
        rev2 = stack.db.match_scores.find_one({"run_id": q.oid(run2)})["candidate_revision"]
        print(f"\ncandidate_revision changed: {rev1[:12]} -> {rev2[:12]}  ({rev1 != rev2})")

        if args.keep_serving:
            users = {}
            for label, c in w.candidates.items():
                if label != "A":  # give every extra candidate a completed run too
                    q.run_and_wait(stack, c["user"])
                users[label] = c["user"][0]
            (OUT / "ui_users.json").write_text(json.dumps(users))
            print("UI_USERS=" + json.dumps(users), flush=True)
            print("\nServing; Ctrl-C to stop.", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        stack.stop()


if __name__ == "__main__":
    main()
