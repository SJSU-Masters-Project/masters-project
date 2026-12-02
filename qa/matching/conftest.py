"""Session fixtures: one real server + dedicated database; seeded Djinni world."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qa_lib as q  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


@pytest.fixture(scope="session")
def cfg():
    return q.Config()


@pytest.fixture(scope="session")
def stack(cfg):
    run = f"{int(time.time())}"
    db_name = f"careers_matching_qa_{run}_{os.getpid()}"
    st = q.Stack(cfg, db_name, OUT / f"session-{run}")
    st.start()
    q.note(f"server http://127.0.0.1:{st.port} db={db_name} repo={cfg.repo}")
    yield st
    st.stop()
    if os.environ.get("QA_KEEP_DB") != "1":
        st.drop_db()


@pytest.fixture(scope="session")
def world(stack, cfg):
    """Real Djinni world (A, B, C: raw resume only, no chips/headline) + one SYNTHETIC fixture.

    Synthetic fixture S (clearly labelled, never part of the demo): a Djinni CV text plus
    invented profile chips, and one probe job (Djinni text, invented structured skill list).
    It exists only to test that a profile declaration is never reported as resume text.
    """
    w = q.seed_world(stack, cfg, n_jobs=8, n_candidates=3)
    cv = q.pick_cvs(cfg, 4)[3]
    s_user = ("qa-synthetic-s@example.test", "candidate")
    resume_text_probe = cv["text"]
    in_cv = q.skills_in(resume_text_probe, limit=1)[0]
    profile_only = next(
        t for t in ("Kubernetes", "Terraform", "Ansible", "Kafka")
        if not q.skill_regex(t).search(resume_text_probe)
    )  # fmt: skip
    s = q.upload_candidate(stack, s_user, cv, "S", chips=[in_cv, profile_only],
                           headline="SYNTHETIC FIXTURE")  # fmt: skip
    s["synthetic"] = True
    w.synthetic = s
    base = dict(w.jobs[0]["payload"])
    base["title"] = "SYNTHETIC probe: structured skills on Djinni text"
    base["skills"] = [{"name": profile_only, "required": True}, {"name": in_cv, "required": True}]
    r = stack.client.post("/v1/jobs", user=w.employer, body=base)
    assert r.status == 201, r.raw
    pid = r.body["id"]
    assert stack.client.post(f"/v1/jobs/{pid}/publish", user=w.employer).status == 200
    w.probe = {"portal_id": pid, "profile_only": profile_only, "in_cv": in_cv}
    return w


@pytest.fixture(scope="session")
def A(world):
    return world.candidates["A"]


@pytest.fixture(scope="session")
def B(world):
    return world.candidates["B"]


@pytest.fixture(scope="session")
def C(world):
    return world.candidates["C"]


@pytest.fixture(scope="session")
def first_run(stack, A, world):
    """Candidate A: request (no inference yet) -> real worker -> completed. Captures phases."""
    req = q.request_run(stack, A["user"])
    assert req.status == 202, req.raw
    run_id = req.body["run_id"]
    before = stack.client.get(f"/v1/me/matching-runs/{run_id}", user=A["user"])
    scores_before = stack.db.match_scores.count_documents({"run_id": q.oid(run_id)})
    dup = q.request_run(stack, A["user"])
    time.sleep(1.0)
    still = stack.client.get(f"/v1/me/matching-runs/{run_id}", user=A["user"])
    cp = stack.run_worker("--drain")
    after = stack.client.get(f"/v1/me/matching-runs/{run_id}", user=A["user"])
    return {
        "run_id": run_id,
        "req": req,
        "before": before,
        "still": still,
        "scores_before": scores_before,
        "dup": dup,
        "cp": cp,
        "after": after,
    }


def independent_scores(stack, cfg, user_id, job_ids):
    """Recompute cosine with an independent script in the worker interpreter."""
    here = Path(__file__).resolve().parent / "verify_minilm.py"
    cp = subprocess.run(
        [cfg.worker_py, str(here), cfg.mongo_uri, stack.db_name, user_id, ",".join(job_ids)],
        env=stack.worker_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert cp.returncode == 0, cp.stderr[-1500:]
    return json.loads(cp.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="session")
def s_run(stack, world, first_run):
    """Real worker run for the synthetic fixture candidate S (after A's run exists)."""
    S = world.synthetic
    run_id, run, cp = q.run_and_wait(stack, S["user"])
    assert cp.returncode == 0 and run.body["status"] == "done", (run.raw, cp.stderr[-1500:])
    return run_id
