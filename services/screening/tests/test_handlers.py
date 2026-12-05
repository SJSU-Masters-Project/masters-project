"""The worker's task kinds end to end on the local replica set, with the real models, the development Wikipedia
snapshot and the stand-in LLM endpoint (marked `models`)."""
import io
import json
import socket
import urllib.request
from pathlib import Path

import docx
import pandas as pd
import pytest
from bson import ObjectId

from screening import fake_llm, versions
from screening import queue as q
from screening.llm import Gateway
from screening.worker import Worker, load_models

pytestmark = pytest.mark.models
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "parity"
JOB, CANDIDATE = "32447", "10387"


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def as_docx(text):
    d = docx.Document()
    for line in text.split("\n"):
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def llm():
    port = _port()
    server, state = fake_llm.serve(port)
    yield f"http://127.0.0.1:{port}/v1", state
    server.shutdown()


PINNED = ("collection", "count", "content_sha256", "index_sha256")


@pytest.fixture(scope="module")
def shared(llm):
    """The development snapshot in its own database and the models built on it, once per module."""
    import os
    import uuid

    from screening.knowledge.dev import load_dev
    from screening.settings import database
    kdb = database(f"knowledge_test_{uuid.uuid4().hex[:8]}")
    try:
        kdb.client.admin.command("ping")
    except Exception:
        pytest.skip("no MongoDB replica set reachable at MONGODB_URI")
    os.environ.setdefault("SCREENING_ENV", "test")
    manifest = load_dev(kdb)
    record = versions.load("v1-dev")
    assert {k: manifest[k] for k in PINNED} == {k: record["knowledge"][k] for k in PINNED}
    models = load_models(record, knowledge_db=kdb, gateway=Gateway(record["llm"], key="test", url=llm[0]))
    yield kdb, record, models
    kdb.client.drop_database(kdb.name)


@pytest.fixture
def stack(db, tmp_path, monkeypatch, llm, shared):
    monkeypatch.setenv("RESUME_LOCAL_ROOT", str(tmp_path))
    url, state = llm
    state["outage"] = False
    kdb, record, models = shared
    models.gateway.db, models.gateway._checked_at = None, None  # the Worker below must attach the database
    q.ensure_indexes(db)
    versions.register(db, "v1-off")
    versions.dev_activate(db, "v1-dev")
    worker = Worker(db, "v1-dev", models, knowledge_db=kdb)
    uid = ObjectId()
    db.users.insert_one({"_id": uid, "status": "active"})
    resumes = pd.read_parquet(FIX / "resumes.parquet").set_index("id").text
    jobs = pd.read_parquet(FIX / "jobs.parquet").set_index("id").text

    def upload(tc_id, user=uid):
        rid = ObjectId()
        key = f"resumes/{user}/{rid}.docx"
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / key).write_bytes(as_docx(resumes[tc_id]))
        db.resumes.insert_one({"_id": rid, "user_id": user, "deleted_at": None, "text_status": "pending",
                               "sha256": tc_id, "storage": {"backend": "local", "key": key}})
        q.enqueue(db, "resume.extract", str(rid), user_id=user, resume_id=rid)
        return rid

    def post_job(tc_id, skills=()):
        jid = ObjectId()
        db.jobs.insert_one({"_id": jid, "title": jobs[tc_id].split("\n")[0], "description": jobs[tc_id],
                            "skills": list(skills), "status": "open", "revision": 1, "requirements_version": 0})
        q.enqueue(db, "job.process", f"{jid}:1")
        return jid

    def drain(limit=200):
        n = 0
        while worker.run_one():
            n += 1
            assert n < limit
        return n

    def freeze(jid, version=1):
        prop = db.requirement_proposals.find_one({"job_id": jid, "status": "proposed"})
        db.job_requirements.insert_one({"job_id": jid, "version": version, "from_revision": prop["revision"],
                                        "requirements": prop["requirements"],
                                        "occupation_uri": prop["occupation_uri"]})
        db.jobs.update_one({"_id": jid}, {"$set": {"requirements_version": version}})
        q.enqueue(db, "job.requirements_apply", f"{jid}:{version}")

    def apply(jid, rid, user=uid):
        aid = ObjectId()
        db.applications.insert_one({"_id": aid, "job_id": jid, "candidate_user_id": user, "resume_id": rid,
                                    "status": "new", "screen_revision": 1, "requirements_version": 0,
                                    "screening_status": "pending"})
        q.enqueue(db, "application.screen", f"{aid}:1", user_id=user, resume_id=rid)
        return aid

    return {"db": db, "worker": worker, "uid": uid, "upload": upload, "post_job": post_job, "drain": drain,
            "freeze": freeze, "apply": apply, "state": state, "url": url, "models": models}


def test_resume_gets_base_and_resolved_skills_with_citations_and_a_checked_suggestion(stack):
    db = stack["db"]
    rid = stack["upload"](CANDIDATE)
    stack["drain"]()
    ext = db.extracted_skills.find_one({"entity_id": rid})
    assert ext["resolved"] and ext["agents"] and ext["was_current"]
    resolved = [s for s in ext["skills"] if s["source"] == "resolved"]
    assert resolved, "agent U placed no term"
    cited = [s for s in resolved if s["citation"]]
    assert cited and all(c["citation"]["url"].startswith("https://en.wikipedia.org/wiki/")
                         and c["citation"]["licence"] == "CC BY-SA 4.0" for c in cited)
    assert db.term_resolutions.count_documents({"resume_ids": rid}) > 0
    text = db.resumes.find_one({"_id": rid})["text"]
    s = db.profile_suggestions.find_one({"resume_id": rid})
    assert s["suggestion"]["personal"]["fullName"] and s["suggestion"]["personal"]["fullName"] in text
    calls = list(db.llm_calls.find())
    assert calls and all(c["status"] == "ok" and c["pipeline_version"] == "v1-dev" for c in calls)
    assert not any(text[:40] in json.dumps(c, default=str) for c in calls)


def test_reusing_a_resolution_makes_no_new_call(stack):
    db = stack["db"]
    stack["upload"](CANDIDATE)
    stack["drain"]()
    before = stack["state"]["calls"]
    other = ObjectId()
    db.users.insert_one({"_id": other, "status": "active"})
    stack["upload"](CANDIDATE, other)
    stack["drain"]()
    assert stack["state"]["calls"] - before == 1  # only the profile suggestion; every term was cached
    assert db.term_resolutions.count_documents({"user_ids": other}) > 0


def test_job_proposal_weights_employer_entries_and_needs_a_match(stack):
    db = stack["db"]
    jid = stack["post_job"]("37020", [{"name": "budget management", "required": True},
                                      {"name": "Zorblax tooling", "required": False}])
    stack["drain"]()
    prop = db.requirement_proposals.find_one({"job_id": jid})
    assert prop["status"] == "proposed" and prop["revision"] == 1
    sources = {r["source"] for r in prop["requirements"]}
    assert "description" in sources and sources & {"employer", "both"}
    assert {r["weight"] for r in prop["requirements"]} <= {1.0, 0.5}
    (miss,) = prop["needs_match"]
    assert miss["name"] == "Zorblax tooling" and len(miss["candidates"]) == 5


def test_a_job_edit_supersedes_the_older_proposal_task(stack):
    db = stack["db"]
    jid = stack["post_job"]("37020")
    db.jobs.update_one({"_id": jid}, {"$set": {"revision": 2}})
    stack["drain"]()
    assert db.tasks.find_one({"key": f"{jid}:1"})["outcome"] == "superseded"
    assert db.requirement_proposals.count_documents({"job_id": jid}) == 0


def test_freeze_screens_open_applications_and_base_coverage_equals_the_study(stack):
    db = stack["db"]
    rid = stack["upload"](CANDIDATE)
    jid = stack["post_job"](JOB)
    aid = stack["apply"](jid, rid)
    stack["drain"]()
    app = db.applications.find_one({"_id": aid})
    assert app["screening_status"] == "waiting" and app["requirements_version"] == 0  # nothing frozen yet
    stack["freeze"](jid)
    stack["drain"]()
    app = db.applications.find_one({"_id": aid})
    assert app["requirements_version"] == 1 and app["screen_revision"] == 2 and app["screening_status"] == "screened"
    ev = db.match_evaluations.find_one({"_id": app["current_evaluation_id"]})
    study = pd.read_parquet(FIX / "scores.parquet").set_index(["job_id", "profile_id"]).loc[(JOB, CANDIDATE)]
    assert ev["scores"]["base"] == pytest.approx(study.score_B, abs=1e-12)
    assert ev["scores"]["base"] <= ev["scores"]["with_u"] <= ev["scores"]["final"]
    assert ev["agents_ran"] and ev["was_current"]
    text = db.resumes.find_one({"_id": rid})["text"]
    for r in ev["requirements"]:
        if r["route"] == "inferred":
            assert r["evidence"]["quote"] in text and r["credit"] == 0.5


def test_employer_only_requirements_give_two_coverage_values(stack):
    db = stack["db"]
    rid = stack["upload"](CANDIDATE)
    jid = stack["post_job"](JOB, [{"name": "pastry baking", "required": True}])
    stack["drain"]()
    stack["freeze"](jid)
    aid = stack["apply"](jid, rid)
    db.applications.update_one({"_id": aid}, {"$set": {"requirements_version": 1}})
    stack["drain"]()
    ev = db.match_evaluations.find_one({"application_id": aid})
    assert ev["scores"]["base"] != ev["scores_description_only"]["base"]


def test_a_hidden_skill_is_neither_evidence_nor_a_held_skill(stack):
    db = stack["db"]
    rid = stack["upload"](CANDIDATE)
    jid = stack["post_job"](JOB)
    stack["drain"]()
    stack["freeze"](jid)
    aid = stack["apply"](jid, rid)
    db.applications.update_one({"_id": aid}, {"$set": {"requirements_version": 1}})
    stack["drain"]()
    ev = db.match_evaluations.find_one({"application_id": aid})
    linked = [r for r in ev["requirements"] if r["route"] == "linked"]
    assert linked
    hidden = linked[0]["esco_uri"]
    db.skill_corrections.insert_one({"user_id": stack["uid"], "esco_uri": hidden, "action": "hide"})
    app = db.applications.find_one_and_update({"_id": aid}, {"$inc": {"screen_revision": 1}},
                                              return_document=True)
    q.enqueue(db, "application.screen", f"{aid}:{app['screen_revision']}", user_id=stack["uid"], resume_id=rid)
    stack["drain"]()
    ev2 = db.match_evaluations.find_one({"_id": db.applications.find_one({"_id": aid})["current_evaluation_id"]})
    row = next(r for r in ev2["requirements"] if r["esco_uri"] == hidden)
    assert row["route"] != "linked"
    assert all((r["evidence"] or {}).get("held_uri") != hidden for r in ev2["requirements"])


def test_an_llm_outage_keeps_base_skills_and_returns_resolution_without_an_attempt(stack):
    db, state = stack["db"], stack["state"]
    state["outage"] = True
    stack["worker"].models.gateway._checked_at = None
    rid = stack["upload"](CANDIDATE)
    stack["drain"]()
    ext = db.extracted_skills.find_one({"entity_id": rid})
    assert ext["skills"] and not ext["resolved"]  # base skills are there at once
    task = db.tasks.find_one({"kind": "resume.resolve", "key": str(rid)})
    assert task["status"] == "queued" and task["attempts"] == 0  # not even leased while the endpoint fails
    assert db.term_resolutions.count_documents({}) == 0  # an outage is never stored as a decision
    state["outage"] = False
    stack["worker"].models.gateway._checked_at = None
    stack["drain"]()
    assert db.extracted_skills.find_one({"entity_id": rid})["resolved"]


def test_an_outage_during_a_task_takes_its_attempt_back(stack):
    db, state = stack["db"], stack["state"]
    rid = stack["upload"](CANDIDATE)
    worker = stack["worker"]
    assert worker.run_one()  # resume.extract
    state["outage"] = True  # the endpoint check passed an hour ago; calls now fail
    assert worker.run_one()
    task = db.tasks.find_one({"kind": "resume.resolve", "key": str(rid)})
    assert task["status"] == "queued" and task["attempts"] == 0 and task["outage_since"] is not None
    assert db.llm_calls.count_documents({"status": "outage"}) >= 1
    state["outage"] = False


def test_the_agents_off_version_makes_no_call_and_keeps_exact_label_placements(stack, llm):
    db = stack["db"]
    versions.dev_activate(db, "v1-off")
    off = load_models(versions.load("v1-off"))
    worker = Worker(db, "v1-off", off)
    before = stack["state"]["calls"]
    rid = stack["upload"](CANDIDATE)
    while worker.run_one():
        pass
    ext = db.extracted_skills.find_one({"entity_id": rid, "pipeline_version": "v1-off"})
    assert ext["resolved"] and not ext["agents"]
    paths = {s.get("path") for s in ext["skills"] if s["source"] == "resolved"}
    assert paths <= {"alias", "version"} and paths
    assert db.profile_suggestions.count_documents({"resume_id": rid}) == 0
    assert stack["state"]["calls"] == before


def test_fake_endpoint_lists_answer_the_pin_check(stack):
    with urllib.request.urlopen(f"{stack['url']}/endpoints/zdr") as r:
        assert json.loads(r.read())["data"][0]["provider_name"] == "DeepInfra"
