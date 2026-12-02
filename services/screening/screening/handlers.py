"""What the worker does for each task kind. Each handler computes outside any transaction, then writes every
derived document inside the task's fenced completion (screening.queue.complete)."""
import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote as _url_quote

from bson import ObjectId
from pymongo import ReturnDocument

from screening import queue as q
from screening import storage
from screening.pipeline import context_of, documents, evidence_sets, job_requirements
from screening.recorded import recorded
from screening.score import score as coverage
from screening.score import section_kind, sections
from screening.textread import Refused, extract_text, is_english

ROOT = Path(__file__).resolve().parents[1]


def _code_identity():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    lock = ROOT / "uv.lock"
    return {"commit": commit, "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None}


CODE = _code_identity()


class Models:
    """The taggers and linker, loaded once per worker."""

    def __init__(self, taggers, linker, labels):
        self.taggers, self.linker, self.labels = taggers, linker, labels


def resume_extract(db, task, models):
    """Text, language flag and base extraction for one resume (design section 5, `resume.extract`)."""
    resume = db.resumes.find_one({"_id": task["resume_id"]})
    try:
        text, _ = extract_text(storage.read(resume["storage"]))
        status, reason = ("done" if text else "empty"), None
    except Refused as e:
        text, status, reason = "", "failed", e.reason
    english = is_english(text) if text else True
    skills, unlinked = [], []
    if text:
        spans = documents([str(task["resume_id"])], [text], models.taggers, models.linker)
        for r in spans.itertuples(index=False):
            row = {"span": r.text, "start": int(r.start), "end": int(r.end), "kind": r.kind,
                   "segment": context_of(text, r.start)}
            if r.similarity > models.linker.threshold:
                skills.append({**row, "label": models.labels[r.nearest], "esco_uri": r.nearest,
                               "score": float(r.similarity), "source": "linked", "citation": None})
            else:
                unlinked.append({**row, "best_label": models.labels[r.nearest], "best_score": float(r.similarity),
                                 "outcome": None})
    now = datetime.now(UTC)
    doc_key = {"entity_type": "resume", "entity_id": task["resume_id"], "backend": "agentic",
               "pipeline_version": task["pipeline_version"]}

    def write(session):
        doc = db.extracted_skills.find_one_and_update(
            doc_key,
            {"$setOnInsert": {**doc_key, "user_id": task["user_id"], "run_id": task["_id"], "skills": skills,
                              "unlinked_spans": unlinked, "resolved": False, "code": CODE, "created_at": now},
             "$set": {"was_current": True}},
            upsert=True, session=session, return_document=ReturnDocument.AFTER)
        db.resumes.update_one({"_id": task["resume_id"]}, {"$set": {
            "text": text, "text_status": status, "text_chars": len(text), "text_failure": reason,
            "language_flag": None if english else "not_english", "processing_status": "extracted",
            "current_extraction_id": doc["_id"], "updated_at": now}}, session=session)
        if text:
            q.enqueue(db, "resume.resolve", str(task["resume_id"]), session=session, user_id=task["user_id"],
                      resume_id=task["resume_id"])
        return status

    return q.complete(db, task, write)


HANDLERS = {"resume.extract": resume_extract}


# Prototype handlers: term resolution, job requirements and screening. Agent answers come from the recorded run
# (screening.recorded) while no model is served; the live agents replace those lookups.


OMEGA = 0.5


def _version(db, task):
    return db.pipeline_versions.find_one({"version": task["pipeline_version"]}) or {}


def _wiki_url(title):
    return f"https://en.wikipedia.org/wiki/{_url_quote(title.replace(' ', '_'))}" if title else None


def _open_applications(db, resume_id, session=None):
    return db.applications.find({"resume_id": resume_id, "status": {"$nin": ["withdrawn"]}}, session=session)


def _enqueue_screens(db, apps, session):
    for a in apps:
        q.enqueue(db, "application.screen", f"{a['_id']}:{a['screen_revision']}", session=session,
                  user_id=a["candidate_user_id"], resume_id=a["resume_id"])


def resume_resolve(db, task, models):
    """Agent U on every unlinked span: the exact-label shortcut, then the agent's decision."""
    resume = db.resumes.find_one({"_id": task["resume_id"]})
    ext = db.extracted_skills.find_one({"entity_id": task["resume_id"], "pipeline_version": task["pipeline_version"]})
    if ext is None:
        def wait(session):
            q.enqueue(db, "resume.extract", str(task["resume_id"]), session=session, user_id=task["user_id"],
                      resume_id=task["resume_id"])
            return "waiting"
        return q.complete(db, task, wait)
    agents = bool(_version(db, task).get("agents"))
    rec = recorded() if agents else None
    pid = rec.profile_for(resume["text"]) if rec else None
    skills, unlinked, held = list(ext["skills"]), [], {s["esco_uri"] for s in ext["skills"]}
    for u in ext["unlinked_spans"]:
        uri, path = models.resolver._cheap(u["span"])
        record = None
        if uri:
            record = {"outcome": "esco_skill", "uri": uri, "path": path, "passage": None, "revision": None}
        elif pid is not None:
            record = rec.resolution(pid, u["span"], u["start"])
        u = dict(u, outcome=record and record["outcome"], path=record and record["path"])
        if record and record["outcome"] == "esco_skill" and record["uri"]:
            skills.append({"span": u["span"], "start": u["start"], "end": u["end"], "kind": u["kind"],
                           "segment": u["segment"], "label": models.labels[record["uri"]],
                           "esco_uri": record["uri"], "score": None, "source": "resolved",
                           "citation": record["passage"] and {"title": record["passage"],
                                                              "revision": record["revision"],
                                                              "url": _wiki_url(record["passage"])},
                           "already_held": record["uri"] in held})
        elif record and record["outcome"] == "skill_outside_esco":
            u["citation"] = {"title": record["passage"], "url": _wiki_url(record["passage"])}
        unlinked.append(u)

    def write(session):
        db.extracted_skills.update_one({"_id": ext["_id"]}, {"$set": {
            "skills": skills, "unlinked_spans": unlinked, "resolved": True, "agents": agents,
            "recorded_profile": pid}}, session=session)
        db.resumes.update_one({"_id": task["resume_id"]}, {"$set": {"processing_status": "resolved"}},
                              session=session)
        _enqueue_screens(db, _open_applications(db, task["resume_id"], session), session)
        return "resolved"

    return q.complete(db, task, write)


def job_process(db, task, models):
    """The job's requirements from its description, by section: required 1, optional 0.5, offers dropped."""
    job = db.jobs.find_one({"_id": ObjectId(task["key"])})
    text = job.get("description") or ""
    jid = str(job["_id"])
    spans = documents([jid], [text], models.taggers, models.linker)
    reqs, _ = job_requirements({jid: text}, spans) if len(spans) else ({}, {})
    reqs = reqs.get(jid, {})
    secs = sections(text)
    detail = {}
    for r in spans.itertuples(index=False):
        if r.nearest in reqs and r.similarity > models.linker.threshold and r.nearest not in detail:
            detail[r.nearest] = {"span": r.text, "sentence": context_of(text, r.start),
                                 "section": section_kind(secs, r.start)}
    rec = recorded()
    requirements = [{"esco_uri": u, "label": models.labels[u], "weight": w, **detail.get(u, {})}
                    for u, w in sorted(reqs.items(), key=lambda x: (-x[1], models.labels[x[0]]))]

    def write(session):
        db.requirement_proposals.update_one(
            {"job_id": job["_id"], "pipeline_version": task["pipeline_version"]},
            {"$set": {"requirements": requirements, "status": "proposed", "updated_at": datetime.now(UTC),
                      "recorded_job": rec.job_for(text) if rec else None, "code": CODE}},
            upsert=True, session=session)
        return f"{len(requirements)} requirements"

    return q.complete(db, task, write)


def application_screen(db, task, models):
    """Coverage of the job's frozen requirements by the resume: base, with agent U, with agent T, with both."""
    app_id, revision = task["key"].split(":")
    app = db.applications.find_one({"_id": ObjectId(app_id)})
    frozen = db.job_requirements.find_one({"job_id": app["job_id"]}, sort=[("version", -1)])
    ext = db.extracted_skills.find_one({"entity_id": app["resume_id"], "pipeline_version": task["pipeline_version"]})
    if frozen is None or ext is None or not ext.get("resolved"):
        def wait(session):
            if ext is None or not ext.get("resolved"):
                q.enqueue(db, "resume.resolve", str(app["resume_id"]), session=session,
                          user_id=app["candidate_user_id"], resume_id=app["resume_id"])
            db.applications.update_one({"_id": app["_id"]}, {"$set": {"screening_status": "waiting"}},
                                       session=session)
            return "waiting"
        return q.complete(db, task, wait)
    reqs = {r["esco_uri"]: r["weight"] for r in frozen["requirements"]}
    linked = {s["esco_uri"]: s for s in ext["skills"] if s["source"] == "linked"}
    resolved = {s["esco_uri"]: s for s in ext["skills"] if s["source"] == "resolved"}
    agents = bool(_version(db, task).get("agents"))
    rec = recorded() if agents else None
    inferred_rows = []
    if rec and ext.get("recorded_profile") and frozen.get("recorded_job"):
        uncovered = set(reqs) - set(linked)
        inferred_rows = [r for r in rec.inferred(ext["recorded_profile"], frozen["recorded_job"])
                         if r["uri"] in uncovered]
    sets = evidence_sets({u: 1.0 for u in linked}, set(resolved),
                         [r["uri"] for r in inferred_rows if r["run"] == "base"],
                         [r["uri"] for r in inferred_rows if r["run"] == "both"], OMEGA)
    scores = {k: coverage(reqs, v) for k, v in sets.items()}
    inferred_by = {}
    for r in inferred_rows:
        inferred_by.setdefault(r["uri"], r)
    breakdown = []
    for r in frozen["requirements"]:
        u = r["esco_uri"]
        if u in linked:
            route = {"route": "linked", "credit": 1.0, "span": linked[u]["span"], "sentence": linked[u]["segment"]}
        elif u in resolved:
            s = resolved[u]
            route = {"route": "resolved", "credit": 1.0, "span": s["span"], "sentence": s["segment"],
                     "passage": s.get("citation")}
        elif u in inferred_by:
            i = inferred_by[u]
            route = {"route": "inferred", "credit": OMEGA, "quote": i["quote"], "relation": i["relation"],
                     "evidence_label": models.labels.get(i["evidence"], i["evidence"])}
        else:
            route = {"route": "missing", "credit": 0.0}
        breakdown.append({"esco_uri": u, "label": r["label"], "weight": r["weight"], **route})
    now = datetime.now(UTC)

    def write(session):
        cur = db.applications.find_one({"_id": app["_id"]}, {"screen_revision": 1}, session=session)
        if str(cur["screen_revision"]) != revision:
            raise q.Superseded(task["_id"])
        ev = db.match_evaluations.insert_one({
            "application_id": app["_id"], "job_id": app["job_id"], "candidate_user_id": app["candidate_user_id"],
            "resume_id": app["resume_id"], "screen_revision": int(revision),
            "pipeline_version": task["pipeline_version"],
            "requirements_version": frozen["version"], "agents_ran": agents, "was_current": True,
            "scores": {"base": scores["B"], "with_u": scores["BU"], "with_t": scores["BT"],
                       "final": scores["BTU"]},
            "requirements": breakdown, "code": CODE, "created_at": now}, session=session).inserted_id
        db.applications.update_one({"_id": app["_id"]}, {"$set": {
            "current_evaluation_id": ev, "screening_status": "screened", "coverage": scores["BTU"]}}, session=session)
        return "screened"

    return q.complete(db, task, write)


HANDLERS.update({"resume.resolve": resume_resolve, "job.process": job_process,
                 "application.screen": application_screen})
