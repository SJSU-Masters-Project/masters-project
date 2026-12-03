"""Seed the local prototype with public TalentCLEF jobs and resumes, through the careers API, so a demo replays the
same way every time. Refuses to run outside a local or test environment.

    SCREENING_ENV=local uv run python tools/seed_demo.py                 # post jobs, upload resumes, apply
    SCREENING_ENV=local uv run python tools/seed_demo.py --reset           # clear the main candidate's resumes,
                                                                            # applications and added skills, and
                                                                            # remove the jobs posted during a demo
    SCREENING_ENV=local uv run python tools/seed_demo.py --apply 36044     # candidates apply to the open job whose
                                                                            # description is that TalentCLEF job

The employer account posts the jobs and saves the requirements the worker proposes; candidate accounts upload
their resumes as Word files and apply. The main demo candidate (demo.candidate@example.com) gets resume 10004 and
does not apply, so the demo can show applying. `--docx DIR` writes the resumes used here as Word files.
"""
import io
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import docx

from screening.settings import is_development

API = "http://localhost:8000"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "parity"  # TalentCLEF texts, CC BY 4.0
EMPLOYER = "demo.employer@example.com"
MAIN_CANDIDATE = ("demo.candidate@example.com", "10015")
JOBS = {  # TalentCLEF job id -> candidates (resume ids) who apply
    "32447": ["10387", "10687", "14640", "9483", "17658", "19021"],
    "37020": ["11525", "14802", "14123", "18064"],
}
LATER = {"36044": ["3207", "3487", "1575", "4303", "988"]}  # posted during the demo, then --apply
NOTICE = {"notice_accepted": True}  # the candidate has read the notice shown before applying
JOB_SKILLS = {"32447": ["HVAC design", "AutoCAD"], "37020": ["budget management", "facility management"]}


def resume_text(resume_id):
    import pandas as pd
    return pd.read_parquet(FIXTURE / "resumes.parquet").set_index("id").text[resume_id]


def job_texts():
    import pandas as pd
    return pd.read_parquet(FIXTURE / "jobs.parquet").set_index("id").text


def call(method, path, email, role, body=None, form=None):
    headers = {"Authorization": f"Bearer dev:{email}:{role}"}
    data = None
    if form is not None:
        boundary = uuid.uuid4().hex
        name, content = form
        data = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                "Content-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n\r\n"
                ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{API}/api/v1{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> {e.code} {e.read()[:300]!r}") from e


def as_docx(text):
    d = docx.Document()
    for line in text.split("\n"):
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def upload(email, resume_id):
    text = resume_text(resume_id)
    call("GET", "/me", email, "candidate")
    first = text.strip().split("\n")[0].strip()
    profile = {"personal": {"fullName": first}}
    try:
        call("PUT", "/profiles/me", email, "candidate", body=profile)
    except RuntimeError:
        pass  # the profile contract may need more fields; the name then falls back to the email
    return call("POST", "/resumes", email, "candidate", form=(f"resume_{resume_id}.docx", as_docx(text)))


def proposed(requirements):
    return requirements if requirements["status"] == "proposed" else None


def wait_for(fn, what, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        out = fn()
        if out:
            return out
        time.sleep(2)
    raise TimeoutError(f"timed out waiting for {what}")


def main():
    if not is_development():
        sys.exit("refused: the demo seed runs only in a local or test environment")

    jobs = job_texts()
    call("GET", "/me", EMPLOYER, "employer")
    try:
        call("POST", "/companies", EMPLOYER, "employer", body={"name": "Demo Engineering Group", "website": "https://example.com"})
    except RuntimeError as e:
        if "409" not in str(e):
            raise
    posted = {}
    for jid in JOBS:
        text = jobs[jid]
        title = text.strip().split("\n")[0].strip()[:120]
        job = call("POST", "/jobs", EMPLOYER, "employer", body={
            "title": title, "description": text, "location": "Remote", "work_mode": "remote",
            "employment_type": "full_time", "openings": 2,
            "skills": [{"name": s, "required": True} for s in JOB_SKILLS[jid]]})
        path = f"/jobs/{job['id']}/requirements"
        proposal = wait_for(lambda p=path: proposed(call("GET", p, EMPLOYER, "employer")), f"requirements of {title}")
        keep = [{"esco_uri": r["esco_uri"], "weight": r["weight"]} for r in proposal["proposed"]]
        call("PUT", path, EMPLOYER, "employer", body={"requirements": keep})
        call("POST", f"/jobs/{job['id']}/publish", EMPLOYER, "employer")
        posted[jid] = job["id"]
        print(f"job {title}: posted, requirements frozen, published")
    email, rid = MAIN_CANDIDATE
    upload(email, rid)
    print(f"main candidate {email}: resume {rid} uploaded")
    for jid, people in JOBS.items():
        for rid in people:
            email = f"candidate.{rid}@example.com"
            upload(email, rid)
            call("POST", f"/jobs/{posted[jid]}/applications", email, "candidate", body=NOTICE)
        print(f"{len(people)} candidates applied to job {jid}")


def reset():

    from screening.settings import database

    db = database()
    texts = job_texts()
    for tc_job in LATER:
        title = texts[tc_job].strip().split("\n")[0].strip()
        for job in db.jobs.find({"title": title}):
            apps = [a["_id"] for a in db.applications.find({"job_id": job["_id"]})]
            db.match_evaluations.delete_many({"application_id": {"$in": apps}})
            db.applications.delete_many({"_id": {"$in": apps}})
            for name in ("job_requirements", "requirement_proposals"):
                db[name].delete_many({"job_id": job["_id"]})
            db.tasks.delete_many({"key": {"$regex": f"^({str(job['_id'])}|{'|'.join(map(str, apps)) or '-'})"}})
            db.jobs.delete_one({"_id": job["_id"]})
            print(f"removed job {title} and {len(apps)} applications")
    user = db.users.find_one({"email": MAIN_CANDIDATE[0]})
    if user is None:
        return
    resumes = [r["_id"] for r in db.resumes.find({"user_id": user["_id"]})]
    apps = [a["_id"] for a in db.applications.find({"candidate_user_id": user["_id"]})]
    db.match_evaluations.delete_many({"application_id": {"$in": apps}})
    db.applications.delete_many({"_id": {"$in": apps}})
    db.extracted_skills.delete_many({"entity_id": {"$in": resumes}})
    db.tasks.delete_many({"resume_id": {"$in": resumes}})
    db.resumes.delete_many({"_id": {"$in": resumes}})
    cleared = {"$set": {"sections": [], "career.skills": []}, "$unset": {"career.resumeId": ""}}
    db.profiles.update_one({"user_id": user["_id"]}, cleared)
    print(f"cleared {len(resumes)} resumes and {len(apps)} applications of {MAIN_CANDIDATE[0]}")


def apply_later(tc_job):

    text = job_texts()[tc_job]
    title = text.strip().split("\n")[0].strip()
    jobs = call("GET", "/jobs?limit=100", EMPLOYER, "employer")["items"]
    job = next(j for j in jobs if j["title"] == title)
    for rid in LATER[tc_job]:
        email = f"candidate.{rid}@example.com"
        upload(email, rid)
        call("POST", f"/jobs/{job['id']}/applications", email, "candidate", body=NOTICE)
        print(f"{email} applied to {title}")
        time.sleep(1.5)


if __name__ == "__main__":
    if "--api" in sys.argv:
        API = sys.argv[sys.argv.index("--api") + 1]
    if not is_development():
        sys.exit("refused: the demo seed runs only in a local or test environment")
    if "--docx" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--docx") + 1])
        out.mkdir(parents=True, exist_ok=True)
        rid = MAIN_CANDIDATE[1]
        (out / f"resume_{rid}.docx").write_bytes(as_docx(resume_text(rid)))
        (out / "job_36044.txt").write_text(job_texts()["36044"])
    elif "--reset" in sys.argv:
        reset()
    elif "--apply" in sys.argv:
        apply_later(sys.argv[sys.argv.index("--apply") + 1])
    else:
        main()
