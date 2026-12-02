"""Black-box QA harness for the live matching flow (request -> worker -> result -> API).

Nothing here imports the application, the worker or the model. The system under test is
driven through its real interfaces only:

* HTTP against a real ``manage.py runserver`` process (existing dev bearer auth, never disabled);
* the real worker CLI (``python -m services.matching_worker``) as a separate process;
* MongoDB for seeding *fault injection* (tampering with stored rows to prove readers reject
  them) and for reading back what the worker actually persisted.

Everything is configured by environment so it never depends on one person's home directory:

QA_REPO            checkout under test (default: sibling ``sprint-matching-integration``)
QA_BACKEND_PY      interpreter with Django/pymongo/python-docx (default: the repo's ``.venv``)
QA_WORKER_PY       interpreter with torch + sentence-transformers (default: research venv)
QA_WORKER_EXTRA_PYTHONPATH  extra site dir that provides pymongo to the worker interpreter
QA_MONGO_URI       default ``mongodb://127.0.0.1:27017``
QA_DJINNI_DOCS     directory with jobs.jsonl / cvs.jsonl (registered Djinni documents)
QA_KEEP_DB=1       keep the per-session test database for post-mortem inspection
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parents[2]  # .../Project  (QA worktree lives beneath it)

DEFAULT_MODEL = "minilm_cosine_v1"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


# --------------------------------------------------------------------------- configuration
@dataclass
class Config:
    repo: Path = field(
        default_factory=lambda: Path(
            _env("QA_REPO", str(PROJECT_DIR / "sprint-matching-integration"))
        )
    )
    backend_py: str = field(
        default_factory=lambda: _env(
            "QA_BACKEND_PY", str(PROJECT_DIR / "masters-project" / ".venv" / "bin" / "python")
        )
    )
    worker_py: str = field(
        default_factory=lambda: _env(
            "QA_WORKER_PY",
            str(PROJECT_DIR / "explainability-fairness-audit" / ".venv" / "bin" / "python"),
        )
    )
    worker_extra_path: str = field(
        default_factory=lambda: _env(
            "QA_WORKER_EXTRA_PYTHONPATH", str(PROJECT_DIR / "sprint-runtime" / "worker-deps")
        )
    )
    dev_job_ids_file: Path = field(
        default_factory=lambda: Path(
            _env("QA_DEV_JOB_IDS", str(PROJECT_DIR / "sprint-runtime" / "development_job_ids.json"))
        )
    )
    mongo_uri: str = field(
        default_factory=lambda: _env("QA_MONGO_URI", "mongodb://127.0.0.1:27017")
    )
    djinni_docs: Path = field(
        default_factory=lambda: Path(
            _env("QA_DJINNI_DOCS", str(PROJECT_DIR / "Masters-Labeling" / "pairs" / "docs"))
        )
    )

    @property
    def backend_dir(self) -> Path:
        return self.repo / "backend"


# --------------------------------------------------------------------------- Djinni subset
# A small, fixed lexicon. A required skill is only ever declared for a job when the literal
# term occurs in that job's own description, so every evidence claim is checkable by hand.
LEXICON = [
    "Python", "Java", "JavaScript", "TypeScript", "React", "Node.js", "SQL", "PostgreSQL",
    "MySQL", "MongoDB", "Docker", "Kubernetes", "AWS", "Azure", "Git", "Linux", "REST",
    "Django", "Flask", "Spring", "Angular", "Vue", "Redis", "Kafka", "Jenkins", "CI/CD",
    "Selenium", "Agile", "Scrum", "Jira", "Figma", "Excel", "C++", "C#", ".NET", "PHP",
    "Ruby", "Go", "Swift", "Kotlin", "HTML", "CSS", "GraphQL", "Terraform", "Ansible",
]  # fmt: skip


def skill_regex(skill: str) -> re.Pattern[str]:
    """Independent (QA-owned) boundary-aware skill matcher."""
    pre = r"(?<![A-Za-z0-9_])"
    post = r"(?![A-Za-z0-9_+#])" if skill[-1].isalnum() else r"(?![A-Za-z0-9_])"
    return re.compile(pre + re.escape(skill) + post, re.IGNORECASE)


def skills_in(text: str, limit: int | None = None) -> list[str]:
    hits = []
    for skill in LEXICON:
        m = skill_regex(skill).search(text)
        if m:
            hits.append((m.start(), skill))
    out = [s for _, s in sorted(hits)]
    return out[:limit] if limit else out


def _stable_key(seed: str, ident: str) -> str:
    return hashlib.sha256(f"{seed}:{ident}".encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


REQ_HEADER = re.compile(r"\bRequirements?\s*:", re.I)
SECTION_END = re.compile(
    r"\b(What you will do|Responsibilities|We offer|What we offer|Our offer|Nice to have|"
    r"Would be a plus|Benefits|About (us|the project)|Duties|Conditions)\s*:",
    re.I,
)


def requirement_span(text: str) -> tuple[int, int] | None:
    """Explicit 'Requirements:' section of a Djinni job text (None if the text has none)."""
    m = REQ_HEADER.search(text)
    if not m:
        return None
    end = SECTION_END.search(text, m.end())
    return m.end(), (end.start() if end else len(text))


def required_skills_with_provenance(text: str) -> list[dict]:
    """Lexicon terms literally present in the Requirements section, with their offsets."""
    span = requirement_span(text)
    if not span:
        return []
    out = []
    for skill in LEXICON:
        m = skill_regex(skill).search(text, span[0], span[1])
        if m:
            out.append({"skill": skill, "section": "Requirements", "start": m.start(),
                        "end": m.end(), "quote": text[m.start():m.end()]})  # fmt: skip
    return sorted(out, key=lambda r: r["start"])[:4]


def dev_job_ids(cfg: Config) -> set[str]:
    """Native Djinni ids of the development jobs. Anything else (test/historical) is off-limits."""
    return set(json.loads(cfg.dev_job_ids_file.read_text()))


def pick_jobs(cfg: Config, n: int, seed: str = "qa-matching-v1", with_requirements=True):
    allow = dev_job_ids(cfg)
    rows = [
        r
        for r in read_jsonl(cfg.djinni_docs / "jobs.jsonl")
        if r["id"] in allow
        and bool(required_skills_with_provenance(r["text"])) == with_requirements
    ]
    rows.sort(key=lambda r: _stable_key(seed, r["id"]))
    return rows[:n]


def pick_cvs(cfg: Config, n: int, seed: str = "qa-matching-v1") -> list[dict]:
    """Deterministic CV subset. No CV allowlist exists; selection uses only text size/skill
    presence (never labels), so evidence checks are non-vacuous."""
    rows = [
        r
        for r in read_jsonl(cfg.djinni_docs / "cvs.jsonl")
        if len(skills_in(r["text"])) >= 3 and 600 <= len(r["text"]) <= 6000
    ]
    rows.sort(key=lambda r: _stable_key(seed + ":cv", r["id"]))
    return rows[:n]


def job_payload(row: dict, i: int) -> dict:
    """Djinni job -> portal job API shape. Text is verbatim; the title is a neutral label;
    required skills are ONLY literal Requirements-section terms (provenance kept in id_map)."""
    prov = required_skills_with_provenance(row["text"])
    return {
        "title": f"{row.get('category', 'Role')} (Djinni demo {i:02d})"[:150],
        "description": row["text"],
        "location": "Remote" if i % 2 == 0 else "Kyiv",
        "work_mode": ["remote", "hybrid", "on_site"][i % 3],
        "employment_type": "full_time",
        "skills": [{"name": p["skill"], "required": True} for p in prov],
        "openings": 1,
    }


def make_docx(text: str) -> bytes:
    import docx

    document = docx.Document()
    document.add_paragraph(text)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- HTTP client
@dataclass
class Resp:
    status: int
    body: object
    raw: str

    def __getitem__(self, key):
        return self.body[key]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def request(self, method, path, *, user=None, body=None, files=None, timeout=60) -> Resp:
        url = f"{self.base}{path}"
        headers = {}
        data = None
        if user:
            headers["Authorization"] = f"Bearer dev:{user[0]}:{user[1]}"
        if files:
            boundary = uuid.uuid4().hex
            parts = []
            for name, (fname, content, ctype) in files.items():
                parts.append(
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                    f'filename="{fname}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
                    + content
                    + b"\r\n"
                )
            data = b"".join(parts) + f"--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", "replace")
                status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            status = e.code
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return Resp(status, parsed, raw)

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)

    def put(self, path, **kw):
        return self.request("PUT", path, **kw)

    def patch(self, path, **kw):
        return self.request("PATCH", path, **kw)


# --------------------------------------------------------------------------- stack lifecycle
class Stack:
    """A real Django server + helper to run the real worker, on a dedicated database."""

    def __init__(self, cfg: Config, db_name: str, log_dir: Path):
        self.cfg = cfg
        self.db_name = db_name
        self.log_dir = log_dir
        self.port = free_port()
        self.proc: subprocess.Popen | None = None
        self.client = Client(f"http://127.0.0.1:{self.port}/api")
        self._mongo = None

    # -- environment
    def _backend_env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MONGODB_", "CLERK"))}
        env.update(
            DJANGO_DEBUG="true",
            CAREERS_DEV_AUTH="true",
            DJANGO_SECRET_KEY="qa-only-not-a-secret",
            MONGODB_URI=self.cfg.mongo_uri,
            MONGODB_DATABASE=self.db_name,
            RESUME_STORAGE="local",
            PYTHONDONTWRITEBYTECODE="1",
        )
        return env

    def worker_env(self, **extra) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MONGODB_")}
        pp = [str(self.cfg.repo), str(self.cfg.backend_dir)]
        if self.cfg.worker_extra_path:
            pp.append(self.cfg.worker_extra_path)
        env.update(
            MONGODB_URI=self.cfg.mongo_uri,
            MONGODB_DATABASE=self.db_name,
            PYTHONPATH=os.pathsep.join(pp),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONWARNINGS="ignore",
        )
        env.update(extra)
        return env

    # -- mongo
    @property
    def db(self):
        if self._mongo is None:
            import pymongo

            self._mongo = pymongo.MongoClient(self.cfg.mongo_uri, serverSelectionTimeoutMS=4000)
        return self._mongo[self.db_name]

    def drop_db(self):
        self.db.client.drop_database(self.db_name)

    # -- server
    def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = self._backend_env()
        subprocess.run(
            [self.cfg.backend_py, "manage.py", "ensure_indexes"],
            cwd=self.cfg.backend_dir,
            env=env,
            check=True,
            capture_output=True,
            timeout=120,
        )
        log = (self.log_dir / "server.log").open("ab")
        self.proc = subprocess.Popen(
            [self.cfg.backend_py, "manage.py", "runserver", f"127.0.0.1:{self.port}", "--noreload"],
            cwd=self.cfg.backend_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("runserver exited early; see server.log")
            try:
                if self.client.get("/health/", timeout=2).status == 200:
                    return
            except Exception:
                pass
            time.sleep(0.4)
        raise RuntimeError("server did not become healthy in 60s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    # -- worker
    def run_worker(self, mode="--drain", timeout=600, **env_extra) -> subprocess.CompletedProcess:
        """Run the real worker process once. Returns the CompletedProcess (never raises)."""
        t0 = time.time()
        cp = subprocess.run(
            [self.cfg.worker_py, "-m", "services.matching_worker", mode],
            cwd=self.cfg.repo,
            env=self.worker_env(**env_extra),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        cp.elapsed = time.time() - t0  # type: ignore[attr-defined]
        with (self.log_dir / "worker.log").open("a") as fh:
            fh.write(f"\n--- {mode} rc={cp.returncode} {cp.elapsed:.1f}s\n{cp.stdout}\n")
            fh.write(cp.stderr[-3000:])
        return cp


# --------------------------------------------------------------------------- world seeding
@dataclass
class World:
    employer: tuple
    company_id: str
    jobs: list[dict]  # [{portal_id, djinni_id, payload}]
    candidates: dict  # label -> {user, user_id, resume_id, djinni_cv_id, profile_only_skill}
    id_map: dict


def oid(s):
    from bson import ObjectId

    return ObjectId(s)


def import_job_without_requirements(stack, company_id, employer_id, row, i):
    """Importer path for a Djinni job that has no explicit Requirements-section skills.

    The job API (correctly) refuses a job with no required skill, so this mirrors a data
    import: it writes a job document directly with ``skills: []`` and the verbatim text.
    """
    from datetime import UTC, datetime

    from bson import ObjectId

    now = datetime.now(UTC)
    doc = {
        "_id": ObjectId(),
        "company_id": oid(company_id),
        "company_name": "qa Djinni Demo Co",
        "title": f"{row.get('category', 'Role')} (Djinni import, no structured skills {i:02d})",
        "description": row["text"],
        "location": None,
        "work_mode": "remote",
        "employment_type": "full_time",
        "skills": [],
        "openings": 1,
        "status": "open",
        "published_at": now,
        "closed_at": None,
        "created_by": oid(employer_id),
        "created_at": now,
        "updated_at": now,
    }
    stack.db.jobs.insert_one(doc)
    return str(doc["_id"])


def seed_world(stack: Stack, cfg: Config, n_jobs=8, n_candidates=3, ns="qa") -> World:
    """Real Djinni subset through the real API. No fabricated headline/chips/skills."""
    c = stack.client
    employer = (f"{ns}-employer@example.test", "employer")
    r = c.post("/v1/companies", user=employer, body={"name": f"{ns} Djinni Demo Co"})
    assert r.status in (200, 201), r.raw
    company_id = r.body["id"]
    employer_id = c.get("/v1/me", user=employer).body.get("id")

    jobs, provenance = [], {}
    for i, row in enumerate(pick_jobs(cfg, n_jobs)):
        payload = job_payload(row, i)
        r = c.post("/v1/jobs", user=employer, body=payload)
        assert r.status == 201, r.raw
        jid = r.body["id"]
        assert c.post(f"/v1/jobs/{jid}/publish", user=employer).status == 200
        jobs.append({"portal_id": jid, "djinni_id": row["id"], "payload": payload})
        provenance[row["id"]] = required_skills_with_provenance(row["text"])
    for k, row in enumerate(pick_jobs(cfg, 2, with_requirements=False)):
        jid = import_job_without_requirements(stack, company_id, employer_id, row, k)
        payload = {"description": row["text"], "skills": [], "work_mode": "remote"}
        jobs.append({"portal_id": jid, "djinni_id": row["id"], "payload": payload})
        provenance[row["id"]] = []

    candidates = {}
    for label, row in zip("ABCDEFGH"[:n_candidates], pick_cvs(cfg, n_candidates), strict=False):
        user = (f"{ns}-cand-{label.lower()}@example.test", "candidate")
        candidates[label] = upload_candidate(stack, user, row, label)
    id_map = {
        "note": "native Djinni UUID -> portal ObjectId; native ids never used as portal ids",
        "jobs": {j["djinni_id"]: j["portal_id"] for j in jobs},
        "cvs": {v["djinni_cv_id"]: v["resume_id"] for v in candidates.values()},
        "required_skill_provenance": provenance,
    }
    stack.db.djinni_import_map.delete_many({})
    stack.db.djinni_import_map.insert_one({"_id": "map", **id_map})
    return World(employer, company_id, jobs, candidates, id_map)


def upload_candidate(stack, user, row, label, chips=None, headline=None):
    """Upload a Djinni CV as DOCX through the API; profile holds name + resumeId only."""
    c = stack.client
    up = c.post(
        "/v1/resumes",
        user=user,
        files={
            "file": (
                f"djinni-{row['id'][:8]}.docx",
                make_docx(row["text"]),
                "application/octet-stream",
            )
        },
    )
    assert up.status == 201 and up.body["text_status"] == "done", up.raw
    resume_id = up.body["id"]
    career = {"skills": list(chips or []), "resumeId": resume_id}
    if headline:
        career["headline"] = headline
    body = {
        "personal": {"fullName": f"Djinni candidate {row['id'][:8]}"},
        "career": career,
        "jobPreferences": {"targetRoles": [], "employmentTypes": [], "workModes": []},
    }
    pr = c.put("/v1/profiles/me", user=user, body=body)
    assert pr.status in (200, 201), pr.raw
    me = c.get("/v1/me", user=user)
    return {
        "user": user,
        "user_id": me.body.get("id"),
        "resume_id": resume_id,
        "djinni_cv_id": row["id"],
    }


# --------------------------------------------------------------------------- flow helpers
def request_run(stack: Stack, user, model=None) -> Resp:
    body = {"model": model} if model else {}
    return stack.client.post("/v1/me/matching-runs", user=user, body=body)


def run_and_wait(stack: Stack, user, **worker_env):
    """Request a run, execute the real worker, return (run_id, final run resource, worker proc)."""
    r = request_run(stack, user)
    assert r.status == 202, r.raw
    run_id = r.body["run_id"]
    cp = stack.run_worker("--drain", **worker_env)
    got = stack.client.get(f"/v1/me/matching-runs/{run_id}", user=user)
    return run_id, got, cp


def all_matches(stack: Stack, user, run_id=None, **params) -> list[dict]:
    items, offset = [], 0
    while True:
        q = dict(params, limit=100, offset=offset)
        if run_id:
            q["run_id"] = run_id
        r = stack.client.get(f"/v1/me/matches?{urllib.parse.urlencode(q)}", user=user)
        assert r.status == 200, r.raw
        items += r.body["items"]
        offset += len(r.body["items"])
        if not r.body["items"] or offset >= r.body["total"]:
            return items


def explanation(stack: Stack, user, run_id, job_id, candidate_id) -> Resp:
    return stack.client.get(
        f"/v1/matches/explanation?run_id={run_id}&job_id={job_id}&candidate_id={candidate_id}",
        user=user,
    )


def note(msg: str):
    print(f"[qa] {msg}", file=sys.stderr)


# --------------------------------------------------------------------------- source rebuilding
def canonical(value) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=lambda v: str(v)
    )


def profile_source_text(db, user_id) -> str:
    """Independently rebuild the contract's canonical profile projection text."""
    profile = db.profiles.find_one({"user_id": oid(user_id)})
    career = profile.get("career") or {}
    return canonical(
        {
            "headline": career.get("headline") or "",
            "skills": career.get("skills") or [],
            **{
                k: profile.get(k)
                for k in ("sections", "education", "academic", "certifications", "achievements")
            },
        }
    )


def source_text(db, kind, source_id, user_id=None) -> str | None:
    if kind == "resume":
        doc = db.resumes.find_one({"_id": oid(source_id)})
        return doc["text"] if doc else None
    if kind == "job":
        doc = db.jobs.find_one({"_id": oid(source_id)})
        return doc["description"] if doc else None
    if kind == "profile":
        return profile_source_text(db, user_id)
    return None


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def walk_keys(value, path=""):
    """Yield every dict key path in a JSON value (used to prove no confidence/probability keys)."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield f"{path}/{k}"
            yield from walk_keys(v, f"{path}/{k}")
    elif isinstance(value, list):
        for v in value:
            yield from walk_keys(v, path)
