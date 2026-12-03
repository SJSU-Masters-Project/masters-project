# Screening service

Reads resumes and job postings, finds the skills they show, links them to the ESCO taxonomy, resolves terms ESCO
does not cover (agent U), infers unstated requirements from related skills (agent T), and scores each application
by the share of the job's requirements the resume covers. It runs as a worker beside the careers API.

## How it fits together

```
careers API (Django)  --one transaction: business write + task upsert-->  MongoDB (tasks, results)
                                                                              |  lease / fenced completion
screening worker (this package, systemd on EC2) <-----------------------------+
   resume.extract     file -> text -> segments -> two JobBERT taggers -> MiniLM -> ESCO v1.2.1
   resume.resolve     terms ESCO does not cover: Wikipedia passages (Atlas Search) + LLM (OpenRouter)
   job.process        the posting's requirements, merged with the employer's entries
   application.screen requirement coverage, with skills inferred from related experience (LLM)
team services host: purge (deletion with legal holds), services scheduler (run duties, fairness runs)
```

| Path | What it is |
|---|---|
| `screening/` | extraction, agents, coverage (ported from the study), queue, worker, gateway, purge, scheduler |
| `screening/knowledge/` | Wikipedia loader and Atlas Search client |
| `versions/` | pipeline version records; `DEPLOY` names the version a release deploys |
| `fixtures/parity/` | the 50-pair parity fixture and the study's replies (see `DATA_LICENSES.md`) |
| `qualify/` | qualification checks for a version's model endpoint |
| `db_privileges.json` | the exact database rights of every component's user |
| `RUNBOOK.md` | what to do for every alarm |
| `../../deploy/screening/` | systemd units, host setup and deploy scripts, IAM templates |

## Set up

```bash
cd services/screening
uv sync
uv run python -m screening.assets          # ESCO v1.2.1 from the ESCO API and the pinned models, checked by hash
```

## Try it on one resume

```bash
uv run python -m screening.run_file path/to/resume.txt
```

## Run the portal locally

The local stack runs MongoDB in Docker, the careers API with screening on, this worker and the portal with demo
sign-in. By default it activates the development version `v1-dev`: agents on, answered by a stand-in LLM endpoint
(`screening.fake_llm`) that replays the study's own decisions from the parity fixture, and searching a small
Wikipedia snapshot made of the passages in that fixture (`tools/dev_knowledge.py`). No key or model server is
needed. `SCREENING_VERSION=v1-off` runs with the agents off.

```bash
BACKEND_PYTHON=/path/to/backend/venv/bin/python tools/local_stack.sh
SCREENING_ENV=local uv run python tools/seed_demo.py           # jobs, resumes and applications through the API
```

Open http://localhost:5173 and sign in as the candidate or the employer. Stop with `tools/local_stack.sh stop`.

## How work is queued

Work runs through the `tasks` collection in MongoDB (`screening/queue.py`). The API, the worker and the scheduler
create tasks; the worker leases them. These rules are referred to by number in the code:

1. **Enqueue** is an upsert on `(kind, key)` inside the transaction of the change that needs the work. A new or
   finished task is queued with its counters cleared; a dead one stays dead until requeued; a running one is asked
   to run once more. Work for an inactive user or a deleted resume is not queued (purges always are).
2. **Leasing** takes the most urgent due task of the worker's kinds and pipeline version in one atomic update,
   under a new random lease token, for 10 minutes.
3. **The scheduler** (every minute) returns expired leases to the queue, marks tasks that used five attempts
   `dead`, and moves queued tasks of a retired version to the active one.
4. **Renewal** extends a lease every 2 minutes, for at most 30 minutes from leasing (from the last batch, for
   batched tasks), so a hung task loses its lease.
5. **Right after leasing**, a task whose user or resume is gone ends `cancelled` before any work.
6. **Completion** is one transaction that checks the lease token, the owner, the active version and, for screens,
   the application's current revision, and writes every derived document. A completion that has lost its lease
   writes nothing.
7. **Transactions** use the driver's retries for transient errors; calls outside MongoDB happen after commit.
8. **Failures** return the task with backoff (1, 4, 16, 64 minutes); the fifth makes it `dead`, which applies its
   effect (an application `cannot_screen`, a failed requirement proposal the employer can retry).
9. **Outages** of the LLM endpoint or the knowledge search return the task in 5 minutes without counting an
   attempt, and never store a result; after 24 hours of outage, returns count.
10. **Dependencies.** A screen waits for its resume's extraction and resolution and for the job's saved
    requirements, queueing what is missing; a finished resolution wakes the screens of its applications.
11. **Batched tasks** (`job.requirements_apply`, `version.reprocess`) work in fenced batches of 400 that record
    their progress, so a retry continues where it stopped; on shutdown they stop at a batch boundary.

## Deploy

Releases are tags named `screening-vX.Y.Z`. Pushing one runs `.github/workflows/deploy-screening.yml`: staging
first, then production after approval of the `screening-production` environment. The workflow assumes the
environment's GitHub OIDC role and sends the `screening-deploy` Systems Manager document to that environment's
hosts tagged `screening-role=worker` and `screening-role=services`; there is no SSH. On the worker the deploy first
runs `python -m screening.versions check-deploy <version>` and stops unless the release's version
(`versions/DEPLOY`) is active or has its activation requested. A new host is prepared with
`deploy/screening/setup.sh`; alarms are created with `python -m screening.alarms apply`. The first activation in an
environment bootstraps the agents-off version (`python -m screening.versions bootstrap v1-off`); later versions are
requested on the portal's admin page and become active when a worker of that version starts.

## Tests

```bash
uv run ruff check .
uv run pytest                     # everything, including the tests that load the models
uv run pytest -m "not models"     # without the models
```

`tests/test_parity.py` checks the port against the screening study on a fixture of 50 TalentCLEF pairs taken from
its calibration run: scores rebuilt from the stored records equal the stored scores exactly; agent T prompts
rebuilt by this code are exactly the ones the study sent, and their logged replies give the stored records; and
re-extracting the fixture texts on a CPU gives the study's spans within a similarity difference of 1e-4. The
fixture is rebuilt, byte for byte, with `uv run python tools/build_fixture.py <calibration run dir>`.
