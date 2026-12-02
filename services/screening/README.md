# Screening service

Reads resumes and job postings, finds the skills they show, links them to the ESCO taxonomy, resolves terms ESCO
does not cover (agent U), infers unstated requirements from related skills (agent T), and scores each application
by the share of the job's requirements the resume covers. It runs as a worker beside the careers API.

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
