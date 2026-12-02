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
sign-in. Version `v1-demo` answers the agents' questions from a recorded run of Qwen3-14B-AWQ over the TalentCLEF
2025 Task A development resumes and jobs, so it needs no model server; place that run's `jobs.parquet`,
`resolutions.parquet`, `inferences.parquet`, `scores.parquet` and the development `corpus/` under
`.data/replay/`.

```bash
BACKEND_PYTHON=/path/to/backend/venv/bin/python tools/local_stack.sh
SCREENING_ENV=local uv run python tools/seed_demo.py           # jobs, resumes and applications through the API
SCREENING_ENV=local uv run python tools/check_demo_scores.py   # every screened application matches the run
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
