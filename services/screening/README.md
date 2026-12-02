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

## Tests

```bash
uv run ruff check .
uv run pytest
```
