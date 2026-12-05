# Qualifying a pipeline version

A version with its agents on is activated only after its gate, retrieval and stability reports pass (the
activation endpoint refuses it otherwise). The reports are stored with the version record in
`versions/<version>.json` under `reports`, each with `passed`.

Checks that need only the model endpoint run from a host holding the version's key (the staging worker), on the
study's logged prompts from its TalentCLEF calibration run:

```bash
uv run python -m qualify.checks test0 <run>/llm_calls.jsonl v1        # reasoning off, token counts
uv run python -m qualify.checks replay <run>/llm_calls.jsonl v1       # agreement with the study's decisions
uv run python -m qualify.checks stability <run> v1                    # 200 pairs, every decision repeated
uv run python -m qualify.checks profile <resumes.parquet> v1          # profile suggestion values in the text
```

Reports are written to `qualify/reports/`. Gate tests 1 to 6 compare the hosted model with the reference build
(Qwen3-14B-AWQ on vLLM 0.11.0) on items generated from development and calibration data; they run in one rented
GPU session that serves only the reference model and the judge, with no credentials, while the hosted model's
calls and retrieval run from the staging worker. Item sources never include the study's main sample or its
labelling pairs.
