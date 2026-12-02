# Matching QA (black-box acceptance + Djinni demo)

Drives the real API server, the real worker process and real MiniLM; nothing is mocked.

```bash
cp qa/matching/local_env.sh.example qa/matching/local_env.sh   # untracked; edit the paths
source qa/matching/local_env.sh
"$QA_BACKEND_PY" -m pytest qa/matching -q      # acceptance suite (per-session throwaway DB)
"$QA_BACKEND_PY" qa/matching/demo.py           # demo on dedicated DB careers_matching_qa_demo
```

- Only development jobs (QA_DEV_JOB_IDS) are used. Real Djinni candidates carry raw resume text only
  (no headline/chips). Required skills are only literal terms inside a job's "Requirements:" section.
- SYNTHETIC fixtures (never in the demo): candidate S with profile chips + a probe job with a
  structured skill list (tests profile-vs-resume honesty); profile-headline edits in test_90.
  Resume/job edits are pure reorderings of original Djinni text.
- Fault injection (tampering with stored rows) proves reader defences; worker output under test is always real.
- Native Djinni ids live in `djinni_import_map` and are never used as portal ids.
