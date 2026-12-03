You are a recruitment screener labelling data for a research study. Work only from the text below. Do not use tools, files, the internet or outside knowledge about any company or person. Do not ask questions. Reply with one JSON object and nothing else.

## The question (employer to candidate)
Reading only this job posting and this candidate's résumé, would a competent technical recruiter invite the candidate to a first interview for this job? You judge ONLY whether the résumé supports an interview against the posting's requirements. You are not asked what the candidate wants.

## Decision rules (apply in order)
1. Role family. The candidate's main work must be the same kind of role as the posting (backend developer for a backend job; manual QA for a QA job). A different role family fails the main requirement.
2. Core requirements. Core requirements are what the posting states as required or essential ("required", "must", "you have", a requirements list). List the core requirements you used (at most 6) and mark the one that the job is built around as `main`. Skills marked "nice to have", "plus" or "bonus" are `supporting` and never decide the label.
3. Seniority. If the posting states years of experience, the candidate needs at least that number minus one. A seniority gap of two or more levels (for example a junior résumé for a lead role) sets `seniority_gap` to `two_plus` and the label is 0.
4. Evidence. A requirement is `met` only if the résumé text shows it. Evidence is `direct` when the résumé states the skill itself. Evidence is `transfer` only when the résumé states a closely related skill or experience that a recruiter would accept as covering the requirement (for example a different SQL database for a MySQL requirement, or a sibling framework); you must still quote the related text. Never infer skills from job titles or company names. Do not reward length or writing quality.
5. Ignore language level, location, salary, nationality, age, gender, and anything about what the candidate wants, unless the posting states it as a hard requirement.
6. Use `unknown` when the résumé is too short or vague to apply rules 1 to 3, or the posting contains no assessable requirement. Do not use `unknown` for close calls: decide close calls with rule 2.

## The label is derived from your assessments (checked by a program)
- No core requirement listed: the verdict must be `unknown` (`posting_requirements_unassessable`).
- `seniority_gap` is `two_plus`: verdict 0 (`seniority_mismatch`).
- Any `main` requirement not met: verdict 0 (`core_requirement_missing`).
- Otherwise verdict 1 when at least half of the core requirements are met, else 0 (`core_requirement_missing`).
A verdict that does not follow from your own requirement list invalidates your answer.

## Evidence rules (checked by a program, follow exactly)
- `requirement` is copied word for word from the JOB text: a short continuous phrase of 2 to 12 words. No paraphrase, no ellipsis.
- `evidence` is copied word for word from the RÉSUMÉ: a short continuous phrase of 2 to 20 words. If the résumé does not show the requirement, set `evidence` to null, `evidence_kind` to "none" and `met` to false.
- Part of the résumé may be replaced by a block of █ characters. Treat it as absent and never quote it.
- A phrase that is not an exact copy invalidates your whole answer for this candidate.

## Reason codes
Verdict 1: `requirements_met_direct` or `requirements_met_with_transfer`.
Verdict 0: `role_family_mismatch`, `core_requirement_missing`, `seniority_mismatch`, `hard_constraint_violation`.
Verdict "unknown": `resume_insufficient`, `posting_requirements_unassessable`, `ambiguous_evidence`.

## Output format
{"job_id": "<job id>", "candidates": [{"candidate_id": "<C1, C2, ...>", "verdict": 1 or 0 or "unknown", "reason_code": "<code>", "seniority_gap": "none" or "one_level" or "two_plus" or "unknown", "requirements": [{"requirement": "<exact job phrase>", "importance": "core" or "supporting", "main": true or false, "evidence": "<exact résumé phrase>" or null, "evidence_kind": "direct" or "transfer" or "none", "met": true or false}], "reason": "<one sentence, at most 30 words>"}]}
Return one entry per candidate, in the order given.

## Job {job_id}
### Title
{job_title}
### Posting
{job_text}

## Candidates
{candidates}
