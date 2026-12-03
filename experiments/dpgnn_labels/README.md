# dpgnn_labels: directional supervision for the Djinni DPGNN adaptation

Two independent judged preferences per (job, profile) pair, each `1`, `0` or `null` (unknown):

| direction | field | question |
|---|---|---|
| employer -> candidate | `employer_label` | does the résumé support a first interview against the posting's requirements? |
| candidate -> job | `candidate_label` | does the posting fit what the candidate **explicitly** says they want? |

`null` is unknown, never a rejection, and is different from "unjudged". A positive with an unknown
other side (`employer_positive_candidate_unknown`) is a different state from a confirmed one-sided
preference (`confirmed_one_sided_employer`: positive on one side, confirmed negative on the other).
`schema.classify_pair` keeps all nine states apart.

Nothing in this package contacts a model or an external service. Real model runs are refused
unless the user passes `--approved-by-user` (and `--allow-external` for external judges).

## Layout
| file | role |
|---|---|
| `rubrics/*.v1.md`, `protocol.json` | the two rubrics; the pilot acceptance protocol (proposed, pending user confirmation) |
| `schema.py` | labels, reason codes, pair-status table, evidence item, export row contract |
| `spans.py` | quote location and exact-offset validation; equal-length masking |
| `sources.py` | pinned Parquet store, preference-span location, employer/candidate views |
| `prompts.py` | blind direction-specific prompts, seeded order shuffle, blindness audit |
| `votes.py` | judge answer validation, label derivation, per-direction aggregation |
| `panel.py` | approval-gated resumable runner, dry run, vote aggregation to the export |
| `review.py` | blind human review export/merge, adjudication, agreement and panel-vs-human tables |
| `pilot.py` | stratified sampler (+ label-free targeted supplement pool) |
| `historical.py` | import of the 1,748 historical employer judgments |
| `export.py` | shared directional-label export (JSONL, CSV, manifest) and validator |
| `coverage.py`, `deterministic.py` | local preference-field coverage; regex cue proxies and literal flags |

## Source text policy (v1)
Offsets are Unicode code points in the EXACT pinned Parquet strings: job `Long Description` and
`Position`; profile `CV`. In the pinned release the `CV` string already contains `Moreinfo`,
`Highlights` and `Looking For` verbatim (100% of 40,000 sampled and all 102,055 non-blank
`Looking For` values). The preference is therefore a literal span of `CV`:
* candidate-direction judges see that span only (their quotes are mapped back to absolute `CV` offsets);
* employer-direction judges see the `CV` with **every** occurrence of that span replaced by an
  equal-length mask, so every other offset is unchanged and a masked quote cannot validate.

## Commands (all local)
```bash
export PYTHONPATH=<repo>/experiments:<review-deps>   # review-deps provides pyarrow; use the Python 3.12 ML interpreter
python -m pytest experiments/dpgnn_labels/tests -q
python -m dpgnn_labels coverage      --out DIR                       # aggregate-only coverage report
python -m dpgnn_labels historical    --pairs-dir <Masters-Labeling/pairs> --out-dir DIR
python -m dpgnn_labels targeted      --split-manifest <v2>/split_manifest.csv --out DIR/targeted_supplement_pool.csv
python -m dpgnn_labels pilot         --pool <v2>/judging_pool.csv DIR/targeted_supplement_pool.csv --out-dir DIR/pilot
python -m dpgnn_labels review-export --pilot-pairs DIR/pilot/pilot_pairs.csv --out-dir experiments/dpgnn_labels/out/pilot_review
python -m dpgnn_labels judge         --pilot-pairs DIR/pilot/pilot_pairs.csv --dry-run        # renders + audits prompts, NO model
python -m dpgnn_labels judge         --pilot-pairs ... --judges judges.json --out-dir OUT --approved-by-user   # only after approval
python -m dpgnn_labels aggregate     --pilot-pairs ... --out-dir OUT
python -m dpgnn_labels validate      --export FILE.jsonl --check-sources
```
Real text-bearing outputs (`out/`, reviewer sheets, raw judge replies) are git-ignored.
