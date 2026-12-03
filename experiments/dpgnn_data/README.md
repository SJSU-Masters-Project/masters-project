# Djinni full-corpus retrieval and split pipeline

This code indexes the pinned English Djinni release, not employer/candidate judgments. It writes only IDs, ranks, scores, metadata and local indexes under the supplied output directory. The contentless SQLite FTS5 index stores an inverted token index; document bodies and source quote offsets remain in the original Parquets. Artifacts, caches, résumés and source Parquets do not belong in Git.

## Environment and inputs

Use a Python with `pyarrow`, SQLite FTS5, and (for dense work) NumPy, PyTorch and sentence-transformers. Supply paths to the original cached jobs/profiles Parquets, the existing bundle's `data/sources.lock.json`, the `Masters-Labeling/pairs` directory, the run bundle root and a new artifact directory. The pipeline checks each Parquet SHA-256 against the lock, rejects duplicate native IDs, and counts any missing IDs or blank bodies as exclusions. It reads record batches, does not copy the Parquets, and stops the index build if free disk drops below 256 MiB. No text is printed.

Example with variables set to local paths (`PY` is a compatible Python executable):

```sh
"$PY" experiments/djinni_data_audit.py --sources-lock "$LOCK" --jobs "$JOBS" --profiles "$PROFILES" --labels "$PAIRS/final_labels.csv" > "$OUT/source_audit.json"
"$PY" experiments/dpgnn_data/pipeline.py build --lock "$LOCK" --jobs "$JOBS" --profiles "$PROFILES" --labels-dir "$PAIRS" --bundle "$BUNDLE" --output "$OUT"
"$PY" experiments/dpgnn_data/near_audit.py --jobs "$JOBS" --profiles "$PROFILES" --output "$OUT"
"$PY" experiments/dpgnn_data/pipeline.py retrieve --lock "$LOCK" --jobs "$JOBS" --profiles "$PROFILES" --labels-dir "$PAIRS" --bundle "$BUNDLE" --output "$OUT"
"$PY" experiments/dpgnn_data/verify_artifacts.py --output "$OUT"
"$PY" -m unittest discover -s experiments/dpgnn_data -p 'test_*.py' -v
```

The output directory must be new: `build` refuses to overwrite an existing index and `retrieve` refuses to overwrite its sealed test pool. For an existing source ID use `pipeline.py query` with the same path flags, `--direction candidate_to_job|employer_to_candidate` and `--query-id ID`. The result contains only IDs and scores.

## Split and history

Same-side documents share a group when their normalized (NFKC, casefold, whitespace collapse) full text matches, or their first 160 normalized characters match for longer texts. This deliberately groups some distinct templates and is not exhaustive fuzzy or semantic deduplication. A group is historical if any member appears in the locally available historical panel, document pools or teammate benchmark pair/sample artifacts; historical groups are outside the fresh benchmark. Other groups receive a seeded deterministic 80/10/10 train/validation/test split. Historical labels and their pair IDs remain separately referenced; their original employer labels are never treated as candidate labels. Validation is the only development/calibration partition in the current shared schema; a separate calibration set is not yet frozen.

A pair's partition is the stricter endpoint: historical > test > validation > train. Only train/train can be used as training supervision. Retrieval searches all eligible targets, including historical and held-out IDs; `split` in retrieval rows describes the query, not the pair. Join both endpoint IDs to the split manifest before admitting pairs to training. Test pools contain no judgments and are written separately with mode 0600. This mode is a local access precaution, not cryptographic sealing. No user-visible result is a relevance label.

`near_audit.py` checks the first 160 normalized characters on longer documents. The grouping guarantees no fresh cross-split collision under that exact-prefix check. It does not discover paraphrases, edited prefixes, short-template variants, or all near-duplicates; assess those separately before drawing cold-start claims.

## Retrieval and shortlist

SQLite FTS5 provides BM25 with built-in defaults. Job text is position plus description; profile text is position plus looking-for plus CV. Query cost is bounded to the 18 longest unique normalized, non-stopword tokens (OR query); no role/category restriction is applied. BM25 scores are negated FTS5 distances so larger is better; ties use native ID. This approximation does not use every query word, and long common prefixes in the source and rare-token bias can affect quality. Measure judged-positive recall only after independent judgments exist.

`query_manifest.csv` freezes deterministic sampled query IDs for both directions and splits. `retrieval_runs.csv` stores top-K ranks and scores. `judging_pool.csv` includes deduplicated retrieval pairs plus same-primary-keyword and random samples; those categories are sampling strategies, not proven hard negatives or one-sided labels. `development_pilot.csv` includes at most 160 train/train pairs. `sealed_test_pool.csv` has separate unjudged test pairs. `shortlist_baselines.csv` ranks every available pooled target per query under BM25: non-matching lexical targets receive a BM25 score of zero, not a negative label. The shared original-source mapping is the native ID; fetch source text from the pinned Parquet when an authorized labeler needs it.

Optional dense pass: run `dense_probe.py`, then `dense_index.py` with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, the pinned MiniLM snapshot path (`--model`), all source flags and `--output "$OUT/dense"`. The job and profile `.npy` arrays are float32 unit vectors in source ID order, with metadata/checkpoint hashes and resumable progress. Do not consume a cache whose status is not `complete`. After completion, `dense_rank.py --dense "$OUT/dense" --queries "$OUT/query_manifest.csv" --split-manifest "$OUT/split_manifest.csv" --output "$OUT"` calculates exact full-index cosine top-K. To construct the union and both same-shortlist baselines, create a *new* output directory with read-only links to the same `index.sqlite` and `split_manifest.csv`, then run `pipeline.py retrieve ... --dense-runs "$OUT/dense_retrieval_runs.csv" --dense-cache "$OUT/dense"`. Never relabel a partial cache as complete. Frozen MiniLM is a content retrieval baseline, not the DPGNN model.

When the dense cache is complete, the model agent can export only the entity features needed by a supplied pair file: `python experiments/dpgnn_data/export_embeddings.py --dense "$OUT/dense" --pairs "$OUT/development_pilot.csv" --output "$OUT/pilot_features"`. Each resulting `job_minilm.npz` / `profile_minilm.npz` has `ids` and `embeddings` arrays as expected by the model agent. These vectors are features only; exporting a held-out document feature does not permit its label or edge in the training graph. The pair file must exist and all IDs must join; no data or embeddings are sent off the machine.

To score a separately selected, ID-only pilot on the same pair shortlist in both directions, run `python experiments/dpgnn_data/score_shortlist.py --pairs "$PILOT" --index-dir "$OUT" --jobs "$JOBS" --profiles "$PROFILES" --output "$OUT/pilot_bm25.csv"`. Every pair is checked against the frozen endpoint splits; historical pairs are refused and fresh test pairs require an explicit `--allow-test`. Output contains scores, never judgments.
