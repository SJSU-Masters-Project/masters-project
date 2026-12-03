"""Measure how often preference and posting statements actually exist, and can be PAIRED.

Reads the pinned Parquet files locally in batches. Output is aggregate counts only: no text,
no ids. Everything below is a cue prevalence from regex proxies (see ``deterministic``); precision
of the cues is not measured, so rates are upper-bound-style indicators, not validated labels.
"""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from . import deterministic as D
from .sources import SOURCE_LOCK

NON_ROLE = tuple(d for d in D.DIMENSIONS if d != "role_words")  # concrete: conditions + tech
COND = D.CONDITIONS


def _quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    if len(values) == 0:
        return {}
    a = np.asarray(values)
    return {f"p{int(q * 100)}": float(np.quantile(a, q)) for q in qs}


def scan_profiles(path, *, batch_size=4096, limit=None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    masks, hard, words, cats = [], [], [], []
    stats = Counter()
    occ = Counter()
    for batch in pf.iter_batches(batch_size=batch_size, columns=["Looking For", "CV", "Primary Keyword"]):
        d = batch.to_pydict()
        for lf, cv, cat in zip(d["Looking For"], d["CV"], d["Primary Keyword"], strict=True):
            stats["profiles"] += 1
            lf, cv = lf or "", cv or ""
            nonblank = bool(lf.strip())
            cats.append(cat or "")
            if not nonblank:
                masks.append(-1)  # sentinel: no preference field
                hard.append(False)
                words.append(0)
                stats["without_looking_for"] += 1
                stats["without_lf_but_cv_says_looking_for"] += bool(D.LOOKING_FOR_PHRASE.search(cv))
            else:
                stats["with_looking_for"] += 1
                masks.append(D.dimension_mask(lf))
                hard.append(D.has_hard_cue(lf))
                words.append(len(lf.split()))
                n = cv.count(lf)
                occ[min(n, 3)] += 1
            if limit and stats["profiles"] >= limit:
                break
        if limit and stats["profiles"] >= limit:
            break
    return np.array(masks, dtype=np.int32), np.array(hard), np.array(words), cats, stats, occ


def scan_jobs(path, *, batch_size=2048, limit=None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    masks, hard, cats, lens = [], [], [], []
    n = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=["Long Description", "Primary Keyword"]):
        d = batch.to_pydict()
        for text, cat in zip(d["Long Description"], d["Primary Keyword"], strict=True):
            text = text or ""
            masks.append(D.dimension_mask(text))
            hard.append(D.has_hard_cue(text))
            cats.append(cat or "")
            lens.append(len(text.split()))
            n += 1
            if limit and n >= limit:
                break
        if limit and n >= limit:
            break
    return np.array(masks, dtype=np.int32), np.array(hard), cats, np.array(lens)


def _rates(pm, jm, ph, label):
    """Pairing rates for aligned arrays of sampled (profile mask, job mask, profile hard cue)."""
    out = {"pairs": int(len(pm))}
    for d in D.DIMENSIONS:
        b = D.BIT[d]
        pc, jc = (pm & b) > 0, (jm & b) > 0
        out[d] = {
            "profile_states": round(float(pc.mean()), 4),
            "job_states": round(float(jc.mean()), 4),
            "both_state": round(float((pc & jc).mean()), 4),
            "profile_states_job_silent": round(float((pc & ~jc).mean()), 4),
        }
    nonrole = sum(D.BIT[d] for d in NON_ROLE)
    p_any, j_any = (pm & nonrole) > 0, (jm & nonrole) > 0
    both_any = (pm & jm & nonrole) > 0
    cond = sum(D.BIT[d] for d in COND)
    pc_any, jc_any = (pm & cond) > 0, (jm & cond) > 0
    cboth = (pm & jm & cond) > 0
    out["any_work_condition_dimension"] = {
        "profile_states": round(float(pc_any.mean()), 4),
        "both_state_same_dimension": round(float(cboth.mean()), 4),
        "profile_states_but_nothing_pairable": round(float((pc_any & ~cboth).mean()), 4),
    }
    out["any_concrete_dimension_incl_tech"] = {
        "profile_states": round(float(p_any.mean()), 4),
        "both_state_same_dimension": round(float(both_any.mean()), 4),
        "profile_states_but_nothing_pairable": round(float((p_any & ~both_any).mean()), 4),
    }
    out["profile_hard_cue_and_pairable_work_condition"] = round(float((ph & cboth).mean()), 4)
    out["_label"] = label
    return out


def measure(jobs_path, profiles_path, *, sample_pairs=1_000_000, seed=295, limit=None) -> dict:
    t0 = time.time()
    pmask, phard, pwords, pcats, pstats, occ = scan_profiles(profiles_path, limit=limit)
    jmask, jhard, jcats, jlens = scan_jobs(jobs_path, limit=limit)
    rng = np.random.default_rng(seed)
    has_lf = pmask >= 0
    lf_idx = np.flatnonzero(has_lf)
    n_lf, n_prof = len(lf_idx), len(pmask)

    report = {
        "profiles": {
            "total": int(n_prof),
            "with_looking_for": int(pstats["with_looking_for"]),
            "without_looking_for": int(pstats["without_looking_for"]),
            "share_with_looking_for": round(n_lf / n_prof, 4),
            "looking_for_words": _quantiles(pwords[has_lf]),
            "looking_for_under_5_words": int(((pwords < 5) & has_lf).sum()),
            "looking_for_literally_inside_cv": int(sum(occ.values())),
            "looking_for_occurrences_in_cv": {str(k): v for k, v in sorted(occ.items())},
            "without_looking_for_but_cv_contains_looking_for_phrase": int(pstats["without_lf_but_cv_says_looking_for"]),
            "dimension_cue_rate_among_with_looking_for": {
                d: round(float(((pmask[has_lf] & D.BIT[d]) > 0).mean()), 4) for d in D.DIMENSIONS
            },
            "hard_cue_rate_among_with_looking_for": round(float(phard[has_lf].mean()), 4),
            "with_looking_for_and_no_concrete_cue_incl_tech": round(
                float(((pmask[has_lf] & sum(D.BIT[d] for d in NON_ROLE)) == 0).mean()), 4
            ),
            "with_looking_for_and_no_work_condition_cue": round(
                float(((pmask[has_lf] & sum(D.BIT[d] for d in COND)) == 0).mean()), 4
            ),
        },
        "jobs": {
            "total": int(len(jmask)),
            "words": _quantiles(jlens),
            "dimension_cue_rate": {d: round(float(((jmask & D.BIT[d]) > 0).mean()), 4) for d in D.DIMENSIONS},
        },
        "definitions": {
            "cue": "regex cue word for the dimension; precision NOT measured",
            "pairable": "both the candidate's Looking For and the posting contain a cue for the SAME dimension",
            "role_words": "generic role nouns; nearly always present, not a concrete preference",
        },
        "limitations": [
            "Only the Looking For field is treated as a stated preference; preferences elsewhere in the CV are not used",
            "Cue prevalence is an indicator, not a labelled rate; rubric agreement on the pilot is the real test",
            "Same-category pairs use Primary Keyword equality as the category",
        ],
    }
    # random pairs: all profiles, and profiles that state a preference
    ji = rng.integers(0, len(jmask), sample_pairs)
    pi_all = rng.integers(0, n_prof, sample_pairs)
    pm_all = np.where(pmask[pi_all] < 0, 0, pmask[pi_all])
    report["pairability_random_pairs_all_profiles"] = _rates(pm_all, jmask[ji], phard[pi_all], "random pairs, any profile")
    pi_lf = lf_idx[rng.integers(0, n_lf, sample_pairs)]
    report["pairability_random_pairs_profiles_with_looking_for"] = _rates(
        pmask[pi_lf], jmask[ji], phard[pi_lf], "random pairs, profile has Looking For"
    )
    # same-category pairs (profile has Looking For)
    by_cat: dict[str, np.ndarray] = {}
    lf_cats = np.array([pcats[i] for i in lf_idx])
    for c in set(lf_cats):
        by_cat[c] = lf_idx[lf_cats == c]
    jc = np.array(jcats)
    drawn = rng.integers(0, len(jmask), sample_pairs)
    keep = np.isin(jc[drawn], list(by_cat))
    pick = drawn[keep]
    sel = np.empty(len(pick), dtype=np.int64)
    for c, pool in by_cat.items():
        pos = np.flatnonzero(jc[pick] == c)
        if len(pos):
            sel[pos] = rng.choice(pool, size=len(pos))
    report["pairability_same_category_profiles_with_looking_for"] = _rates(
        pmask[sel], jmask[pick], phard[sel], "same Primary Keyword, profile has Looking For"
    )
    report["source_hashes"] = {k: v["sha256"] for k, v in SOURCE_LOCK.items()}
    report["params"] = {"sample_pairs": sample_pairs, "seed": seed, "limit": limit}
    report["seconds"] = round(time.time() - t0, 1)
    return report


def write_report(report: dict, path) -> None:
    from pathlib import Path

    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
