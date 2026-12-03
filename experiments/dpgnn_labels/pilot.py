"""Development-pilot sampler (120-200 distinct pairs) over Agent 1's judging pool.

Input rows follow the shared judging-pool contract (``job_id, profile_id, split, sources``). The
sampler never reads labels and never uses retrieval rank or score to decide strata: strata come
from LABEL-FREE text features (regex cue proxies and structured fields). Only ``train`` and
``validation`` endpoints are eligible; sealed ``test`` and ``historical`` rows are refused.

Strata (a pair is placed in the RAREST stratum that still has room):
  candidate_conflict_likely   explicit, unambiguous work-mode conflict between want and posting
  employer_negative_pairable  structured experience gap >= 2 years AND a pairable stated want
  transfer_cases              different Primary Keyword but >= 2 shared technology terms
  mutual_likely               same Primary Keyword, >= 3 shared technology terms, a pairable want
  missing_preference          no ``Looking For`` (or fewer than 5 words)
  random_pool                 everything else (control / base-rate-like cases)

The pilot is STRATIFIED: its class balance and abstention rates are not corpus prevalence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from . import deterministic as D

ELIGIBLE_SPLITS = ("train", "validation")
DEFAULT_QUOTAS = {
    "candidate_conflict_likely": 20,
    "employer_negative_pairable": 20,
    "transfer_cases": 25,
    "mutual_likely": 35,
    "missing_preference": 30,
    "random_pool": 30,
}
RARITY_ORDER = tuple(DEFAULT_QUOTAS)  # claimed in this order
MIN_PAIRS, MAX_PAIRS = 120, 200
COND_BITS = sum(D.BIT[d] for d in D.CONDITIONS)


def _tech(text: str) -> set[str]:
    return {m.group(0).lower() for m in D.CUES["tech_stack"].finditer(text or "")}


def pair_features(store, job_id: str, profile_id: str) -> dict:
    job, prof = store.job(job_id), store.profile(profile_id)
    lf = (prof.get("Looking For") or "").strip()
    job_text, cv = job["Long Description"], prof["CV"]
    has_pref = bool(lf) and len(lf.split()) >= 5
    pm, jm = D.dimension_mask(lf), D.dimension_mask(job_text)
    cat_j, cat_p = (job.get("Primary Keyword") or "").strip(), (prof.get("Primary Keyword") or "").strip()
    shared = _tech(job_text) & _tech(cv)
    return {
        "has_preference": has_pref,
        "pref_words": len(lf.split()),
        "hard_cue": D.has_hard_cue(lf),
        "pairable_condition": bool(pm & jm & COND_BITS),
        "same_category": bool(cat_j) and cat_j == cat_p,
        "shared_tech_terms": len(shared),
        "work_mode_flag": D.work_mode_flag(lf, job_text) if has_pref else None,
        "experience_flag": D.experience_gap_flag(job.get("Exp Years"), prof.get("Experience Years")),
    }


def candidate_strata(f: dict) -> list[str]:
    s = []
    if f["has_preference"] and f["work_mode_flag"] in ("work_mode_conflict_hard", "work_mode_conflict_soft"):
        s.append("candidate_conflict_likely")
    if f["experience_flag"] == "experience_gap_ge2" and f["has_preference"] and f["pairable_condition"]:
        s.append("employer_negative_pairable")
    if not f["same_category"] and f["shared_tech_terms"] >= 2:
        s.append("transfer_cases")
    if f["same_category"] and f["shared_tech_terms"] >= 3 and f["has_preference"] and f["pairable_condition"]:
        s.append("mutual_likely")
    if not f["has_preference"]:
        s.append("missing_preference")
    s.append("random_pool")
    return s


CAP_SCHEDULE = [(4, 3), (5, 4), (8, 6)]  # relaxed stepwise ONLY when the pool is too small; always reported


def _select(feats, quotas, n, max_per_job, max_per_profile):
    counts_j, counts_p, picked, filled = Counter(), Counter(), [], Counter()

    def try_place(r, f, stratum):
        if stratum != "overflow" and filled[stratum] >= quotas[stratum]:
            return False
        if counts_j[r["job_id"]] >= max_per_job or counts_p[r["profile_id"]] >= max_per_profile:
            return False
        counts_j[r["job_id"]] += 1
        counts_p[r["profile_id"]] += 1
        filled[stratum] += 1
        picked.append({"job_id": r["job_id"], "profile_id": r["profile_id"], "split": r["split"],
                       "stratum": stratum, "flags": f, "sources": r.get("sources", "")})  # fmt: skip
        return True

    for r, f in feats:  # rarest stratum with room wins
        avail = candidate_strata(f)
        for stratum in RARITY_ORDER:
            if stratum in avail and try_place(r, f, stratum):
                break
    if len(picked) < n:  # backfill with unused eligible pairs, never duplicates
        chosen = {(p["job_id"], p["profile_id"]) for p in picked}
        for r, f in feats:
            if len(picked) >= n:
                break
            if (r["job_id"], r["profile_id"]) not in chosen:
                try_place(r, f, "overflow")
    return picked, filled


def sample_pilot(pool_rows, store, *, n=160, seed=295, max_per_job=3, max_per_profile=2,
                 max_pool_rows=20000, exclude_pairs=frozenset(), quotas=None):  # fmt: skip
    """Return (rows, manifest). ``pool_rows``: dicts with job_id, profile_id, split, sources."""
    if not MIN_PAIRS <= n <= MAX_PAIRS:
        raise ValueError(f"pilot size must be {MIN_PAIRS}-{MAX_PAIRS}")
    quotas = dict(quotas or DEFAULT_QUOTAS)
    if sum(quotas.values()) != n:  # rescale the last stratum so quotas always sum to n
        quotas["random_pool"] = max(0, n - sum(v for k, v in quotas.items() if k != "random_pool"))
    excluded = Counter()
    eligible, seen = [], set()
    for r in pool_rows:
        if r["split"] not in ELIGIBLE_SPLITS:
            excluded[f"split:{r['split']}"] += 1
            continue
        key = (r["job_id"], r["profile_id"])
        if key in exclude_pairs:
            excluded["already_judged_historically"] += 1
            continue
        if key in seen:
            excluded["duplicate_pool_row"] += 1
            continue
        seen.add(key)
        eligible.append(r)
    rng = random.Random(seed)
    rng.shuffle(eligible)
    eligible = eligible[:max_pool_rows]
    if hasattr(store, "load"):  # ParquetStore: fetch only what is needed
        store.load([r["job_id"] for r in eligible], [r["profile_id"] for r in eligible])
    feats = []
    for r in eligible:
        if not (store.has_job(r["job_id"]) and store.has_profile(r["profile_id"])):
            excluded["unknown_entity_id"] += 1
            continue
        feats.append((r, pair_features(store, r["job_id"], r["profile_id"])))
    schedule = [(max_per_job, max_per_profile)] + [c for c in CAP_SCHEDULE if c[0] > max_per_job or c[1] > max_per_profile]
    for caps in schedule:
        picked, filled = _select(feats, quotas, n, *caps)
        if len(picked) >= n:
            break
    shortfall = {k: quotas[k] - filled[k] for k in quotas if filled[k] < quotas[k]}
    manifest = {
        "requested": n, "selected": len(picked), "seed": seed,
        "meets_minimum": len(picked) >= MIN_PAIRS,
        "per_stratum": dict(Counter(p["stratum"] for p in picked)),
        "quota_shortfall": shortfall,
        "distinct_jobs": len({p["job_id"] for p in picked}),
        "distinct_profiles": len({p["profile_id"] for p in picked}),
        "pool_rows_seen": len(eligible), "excluded": dict(excluded),
        "caps_requested": {"max_per_job": max_per_job, "max_per_profile": max_per_profile},
        "caps_used": {"max_per_job": caps[0], "max_per_profile": caps[1]},
        "caps_relaxed": caps != (max_per_job, max_per_profile),
        "label_free": "strata use text features only; no labels, ranks or scores were read",
        "stratified_not_representative": True,
    }  # fmt: skip
    return picked, manifest


def read_pool_csv(path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_pilot(rows, manifest, outdir, pool_path=None) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pilot_pairs.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "profile_id", "split", "stratum", "flags", "sources"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "flags": json.dumps(r["flags"], sort_keys=True)})
    manifest = {**manifest, "pilot_pairs_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if pool_path:
        manifest["input_pool_sha256"] = hashlib.sha256(Path(pool_path).read_bytes()).hexdigest()
    (out / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ targeted supplement pool
def read_split_manifest(path) -> tuple[dict, dict]:
    """Agent 1's manifest -> (job_id -> split, profile_id -> split)."""
    jobs, profiles = {}, {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            (jobs if r["side"] == "job" else profiles)[r["entity_id"]] = r["split"]
    return jobs, profiles


def _pair_split(a: str, b: str) -> str:
    return "validation" if "validation" in (a, b) else "train"  # most restrictive eligible partition


def build_targeted_supplement(jobs_path, profiles_path, split_manifest, *, per_stratum=60, seed=295,
                              exclude_pairs=frozenset(), max_attempts=200000):  # fmt: skip
    """Label-free supplement for strata that retrieval pools rarely contain.

    Pairs are built from FEATURE MATCHES on the full corpus (stated want vs posting text, structured
    experience years), restricted to entities Agent 1's manifest assigns to train/validation, same
    Primary Keyword for plausibility. No labels, ranks or scores are read.
    """
    import pyarrow.parquet as pq

    job_split, prof_split = read_split_manifest(split_manifest)
    profs = []
    for batch in pq.ParquetFile(profiles_path).iter_batches(batch_size=4096, columns=["id", "Looking For", "Primary Keyword", "Experience Years"]):
        d = batch.to_pydict()
        for pid, lf, cat, yrs in zip(d["id"], d["Looking For"], d["Primary Keyword"], d["Experience Years"], strict=True):
            sp = prof_split.get(pid)
            if sp not in ELIGIBLE_SPLITS or len((lf or "").split()) < 5:
                continue
            profs.append({"id": pid, "cat": (cat or "").strip(), "modes": frozenset(D.work_modes(lf)),
                          "hard": D.has_hard_cue(lf), "mask": D.dimension_mask(lf),
                          "years": D.parse_years(yrs), "split": sp})  # fmt: skip
    jobs_by_cat: dict[str, list] = {}
    for batch in pq.ParquetFile(jobs_path).iter_batches(batch_size=2048, columns=["id", "Long Description", "Primary Keyword", "Exp Years"]):
        d = batch.to_pydict()
        for jid, text, cat, yrs in zip(d["id"], d["Long Description"], d["Primary Keyword"], d["Exp Years"], strict=True):
            sp = job_split.get(jid)
            if sp not in ELIGIBLE_SPLITS:
                continue
            jobs_by_cat.setdefault((cat or "").strip(), []).append(
                {"id": jid, "modes": frozenset(D.work_modes(text or "")), "mask": D.dimension_mask(text or ""),
                 "years": D.parse_years(yrs), "split": sp}
            )  # fmt: skip
    rng = random.Random(seed)
    out, seen = [], set(exclude_pairs)

    def collect(stratum, profile_ok, job_ok):
        cands = [p for p in profs if profile_ok(p) and p["cat"] in jobs_by_cat]
        rng.shuffle(cands)
        got, attempts = 0, 0
        for p in cands:
            if got >= per_stratum or attempts >= max_attempts:
                break
            pool = [j for j in jobs_by_cat[p["cat"]] if job_ok(p, j)]
            attempts += 1
            if not pool:
                continue
            j = rng.choice(pool)
            key = (j["id"], p["id"])
            if key in seen:
                continue
            seen.add(key)
            got += 1
            out.append({"job_id": j["id"], "profile_id": p["id"], "split": _pair_split(j["split"], p["split"]),
                        "sources": json.dumps([{"method": "labels_targeted", "stratum": stratum, "seed": seed,
                                                "note": "label-free feature match; not a retrieval result"}])})  # fmt: skip
        return got

    cond = COND_BITS
    counts = {
        "candidate_conflict_likely": collect(
            "candidate_conflict_likely",
            lambda p: p["modes"] == {"remote"} and p["hard"],
            lambda p, j: j["modes"] == {"office"},
        ),
        "employer_negative_pairable": collect(
            "employer_negative_pairable",
            lambda p: p["years"] is not None and p["years"] <= 2 and bool(p["mask"] & cond),
            lambda p, j: j["years"] is not None and j["years"] >= 5 and bool(p["mask"] & j["mask"] & cond),
        ),
        "mutual_likely": collect(
            "mutual_likely",
            lambda p: p["modes"] == {"remote"},
            lambda p, j: j["modes"] == {"remote"} and (j["years"] is None or p["years"] is None or p["years"] >= j["years"] - 1),
        ),
    }
    return out, {"added_per_stratum": counts, "eligible_profiles_with_preference": len(profs),
                 "eligible_jobs": sum(len(v) for v in jobs_by_cat.values()), "seed": seed,
                 "label_free": True, "source_manifest": str(Path(split_manifest).name)}  # fmt: skip


def write_pool_csv(rows, path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "profile_id", "split", "sources"])
        w.writeheader()
        w.writerows(rows)
