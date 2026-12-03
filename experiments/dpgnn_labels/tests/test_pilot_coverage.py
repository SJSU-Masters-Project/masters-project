"""Pilot sampler, deterministic cues and coverage (SYNTHETIC records)."""

import json
import random

import pytest
from dpgnn_labels import deterministic as D
from dpgnn_labels import pilot as P
from dpgnn_labels.sources import DictStore

# ------------------------------------------------------------------------------- cue checks


@pytest.mark.parametrize(
    "pref,post,expected",
    [
        ("Looking for remote work only", "On-site five days a week in our office", "work_mode_conflict_hard"),
        ("I would like a remote position", "Office based role", "work_mode_conflict_soft"),
        ("Remote please", "Fully remote team", "work_mode_match"),
        ("Remote only", "We offer remote or hybrid options", None),  # posting ambiguous -> no flag
        ("not remote, prefer office", "Remote team", "work_mode_conflict_soft"),  # negated cue dropped, office wins
        ("Python backend role", "Office based", None),  # candidate states no mode
        ("Remote work", "No remote work, on-site only", "work_mode_conflict_soft"),
    ],
)
def test_work_mode_flag(pref, post, expected):
    assert D.work_mode_flag(pref, post) == expected


def test_negated_work_mode_cues_are_dropped():
    assert D.work_modes("We do not offer remote work") == set()
    assert D.work_modes("Fully remote, no office") == {"remote"}
    assert D.work_modes("Hybrid or remote") == {"hybrid", "remote"}


def test_experience_gap_flag_and_year_parsing():
    assert D.experience_gap_flag("5", "2") == "experience_gap_ge2"
    assert D.experience_gap_flag("5", "4") == "experience_ok"
    assert D.experience_gap_flag("3+ years", "1,5") == "experience_gap_ge2"
    assert D.experience_gap_flag(None, "3") is None and D.experience_gap_flag("0", "0") is None
    assert D.parse_years("about 7.5 years") == 7.5 and D.parse_years("n/a") is None


def test_dimension_mask_bits_are_independent():
    m = D.dimension_mask("Remote full-time role, $4000 per month, product company, Python")
    for d in ("work_mode", "employment_type", "compensation", "company_type", "tech_stack"):
        assert m & D.BIT[d], d
    assert not m & D.BIT["location"]
    assert D.has_hard_cue("Only remote") and not D.has_hard_cue("Open to remote")


# ----------------------------------------------------------------------------- pilot sampler
def synthetic_world(n_jobs=40, n_profiles=200, seed=1):
    rnd = random.Random(seed)
    cats = ["Python", "Java", "QA", "DevOps"]
    jobs, profs = {}, {}
    for j in range(n_jobs):
        mode = rnd.choice(["Remote team.", "On-site in our office.", "Hybrid schedule.", ""])
        tech = " ".join(rnd.sample(["Python", "Django", "SQL", "Docker", "Linux", "Java", "Spring", "Selenium"], 4))
        jobs[f"J{j}"] = {"Long Description": f"Requirements: {tech}. {mode} Product company.", "Position": f"Role {j}",
                         "Exp Years": str(rnd.choice([0, 3, 6])), "Primary Keyword": rnd.choice(cats)}  # fmt: skip
    for p in range(n_profiles):
        tech = " ".join(rnd.sample(["Python", "Django", "SQL", "Docker", "Linux", "Java", "Spring", "Selenium"], 4))
        lf = rnd.choice(["", "Looking for a remote role only in a product company", "Office job in a startup please",
                         "Interesting project and a friendly team here", "Hybrid full-time work, good salary"])  # fmt: skip
        profs[f"P{p}"] = {"CV": f"Developer. {tech}. Experience. {lf}", "Looking For": lf,
                          "Experience Years": str(rnd.choice([0, 1, 2, 5, 8])), "Primary Keyword": rnd.choice(cats)}  # fmt: skip
    pool = [{"job_id": j, "profile_id": p, "split": rnd.choice(["train", "validation"]), "sources": "[]"}
            for j in jobs for p in rnd.sample(list(profs), 12)]  # fmt: skip
    return DictStore(jobs, profs), pool


def test_sampler_meets_quotas_caps_and_distinctness():
    store, pool = synthetic_world()
    rows, m = P.sample_pilot(pool, store, n=160, seed=7)
    assert m["selected"] == len(rows) == len({(r["job_id"], r["profile_id"]) for r in rows}) and m["meets_minimum"]
    from collections import Counter

    caps = m["caps_used"]
    assert max(Counter(r["job_id"] for r in rows).values()) <= caps["max_per_job"]
    assert max(Counter(r["profile_id"] for r in rows).values()) <= caps["max_per_profile"]
    assert m["caps_relaxed"] == (caps != m["caps_requested"])  # relaxation is never silent
    assert all(r["split"] in ("train", "validation") for r in rows)
    assert set(m["per_stratum"]) <= set(P.DEFAULT_QUOTAS) | {"overflow"}
    assert m["label_free"] and m["stratified_not_representative"] is True
    for stratum, got in m["per_stratum"].items():
        assert stratum == "overflow" or got <= P.DEFAULT_QUOTAS[stratum]


def test_sampler_is_deterministic_and_seed_sensitive():
    store, pool = synthetic_world()
    a, _ = P.sample_pilot(pool, store, n=140, seed=3)
    b, _ = P.sample_pilot(pool, store, n=140, seed=3)
    c, _ = P.sample_pilot(pool, store, n=140, seed=4)
    key = lambda rows: [(r["job_id"], r["profile_id"], r["stratum"]) for r in rows]  # noqa: E731
    assert key(a) == key(b) and key(a) != key(c)


def test_sealed_test_and_historical_rows_are_refused_and_counted():
    store, pool = synthetic_world()
    poisoned = pool + [dict(pool[0], profile_id="P1", split="test"), dict(pool[1], profile_id="P2", split="historical")]
    rows, m = P.sample_pilot(poisoned, store, n=120, seed=1)
    assert m["excluded"].get("split:test") == 1 and m["excluded"].get("split:historical") == 1
    assert all(r["split"] in ("train", "validation") for r in rows)
    prior = {(rows[0]["job_id"], rows[0]["profile_id"])}
    rows2, m2 = P.sample_pilot(pool, store, n=120, seed=1, exclude_pairs=prior)
    assert prior.isdisjoint({(r["job_id"], r["profile_id"]) for r in rows2}) and m2["excluded"]["already_judged_historically"] >= 1


def test_size_bounds_and_shortfalls_are_reported_not_padded():
    store, pool = synthetic_world()
    for bad in (50, 500):
        with pytest.raises(ValueError):
            P.sample_pilot(pool, store, n=bad)
    rows, m = P.sample_pilot(pool[:60], store, n=120, seed=1)
    assert len(rows) <= 60 and m["meets_minimum"] is False  # too small a pool is flagged, never duplicated
    assert len({(r["job_id"], r["profile_id"]) for r in rows}) == len(rows)


def test_strata_follow_label_free_features():
    store = DictStore(
        {"J": {"Long Description": "Office based. Python Django SQL Docker.", "Position": "x", "Exp Years": "6", "Primary Keyword": "Python"}},
        {"conflict": {"CV": "Dev. Python. Remote work only please", "Looking For": "Remote work only please for a product company", "Primary Keyword": "Python", "Experience Years": "6"},
         "nopref": {"CV": "Dev. Python Django.", "Looking For": "", "Primary Keyword": "Python", "Experience Years": "6"},
         "transfer": {"CV": "Dev. Python Django SQL.", "Looking For": "Interesting project and a great team", "Primary Keyword": "Java", "Experience Years": "6"}},
    )  # fmt: skip
    f = {p: P.pair_features(store, "J", p) for p in ("conflict", "nopref", "transfer")}
    assert P.candidate_strata(f["conflict"])[0] == "candidate_conflict_likely"
    assert P.candidate_strata(f["nopref"])[0] == "missing_preference"
    assert P.candidate_strata(f["transfer"])[0] == "transfer_cases"
    assert P.candidate_strata(f["conflict"])[-1] == "random_pool"


def test_pilot_outputs_have_ids_and_flags_but_no_text(tmp_path):
    store, pool = synthetic_world()
    rows, m = P.sample_pilot(pool, store, n=120, seed=2)
    pool_file = tmp_path / "pool.csv"
    pool_file.write_text("job_id,profile_id,split,sources\n", encoding="utf-8")
    manifest = P.write_pilot(rows, m, tmp_path, pool_file)
    text = (tmp_path / "pilot_pairs.csv").read_text(encoding="utf-8")
    assert "Requirements" not in text and "Developer." not in text
    assert len(manifest["pilot_pairs_sha256"]) == 64 and len(manifest["input_pool_sha256"]) == 64
    assert json.loads((tmp_path / "pilot_manifest.json").read_text())["selected"] == len(rows)


# --------------------------------------------------------------------------------- coverage
def test_coverage_measure_on_a_tiny_synthetic_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from dpgnn_labels import coverage as C

    lfs = ["Remote only", "", "Looking for a product company", "Python developer"]
    cvs = [f"CV text {x}" for x in lfs]
    pq.write_table(pa.table({"Looking For": lfs, "CV": cvs, "Primary Keyword": ["A", "A", "B", "B"]}), tmp_path / "p.parquet")
    pq.write_table(
        pa.table({"Long Description": ["Remote role, Python", "Office, product company", "No details", "Hybrid"],
                  "Primary Keyword": ["A", "A", "B", "B"]}),
        tmp_path / "j.parquet",
    )  # fmt: skip
    r = C.measure(tmp_path / "j.parquet", tmp_path / "p.parquet", sample_pairs=2000, seed=1)
    pr = r["profiles"]
    assert pr["total"] == 4 and pr["with_looking_for"] == 3 and pr["without_looking_for"] == 1
    assert pr["looking_for_literally_inside_cv"] == 3 and pr["looking_for_occurrences_in_cv"] == {"1": 3}
    assert pr["dimension_cue_rate_among_with_looking_for"]["work_mode"] == pytest.approx(1 / 3, abs=1e-3)
    assert r["jobs"]["total"] == 4 and r["jobs"]["dimension_cue_rate"]["work_mode"] == 0.75
    assert "any_work_condition_dimension" in r["pairability_random_pairs_profiles_with_looking_for"]
    assert json.dumps(r)  # aggregate-only: serializable, no free text
    assert "CV text" not in json.dumps(r)
