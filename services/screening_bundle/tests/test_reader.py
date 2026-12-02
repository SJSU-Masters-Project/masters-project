"""Frozen bundle reader tests.

Part 1: SYNTHETIC fixtures (labelled; tiny parquet files built in tmp_path) prove the reader's
rules: hash verification, NaN -> unscorable (never zero), native ids, no forbidden files opened,
invariant detection, honest "no contribution reconstruction".

Part 2: the REAL frozen bundle (env ``SCREENING_RUN_BUNDLE``). A skipped real-bundle test is
NOT a pass of anything; the report must say whether it ran. The real-bundle numbers are
recomputed here with raw pyarrow (an independent path) and compared with the reader and with the
reference values transcribed from RUN_BUNDLE_CODEX_BRIEF.md.

Run (ML interpreter + offline review deps for pyarrow):
  PYTHONPATH=<repo>:<testdeps> SCREENING_RUN_BUNDLE=<bundle> <ml-python> -m pytest \
      services/screening_bundle/tests -q
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from services.screening_bundle import (  # noqa: E402
    CONFIGS,
    EXECUTION_MODE,
    BundleError,
    BundleIntegrityError,
    FrozenBundle,
    config_entry,
)
from services.screening_bundle import reader as R  # noqa: E402

NAN = float("nan")
TABLE_FILES = ("scores.parquet", "resolutions.parquet", "inferences.parquet", "summary.json")


# ------------------------------------------------------------------ synthetic fixtures
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_bundle(root: Path, role="main", rows=None, summary=None, tamper=False):
    """SYNTHETIC bundle with one canonical run. Ids look like native ids but are invented."""
    pin = R.ROLE_PINS[role]
    d = root / R.RESCORED_REL / f"configurations-main-synthetic-{role}"
    d.mkdir(parents=True)
    rows = rows or [
        ("j1", "p1", True, True, 0.0, 0.0, 0.1, 0.1),
        ("j1", "p2", True, True, 0.5, 0.75, 0.5, 1.0),
        ("j2", "p3", False, True, NAN, NAN, NAN, NAN),
    ]
    cols = list(zip(*rows, strict=True))
    names = ["job_id", "profile_id", "in_category", "nested"] + [f"score_{c}" for c in CONFIGS]
    types = [pa.large_string(), pa.large_string(), pa.bool_(), pa.bool_()] + [pa.float64()] * 4
    table = pa.table(
        dict(zip(names, cols, strict=True)), schema=pa.schema(list(zip(names, types, strict=True)))
    )
    pq.write_table(table, d / "scores.parquet")
    pq.write_table(
        pa.table(
            {
                "job_id": ["j1"],
                "profile_id": ["p1"],
                "requirement": ["r"],
                "run": ["base"],
                "status": ["inferred"],
                "uri": ["u"],
                "evidence": ["SYNTHETIC QUOTE"],
                "relation": ["sibling"],
                "confidence": ["high"],
                "quote_start": [1.0],
                "quote_end": [4.0],
            }
        ),
        d / "inferences.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "profile_id": ["p1", "p1"],
                "outcome": ["esco_skill", "unresolvable"],
                "uri": ["u1", None],
                "confidence": ["high", None],
            }
        ),
        d / "resolutions.parquet",
    )
    summ = summary or {
        "nesting_violations": 0,
        "pairs": len(rows),
        "source_run": pin["source_run"],
    }
    (d / "summary.json").write_text(json.dumps(summ))
    manifest = {
        "config": {
            "model": pin["model"],
            "source_run": pin["source_run"],
            "pairs_file": "/root/runs/sample.csv",
            "threshold": 0.6,
            "omega": 0.5,
        },
        "git": {"commit": "abc", "dirty": True, "diff_sha256": "d"},
        "outputs": {n: _sha(d / n) for n in TABLE_FILES},
        "seed": 0,
    }
    (d / "manifest.json").write_text(json.dumps(manifest))
    if tamper:
        with (d / "scores.parquet").open("ab") as fh:
            fh.write(b"x")
    # decoy that must never be opened
    decoy = root / "outputs" / "withheld" / "configurations-main-x"
    decoy.mkdir(parents=True, exist_ok=True)
    (decoy / "llm_calls.jsonl").write_text("{}")
    return d


@pytest.fixture
def synth(tmp_path):
    build_bundle(tmp_path)
    return FrozenBundle(tmp_path).run("main")


def test_synthetic_nan_is_unscorable_never_zero(synth):
    pairs = {(p.job_id, p.profile_id): p for p in synth.pairs()}
    nan_pair = pairs[("j2", "p3")]
    assert all(
        nan_pair.configs[c] == {"status": "unscorable", "score": None, "advances": None}
        for c in CONFIGS
    )
    zero = pairs[("j1", "p1")].configs["B"]
    assert zero == {"status": "ready", "score": 0.0, "advances": False}, "real zero stays zero"
    assert config_entry(NAN)["score"] is None and config_entry(None)["status"] == "unscorable"
    c = synth.counts()
    assert c["rows_all_unscorable"] == 1 and c["per_configuration"]["B"]["unscorable"] == 1
    assert c["per_configuration"]["B"]["zero_scores"] == 1
    assert c["per_configuration"]["BTU"]["advancing"] == 1  # only the 1.0 row; NaN not counted


def test_synthetic_native_ids_and_frozen_mode(synth):
    assert synth.execution_mode == EXECUTION_MODE == "frozen"
    for p in synth.pairs():
        assert p.execution_mode == "frozen" and p.id_kind == "native_djinni"
    assert synth.score_tuples()[2] == ("j2", "p3", None, None, None, None)
    assert synth.lookup("j1", "p2").configs["BU"]["score"] == 0.75
    assert synth.lookup("nope", "nope") is None


def test_synthetic_invariants_pass_and_detect_violations(tmp_path):
    build_bundle(tmp_path / "ok")
    ok = FrozenBundle(tmp_path / "ok").run("main").invariants()
    # synthetic bundle has 3 rows, so only the pin-count check differs from a real bundle
    assert {k for k, v in ok["checks"].items() if not v["ok"]} == {"pair_count_matches_pin"}

    bad_rows = [
        ("j1", "p1", True, True, 0.9, 0.1, 0.1, 0.1),  # B > BU: monotonicity violation
        ("j1", "p2", True, True, NAN, 0.2, 0.2, 0.2),  # partial NaN row
        ("j1", "p2", True, True, 0.1, 0.1, 0.1, 1.5),  # duplicate key + out of range
        ("j9", "p9", True, False, 0.1, 0.1, 0.1, 0.1),  # nested flag false
    ]
    summary = {"nesting_violations": 0, "pairs": 4, "source_run": R.ROLE_PINS["main"]["source_run"]}
    build_bundle(tmp_path / "bad", rows=bad_rows, summary=summary)
    res = FrozenBundle(tmp_path / "bad").run("main").invariants()
    bad = {k for k, v in res["checks"].items() if not v["ok"]}
    assert {
        "unique_pair_keys",
        "all_nested_flag_true",
        "nan_is_all_or_none_per_row",
        "monotone_B<=BU,BT<=BTU",
        "scores_in_unit_interval",
        "summary_nesting_violations_recomputed",
    } <= bad
    assert res["ok"] is False


def test_synthetic_hash_mismatch_is_rejected_before_any_data_is_exposed(tmp_path):
    build_bundle(tmp_path, tamper=True)
    run = FrozenBundle(tmp_path).run("main")
    with pytest.raises(BundleIntegrityError) as e:
        run.pairs()
    assert e.value.code == "manifest_hash_mismatch" and "scores.parquet" in str(e.value)
    report = run.verify(raise_on_mismatch=False)
    assert report["scores.parquet"]["ok"] is False and report["summary.json"]["ok"] is True


def test_synthetic_missing_file_fails_closed(tmp_path):
    d = build_bundle(tmp_path)
    (d / "scores.parquet").unlink()
    with pytest.raises(BundleIntegrityError):
        FrozenBundle(tmp_path).run("main").pairs()


def test_synthetic_unknown_role_missing_layout_and_ambiguity(tmp_path):
    build_bundle(tmp_path)
    b = FrozenBundle(tmp_path)
    with pytest.raises(BundleError) as e:
        b.run("held_out")
    assert e.value.code == "unknown_role"
    with pytest.raises(BundleError) as e:
        b.run("sensitivity")  # not present in this bundle
    assert e.value.code == "canonical_run_not_unique"
    with pytest.raises(BundleError) as e:
        FrozenBundle(tmp_path / "empty")
    assert e.value.code == "bundle_layout_missing"
    src = tmp_path / R.RESCORED_REL / "configurations-main-synthetic-main" / "manifest.json"
    dup = tmp_path / R.RESCORED_REL / "configurations-main-synthetic-dup"
    dup.mkdir()
    (dup / "manifest.json").write_text(src.read_text())
    with pytest.raises(BundleError) as e:
        FrozenBundle(tmp_path).run("main")
    assert e.value.code == "canonical_run_not_unique"


def test_synthetic_never_opens_prompt_logs_or_restricted_files(tmp_path):
    build_bundle(tmp_path)
    b = FrozenBundle(tmp_path)
    run = b.run("main")
    run.verify()
    run.pairs(), run.counts(), run.invariants(), run.provenance()
    run.inference_summary(), run.resolution_summary()
    forbidden = [f for f in b.touched_files if any(x in f for x in R.FORBIDDEN_FRAGMENTS)]
    assert b.touched_files and not forbidden
    with pytest.raises(BundleError) as e:
        b._open_guard(tmp_path / "outputs" / "withheld" / "x" / "llm_calls.jsonl")
    assert e.value.code == "forbidden_file"


def test_synthetic_provenance_has_no_paths_or_content(synth):
    prov = synth.provenance()
    blob = json.dumps(prov)
    assert "/root/" not in blob and "SYNTHETIC QUOTE" not in blob
    assert prov["sample_file"] == "sample.csv" and prov["execution_mode"] == "frozen"
    assert prov["git_dirty"] is True and prov["linker_threshold"] == 0.6 and prov["omega"] == 0.5
    assert any("not new inference" in x for x in prov["limitations"])


def test_synthetic_raw_records_flagged_unvalidated_and_summaries_content_free(synth):
    raw = synth.raw_inferences()
    assert raw[0]["validated"] is False and raw[0]["execution_mode"] == "frozen"
    assert raw[0]["evidence"] == "SYNTHETIC QUOTE"  # private accessor may hold content
    inf, res = synth.inference_summary(), synth.resolution_summary()
    assert inf["validated_against_current_sources"] is False
    assert res["by_outcome"] == {"esco_skill": 1, "unresolvable": 1}
    assert "SYNTHETIC QUOTE" not in json.dumps([inf, res])
    nan_rows = [r for r in synth.raw_resolutions() if r["confidence"] is None]
    assert nan_rows
    assert all(not (isinstance(v, float) and math.isnan(v)) for r in nan_rows for v in r.values())


def test_contribution_reconstruction_is_explicitly_unavailable(synth):
    c = synth.contribution_reconstruction()
    assert c["available"] is False and "scorer parity" in c["reason"]


def test_threshold_matches_shared_contract():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
    from api import screening_contract as sc

    assert sc.THRESHOLD == R.THRESHOLD and tuple(sc.CONFIGURATIONS) == R.CONFIGS


# ---------------------------------------------------------------------- real bundle
BUNDLE = os.environ.get("SCREENING_RUN_BUNDLE")
real = pytest.mark.skipif(not BUNDLE, reason="SCREENING_RUN_BUNDLE not set (real bundle not read)")

# Reference values transcribed from RUN_BUNDLE_CODEX_BRIEF.md (verified there on 2026-12-01).
REFERENCE = {
    "main": {
        "pairs": 540, "jobs": 238, "profiles": 538, "in_cat": 451, "null_rows": 21,
        "advance": {"B": 71, "BU": 111, "BT": 114, "BTU": 178},
        "zeros": {"B": 349, "BU": 297, "BT": 257, "BTU": 173},
    },
    "sensitivity": {
        "pairs": 200, "jobs": 98, "profiles": 200, "in_cat": 166, "null_rows": 7,
        "advance": {"B": 24, "BU": 39, "BT": 42, "BTU": 72},
    },
}  # fmt: skip


@pytest.fixture(scope="module")
def bundle():
    return FrozenBundle(BUNDLE)


@real
@pytest.mark.parametrize("role", ["main", "sensitivity"])
def test_real_manifest_hashes_verify(bundle, role):
    rep = bundle.run(role).verify()
    assert set(rep) >= set(TABLE_FILES)
    assert all(r["ok"] for r in rep.values())


@real
@pytest.mark.parametrize("role", ["main", "sensitivity"])
def test_real_aggregates_match_independent_pyarrow_and_brief(bundle, role):
    run, ref = bundle.run(role), REFERENCE[role]
    c = run.counts()
    raw = pq.read_table(run.directory / "scores.parquet").to_pydict()  # independent path
    n = len(raw["job_id"])
    got = (c["pairs"], c["unique_jobs"], c["unique_profiles"])
    assert got == (n, len(set(raw["job_id"])), len(set(raw["profile_id"])))
    assert got == (ref["pairs"], ref["jobs"], ref["profiles"])
    assert c["in_category_true"] == ref["in_cat"] == sum(raw["in_category"])
    assert c["rows_all_unscorable"] == ref["null_rows"]
    for cfg in CONFIGS:
        ready = [
            v for v in raw[f"score_{cfg}"] if v is not None and not math.isnan(v)
        ]  # nulls = unscorable
        per = c["per_configuration"][cfg]
        assert per["unscorable"] == n - len(ready)
        assert per["advancing"] == sum(v >= 0.25 for v in ready) == ref["advance"][cfg]
        if "zeros" in ref:
            assert per["zero_scores"] == ref["zeros"][cfg]


@real
@pytest.mark.parametrize("role", ["main", "sensitivity"])
def test_real_invariants_hold(bundle, role):
    res = bundle.run(role).invariants()
    assert res["ok"], {k: v for k, v in res["checks"].items() if not v["ok"]}


@real
def test_real_null_scores_are_unscorable_not_zero(bundle):
    nulls = [p for p in bundle.run("main").pairs() if p.configs["B"]["status"] == "unscorable"]
    assert len(nulls) == 21
    assert all(
        p.configs[c]["score"] is None and p.configs[c]["advances"] is None
        for p in nulls
        for c in CONFIGS
    )


@real
def test_real_sensitivity_pairs_are_a_subset_of_main(bundle):
    main = {(p.job_id, p.profile_id) for p in bundle.run("main").pairs()}
    sens = {(p.job_id, p.profile_id) for p in bundle.run("sensitivity").pairs()}
    assert sens <= main and len(sens) == 200


@real
def test_real_provenance_and_summaries_are_sanitised_and_frozen(bundle):
    for role, model in (("main", "Qwen/Qwen3-14B-AWQ"), ("sensitivity", "microsoft/phi-4")):
        run = bundle.run(role)
        prov = run.provenance()
        assert prov["model"] == model and prov["omega"] == 0.5
        assert prov["linker_threshold"] == 0.6 and prov["occupation_threshold"] == 0.55
        assert "/root/" not in json.dumps(prov) and prov["execution_mode"] == "frozen"
        inf, res = run.inference_summary(), run.resolution_summary()
        assert inf["validated_against_current_sources"] is False
        assert inf["by_status"].get("inferred", 0) == inf["inferred_with_span"] > 0
        assert res["esco_skill_rows"] == res["esco_skill_rows_with_uri"] > 0
    main = bundle.run("main")
    assert main.inference_summary()["rows"] == 5813 and main.resolution_summary()["rows"] == 10289


@real
def test_real_run_never_touches_prompt_logs_or_restricted_files():
    b = FrozenBundle(BUNDLE)
    for role in b.roles():
        r = b.run(role)
        r.verify(), r.pairs(), r.invariants(), r.inference_summary(), r.resolution_summary()
        r.raw_inferences(), r.raw_resolutions()
    bad = [f for f in b.touched_files if any(x in f for x in R.FORBIDDEN_FRAGMENTS)]
    assert not bad and all("rescored3" in f for f in b.touched_files), b.touched_files
