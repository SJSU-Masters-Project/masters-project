"""Historical import and the shared export (SYNTHETIC fixture tree; optional real-data check)."""

import csv
import json
import os
from pathlib import Path

import pytest
from conftest import CV, JOB_LONG, LOOKING_FOR
from dpgnn_labels import export as X
from dpgnn_labels import historical as H
from dpgnn_labels import schema as S
from dpgnn_labels import votes as V


def make_pairs_dir(tmp_path, *, labels=None):
    """A tiny SYNTHETIC copy of the old panel layout: final_labels.csv + one judge file."""
    d = tmp_path / "pairs"
    (d / "labels").mkdir(parents=True)
    rows = labels or [("P00001", "test", "J1", "P1", "1", "unanimous"), ("P00002", "train", "J2", "P2", "0", "majority")]
    with (d / "final_labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "split", "job_id", "cv_id", "label", "label_source", "sources", "proxy_grade"])
        for pid, split, j, c, lab, src in rows:
            w.writerow([pid, split, j, c, lab, src, "bm25_top", "1"])
    ans = {"job_id": "J1", "candidates": [
        {"candidate_id": "C1", "verdict": 1, "reason": "x", "requirements": [
            {"requirement": "strong python experience with django", "evidence": "6 years of python and django experience", "met": True},
            {"requirement": "never in the job text at all", "evidence": None, "met": False}]},
        {"candidate_id": "C2", "verdict": 0, "reason": "y", "requirements": [
            {"requirement": "SQL database skills", "evidence": None, "met": False}]}]}  # fmt: skip
    rec = {"batch_id": "B1", "judge": "j-a", "job_id": "J1", "candidate_map": {"C1": "P00001", "C2": "P00002"},
           "raw": "```json\n" + json.dumps(ans) + "\n```", "status": "ok",
           "labels": {"P00001": {"verdict": 1, "raw_verdict": 1, "valid": True, "problems": []},
                      "P00002": {"verdict": 0, "raw_verdict": 0, "valid": True, "problems": []}}}  # fmt: skip
    (d / "labels" / "j-a.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (d / "labels" / "prompt_used.md").write_text("old prompt", encoding="utf-8")
    return d


def test_import_preserves_original_labels_and_marks_candidate_side_unknown(store, tmp_path):
    d = make_pairs_dir(tmp_path)
    rows, report = H.import_historical(d, store)
    assert H.verify_preserved(rows, d) == {"same_pairs": True, "same_labels": True, "count": 2,
                                           "all_candidate_labels_null": True, "all_split_historical": True}  # fmt: skip
    for r in rows:
        assert r["split"] == "historical" and r["candidate_label"] is None
        assert r["label_status"] == {S.EMPLOYER: "historical_panel", S.CANDIDATE: "not_judged"}
        assert r["pair_status"] in ("employer_positive_candidate_unknown", "employer_negative_candidate_unknown")
        assert r["provenance"]["original_pair_id"].startswith("P0000")
        assert r["provenance"]["human_spot_checks_completed"] == 0
        assert r["rubric_versions"][S.EMPLOYER] == S.HISTORICAL_RUBRIC
    assert {r["employer_label"] for r in rows} == {0, 1}
    assert report["original_label_counts"] == {"1": 1, "0": 1}


def test_evidence_is_relocated_in_exact_text_and_unlocatable_quotes_are_dropped(store, tmp_path):
    rows, report = H.import_historical(make_pairs_dir(tmp_path), store)
    first = next(r for r in rows if r["employer_label"] == 1)
    ev = first["evidence"][S.EMPLOYER]
    assert {e["role"] for e in ev} == {"requirement", "support"}
    for e in ev:  # lower-case judge spelling was replaced by the exact source spelling
        text = store.job("J1")["Long Description"] if e["source"]["entity"] == "job" else store.profile("P1")["CV"]
        assert text[e["start"] : e["end"]] == e["quote"] and e["match_kind"] in ("exact", "normalized")
        assert S.validate_evidence_item(e, lambda s: JOB_LONG if s["entity"] == "job" else CV) == []
    # the invented requirement (pair 1) and pair 2's requirement (not in ITS job text) are both dropped
    assert report["evidence_recovery"]["requirement_unlocated"] == 2
    assert not any(e["quote"] == "never in the job text at all" for e in ev)


def test_preference_visibility_to_old_judges_is_recorded(store):
    assert H.preference_visibility(CV, LOOKING_FOR) == "fully_visible"
    assert H.preference_visibility(CV, "") == "no_preference_field"
    assert H.preference_visibility("x" * 4100 + " " + LOOKING_FOR, LOOKING_FOR) == "outside_window"
    assert H.preference_visibility("x" * 3990 + " " + LOOKING_FOR, LOOKING_FOR) == "partly_visible"
    assert H.preference_visibility("abc", "zzz not inside") == "not_located"


def test_verify_preserved_detects_a_changed_label(store, tmp_path):
    d = make_pairs_dir(tmp_path)
    rows, _ = H.import_historical(d, store)
    rows[0]["employer_label"] = 1 - rows[0]["employer_label"]
    assert H.verify_preserved(rows, d)["same_labels"] is False
    assert H.verify_preserved(rows[:1], d)["same_pairs"] is False


def test_export_roundtrip_csv_blank_means_unknown_and_validates_against_sources(store, tmp_path):
    d = make_pairs_dir(tmp_path)
    rows, _ = H.import_historical(d, store)
    m = X.write_directional_labels(rows, tmp_path / "out", "hist")
    assert m["rows"] == 2 and m["candidate_label_counts"] == {"null": 2} and m["schema_version"] == S.SCHEMA_VERSION
    with (tmp_path / "out" / "hist.csv").open(newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert all(r["candidate_label"] == "" and r["employer_label"] in ("0", "1") for r in got)
    assert X.validate_export(tmp_path / "out" / "hist.jsonl", store) == {"rows": 2, "problems": {}, "ok": True}


def test_validation_catches_tampered_quotes_hashes_and_missing_fields(store, tmp_path):
    d = make_pairs_dir(tmp_path)
    rows, _ = H.import_historical(d, store)
    out = tmp_path / "out"
    X.write_directional_labels(rows, out, "hist")
    tampered = json.loads(json.dumps(rows))
    tampered[0]["evidence"][S.EMPLOYER][0]["quote"] = "tampered"
    del tampered[1]["rubric_version"]
    bad = out / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in tampered), encoding="utf-8")
    res = X.validate_export(bad, store, check_hashes=False)
    assert not res["ok"]
    assert any("evidence_offsets_do_not_match_source" in k for k in res["problems"]) and "missing:rubric_version" in res["problems"]


def test_row_contract_rejects_bad_labels_splits_and_evidence_keys():
    base = {"job_id": "J", "profile_id": "P", "split": "train", "candidate_label": None, "employer_label": 1,
            "evidence": {S.EMPLOYER: [], S.CANDIDATE: []}, "rubric_version": "v", "label_source": "s",
            "label_status": {S.EMPLOYER: "historical_panel"}}  # fmt: skip
    assert S.validate_label_row(base) == []
    assert "employer_label_invalid" in S.validate_label_row(dict(base, employer_label=True))
    assert "employer_label_invalid" in S.validate_label_row(dict(base, employer_label=2))
    assert "split_invalid" in S.validate_label_row(dict(base, split="valid"))
    assert "evidence_not_keyed_by_both_directions" in S.validate_label_row(dict(base, evidence={S.EMPLOYER: []}))
    known_no_evidence = dict(base, label_status={S.EMPLOYER: "unanimous"})
    assert "evidence_employer_to_candidate_missing_for_known_label" in S.validate_label_row(known_no_evidence)
    assert "evidence_candidate_to_job_present_for_unknown_label" in S.validate_label_row(dict(base, evidence={S.EMPLOYER: [], S.CANDIDATE: [{"x": 1}]}))


def test_duplicate_pairs_are_refused(store, tmp_path):
    rows, _ = H.import_historical(make_pairs_dir(tmp_path), store)
    with pytest.raises(ValueError):
        X.write_directional_labels(rows + rows[:1], tmp_path / "o", "dup")


def test_row_from_aggregation_keeps_evidence_only_from_agreeing_valid_votes(ctx):
    emp_ok = {"verdict": 1, "reason_code": "requirements_met_direct", "reason": "ok", "requirements": [
        {"requirement": "Strong Python experience with Django", "importance": "core", "main": True,
         "evidence": "6 years of Python and Django experience", "evidence_kind": "direct", "met": True}]}  # fmt: skip
    pref = {"dimension": "work_mode", "strength": "soft", "preference": "a remote backend Python role",
            "posting_evidence": "We offer remote work", "relation": "satisfied"}  # fmt: skip
    cand_ok = {"verdict": 1, "reason_code": "stated_preferences_satisfied", "reason": "ok", "preferences": [pref]}
    votes = {S.EMPLOYER: [V.parse_employer_vote(emp_ok, ctx, f"j{i}") for i in range(3)],
             S.CANDIDATE: [V.parse_candidate_vote(cand_ok, ctx, f"j{i}") for i in range(3)]}  # fmt: skip
    votes[S.EMPLOYER].append(V.Vote("J1", "P1", S.EMPLOYER, "dissent", label=0, valid=True))
    row = X.row_from_aggregation("J1", "P1", "validation", V.pair_labels(votes), votes)
    assert (row["employer_label"], row["candidate_label"], row["pair_status"]) == (1, 1, "mutual_positive")
    assert row["label_status"][S.EMPLOYER] == "majority" and row["label_status"][S.CANDIDATE] == "unanimous"
    assert len({(e["role"], e["start"]) for e in row["evidence"][S.EMPLOYER]}) == len(row["evidence"][S.EMPLOYER])  # deduped
    assert S.validate_label_row(row, lambda s: ctx.resolve_text(s)) == []


def test_unknown_labels_export_no_evidence(ctx):
    cand_unknown = {"verdict": "unknown", "reason_code": "no_stated_preference", "reason": "x", "preferences": []}
    votes = {S.EMPLOYER: [], S.CANDIDATE: [V.parse_candidate_vote(cand_unknown, ctx, f"j{i}") for i in range(3)]}
    agg = V.pair_labels(votes)
    row = X.row_from_aggregation("J1", "P1", "validation", agg, votes)
    assert row["candidate_label"] is None and row["evidence"][S.CANDIDATE] == []
    assert row["label_status"][S.CANDIDATE] == "consensus_unknown" and row["employer_label"] is None
    assert row["pair_status"] == "both_unknown"


REAL = os.environ.get("DPGNN_REAL_PAIRS_DIR")


@pytest.mark.skipif(not REAL, reason="DPGNN_REAL_PAIRS_DIR not set: real 1,748-judgment import not re-run here")
def test_real_historical_import_counts_and_source_resolution():
    from dpgnn_labels.cli import default_parquet
    from dpgnn_labels.sources import ParquetStore

    final = H.read_final_labels(REAL)
    store = ParquetStore(default_parquet("jobs"), default_parquet("profiles")).load([r["job_id"] for r in final], [r["cv_id"] for r in final])
    rows, report = H.import_historical(REAL, store)
    assert len(rows) == 1748 and report["original_label_counts"] == {"1": 448, "0": 1300}
    assert H.verify_preserved(rows, REAL)["same_labels"]
    out = Path(os.environ.get("TMPDIR", "/tmp")) / "dpgnn_real_hist_test"
    X.write_directional_labels(rows, out, "h")
    assert X.validate_export(out / "h.jsonl", store)["ok"]
