"""Blind review export, merge, adjudication and agreement (SYNTHETIC texts)."""

import csv
import json
from pathlib import Path

import pytest
from dpgnn_labels import review as R
from dpgnn_labels import schema as S

PAIRS = [("J1", "P1"), ("J1", "P2"), ("J2", "P1"), ("J2", "P2")]
PROTOCOL = json.loads((Path(R.__file__).parent / "protocol.json").read_text())


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_export_creates_one_file_per_reviewer_and_direction_with_a_separate_key(store, tmp_path):
    m = R.export_review(PAIRS, store, tmp_path, seed=11)
    assert sorted(m["files"]) == sorted(f"review_{r}_{d}.csv" for r in ("R1", "R2") for d in S.DIRECTIONS)
    assert (tmp_path / "review_KEY_do_not_share.json").exists() and (tmp_path / "REVIEWER_INSTRUCTIONS.md").exists()
    key = json.loads((tmp_path / "review_KEY_do_not_share.json").read_text())
    assert len(key) == 4 * len(PAIRS) and len({k for k in key}) == len(key)


def test_reviewer_files_contain_no_ids_ranks_scores_votes_or_other_direction(store, tmp_path):
    R.export_review(PAIRS, store, tmp_path, seed=11)
    banned = (
        "J1",
        "J2",
        "P1",
        "P2",
        "rank",
        "score",
        "vote",
        "panel",
        "bm25",
        "minilm",
        "employer_label",
        "candidate_label",
    )
    for path in tmp_path.glob("review_R*_*.csv"):
        rows = read_csv(path)
        assert list(rows[0]) == R.REVIEW_COLUMNS
        R.assert_blind_columns(rows[0].keys())
        for r in rows:
            blob = " ".join(v for k, v in r.items() if k not in ("question",))
            assert not any(b in blob.split() for b in ("J1", "J2", "P1", "P2"))
            assert not any(b in k.lower() for k in r for b in ("rank", "score", "vote", "panel", "stratum"))
            assert all(r[c] == "" for c in R.ANSWER_COLUMNS)
    emp = read_csv(tmp_path / "review_R1_employer_to_candidate.csv")
    cand = read_csv(tmp_path / "review_R1_candidate_to_job.csv")
    assert all("remote backend Python role" not in r["candidate_text"] for r in emp)  # masked
    assert any("█" in r["candidate_text"] for r in emp)
    assert all("6 years of Python" not in r["candidate_text"] for r in cand)  # preference only


def test_two_reviewers_get_independent_shuffles_and_ids(store, tmp_path):
    R.export_review(PAIRS * 1, store, tmp_path, seed=3)
    a = [r["item_id"] for r in read_csv(tmp_path / "review_R1_employer_to_candidate.csv")]
    b = [r["item_id"] for r in read_csv(tmp_path / "review_R2_employer_to_candidate.csv")]
    c = [r["item_id"] for r in read_csv(tmp_path / "review_R1_candidate_to_job.csv")]
    assert set(a).isdisjoint(b) and set(a).isdisjoint(c)  # same pair, different opaque ids
    assert R.item_id(3, "R1", S.EMPLOYER, "J1", "P1") == R.item_id(3, "R1", S.EMPLOYER, "J1", "P1")


def test_non_blind_columns_are_refused():
    with pytest.raises(ValueError):
        R.assert_blind_columns(["item_id", "panel_label"])
    with pytest.raises(ValueError):
        R.assert_blind_columns(["item_id", "retrieval_rank"])


def test_answers_parse_unknown_blank_and_reject_bad_labels(store, tmp_path):
    R.export_review(PAIRS[:2], store, tmp_path, seed=5)
    key = json.loads((tmp_path / "review_KEY_do_not_share.json").read_text())
    path = tmp_path / "review_R1_candidate_to_job.csv"
    rows = read_csv(path)
    rows[0]["label"], rows[1]["label"] = "unknown", "1"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=R.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    ans = R.load_answers(path, key)
    assert sorted((a["label"] for a in ans.values() if a["answered"]), key=str) == [1, "unknown"]
    rows[0]["label"] = "maybe"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=R.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError):
        R.load_answers(path, key)


def test_quotes_in_review_answers_are_validated_against_the_item_text(store, tmp_path):
    R.export_review(PAIRS[:1], store, tmp_path, seed=5)
    key = json.loads((tmp_path / "review_KEY_do_not_share.json").read_text())
    path = tmp_path / "review_R1_employer_to_candidate.csv"
    rows = read_csv(path)
    rows[0].update(label="1", quote_posting="Strong Python experience", quote_candidate="invented skill phrase")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=R.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    texts = {rows[0]["item_id"]: (rows[0]["job_text"], rows[0]["candidate_text"])}
    assert R.load_answers(path, key, texts)[rows[0]["item_id"]]["quotes_valid"] is False


def test_human_agreement_distinguishes_unknown_from_rejection():
    a1 = {f"p{i}": v for i, v in enumerate([1, 1, 0, 0, "unknown", "unknown", 1, 0, None])}
    a2 = {f"p{i}": v for i, v in enumerate([1, 0, 0, 0, "unknown", 1, 1, "unknown", 1])}
    r = R.human_agreement(a1, a2, {}, S.CANDIDATE)
    assert r["items_answered_by_both"] == 8  # the unanswered row is excluded, not counted as a rejection
    assert r["binary_overlap_items"] == 5 and r["disagreements"] == 3
    assert r["unknown_rate"]["R1"] == 2 / 8 and r["unknown_rate"]["R2"] == 2 / 8
    assert r["cohen_kappa_binary_overlap"] is not None


def test_adjudication_sheet_shows_only_human_answers_for_disagreements(store):
    pa = {
        ("J1", "P1"): (1, 0),
        ("J1", "P2"): (1, 1),
        ("J2", "P1"): ("unknown", 1),
        ("J2", "P2"): (None, 1),
    }
    rows = R.adjudication_rows(pa, store, S.EMPLOYER)
    assert len(rows) == 2  # the agreement and the unanswered item are not adjudicated
    for r in rows:
        assert set(r) >= {"reviewer_1_label", "reviewer_2_label", "adjudicated_label"}
        assert not any(w in k.lower() for k in r for w in ("panel", "vote", "judge", "score", "rank", "model"))
    final = R.final_human_labels(pa, {("J1", "P1"): 1, ("J2", "P1"): "unknown"})
    assert final == {("J1", "P2"): 1, ("J1", "P1"): 1, ("J2", "P1"): "unknown"}


def test_panel_vs_human_table_reports_coverage_abstention_balance_and_groups():
    panel = {"a": 1, "b": 1, "c": 0, "d": None, "e": 1, "f": 0}
    human = {"a": 1, "b": 0, "c": 0, "d": 1, "e": "unknown", "f": 0}
    t = R.panel_vs_human(panel, human, groups={"a": "short", "b": "short", "c": "long", "f": "long"})
    assert t["items"] == 6 and t["panel_coverage"] == 5 / 6 and t["panel_abstention"] == 1 / 6
    assert t["binary_overlap"] == 4 and t["agreement_on_binary_overlap"] == 0.75
    assert t["panel_known_but_human_unknown"] == 1 and t["panel_unknown_but_human_known"] == 1
    assert t["class_balance_human"] == {1: 2, 0: 3} and t["confusion_panel_human"]["1|0"] == 1
    assert t["agreement_by_group"] == {
        "long": {"n": 2, "agreement": 1.0},
        "short": {"n": 2, "agreement": 0.5},
    }


def test_acceptance_uses_the_predeclared_protocol_and_flags_small_samples():
    assert PROTOCOL["status"] == "proposed_pending_user_confirmation"
    tiny = R.panel_vs_human({"a": 1}, {"a": 1})
    assert R.acceptance_check(tiny, PROTOCOL, S.EMPLOYER)["status"] == "inconclusive_sample_too_small"
    panel = {i: i % 2 for i in range(40)}
    good = R.panel_vs_human(panel, dict(panel))
    assert (
        R.acceptance_check(good, PROTOCOL, S.EMPLOYER, human_kappa=0.8, order_flip=0.05, valid_vote_rate=0.95)["status"]
        == "meets_protocol"
    )
    bad = R.panel_vs_human(panel, {i: 1 - (i % 2) if i < 20 else i % 2 for i in range(40)})
    res = R.acceptance_check(bad, PROTOCOL, S.EMPLOYER)
    assert res["status"] == "fails_protocol" and not res["checks"]["panel_human_agreement"]["ok"]


def test_wilson_interval_and_kappa_edges():
    lo, hi = R.wilson(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0 and R.wilson(0, 0) is None
    assert R.cohen_kappa([], []) is None and R.cohen_kappa([1, 1], [1, 1]) is None  # degenerate: no variance
