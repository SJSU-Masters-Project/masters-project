"""Tests for the incomplete-judgment, significance and calibration metric extensions."""

import math

import pytest

from experiments.dpgnn_model.metrics import (
    binary_calibration_metrics,
    bpref_score,
    compute_ndcg_at_k,
    condensed_ndcg_at_k,
    holm_bonferroni_correction,
    paired_randomization_test,
)


def test_condensed_ndcg_drops_unjudged_items_instead_of_scoring_them_zero():
    assert condensed_ndcg_at_k([None, None, 1, 0]) == 1.0
    judged = [0, 1, 0, 1]
    rel = {f"t{i}": v for i, v in enumerate(judged)}
    assert math.isclose(condensed_ndcg_at_k(judged), compute_ndcg_at_k(list(rel), rel, 10))
    assert math.isclose(condensed_ndcg_at_k([None, 0, None, 1]), 1 / math.log2(3))
    assert condensed_ndcg_at_k([0, 1], k=1) == 0.0
    assert math.isnan(condensed_ndcg_at_k([None, 0])) and math.isnan(condensed_ndcg_at_k([]))


def test_bpref_uses_only_judged_items():
    assert bpref_score([1, 0, 1, 0]) == 0.75
    assert bpref_score([1, None, 0, None, 1, 0]) == 0.75
    assert bpref_score([1, 1]) == 1.0 and bpref_score([0, 0, 1]) == 0.0
    assert math.isnan(bpref_score([0, None]))


def test_randomization_test_is_exact_for_few_queries():
    r = paired_randomization_test([1.0] * 5, [0.0] * 5)
    assert (
        r["method"] == "exact_enumeration" and r["n_permutations"] == 32 and r["p_value"] == 2 / 32
    )
    same = paired_randomization_test([0.3, 0.4], [0.3, 0.4])
    assert same["p_value"] == 1.0 and same["mean_diff"] == 0.0
    flipped = paired_randomization_test([0.0] * 5, [1.0] * 5)
    assert flipped["p_value"] == r["p_value"]  # two-sided


def test_randomization_test_monte_carlo_is_seeded_and_pairs_by_query():
    a = {f"q{i}": 0.5 + 0.01 * (i % 7) for i in range(40)}
    b = {f"q{i}": 0.3 for i in range(40)}
    r1, r2 = (
        paired_randomization_test(a, b, n_permutations=2000),
        paired_randomization_test(a, b, n_permutations=2000),
    )
    assert r1 == r2 and r1["method"] == "monte_carlo" and r1["p_value"] == 1 / 2001
    partial = paired_randomization_test(
        {"x": 1.0, "y": float("nan"), "z": 0.5}, {"x": 0.0, "y": 0.0, "w": 1.0}
    )
    assert partial["n_queries"] == 1 and partial["n_dropped"] == 1
    assert paired_randomization_test({}, {})["p_value"] is None
    with pytest.raises(ValueError):
        paired_randomization_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_randomization_test({"a": 1.0}, [1.0])


def test_holm_step_down_is_monotone_capped_and_keyed_like_the_input():
    out = holm_bonferroni_correction({"a": 0.01, "b": 0.04, "c": 0.03})
    assert list(out) == ["a", "b", "c"]
    assert out == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert holm_bonferroni_correction({"x": 0.9, "y": 0.8}) == {"x": 1.0, "y": 1.0}
    assert holm_bonferroni_correction({}) == {}
    with pytest.raises(ValueError):
        holm_bonferroni_correction({"x": float("nan")})


def test_binary_calibration_metrics_known_values():
    r = binary_calibration_metrics([1, 0, 1], [0.9, 0.8, 0.7])
    assert math.isclose(r["pr_auc"], 0.5 + 0.5 * 2 / 3)
    assert math.isclose(r["precision_at_recall_80"], 2 / 3) and math.isclose(
        r["precision_at_recall_90"], 2 / 3
    )
    assert math.isclose(r["brier_score"], (0.01 + 0.64 + 0.09) / 3)
    perfect = binary_calibration_metrics([1, 1, 0], [1.0, 1.0, 0.0])
    assert (perfect["pr_auc"], perfect["brier_score"], perfect["ece"]) == (1.0, 0.0, 0.0)
    tied = binary_calibration_metrics([1, 0], [0.5, 0.5])
    assert tied["pr_auc"] == 0.5 and tied["ece"] == 0.0  # one threshold for tied scores


def test_unknown_labels_are_excluded_not_negated_and_bad_inputs_raise():
    r = binary_calibration_metrics([1, None, None], [1.0, 0.9, 0.1])
    assert r["n"] == 1 and r["n_unknown_excluded"] == 2 and r["brier_score"] == 0.0
    none = binary_calibration_metrics([0, 0], [0.2, 0.4])
    assert none["pr_auc"] is None and none["brier_score"] == pytest.approx(0.1)
    assert binary_calibration_metrics([None], [0.5])["brier_score"] is None
    for bad in (([1], [1.2]), ([2], [0.5]), ([1], [float("nan")]), ([1, 0], [0.5])):
        with pytest.raises(ValueError):
            binary_calibration_metrics(*bad)
