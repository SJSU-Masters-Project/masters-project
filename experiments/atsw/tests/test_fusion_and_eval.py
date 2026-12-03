"""ATSW fusion, screener, edges and ablation harness. All skills and numbers are SYNTHETIC."""

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.atsw import ablations as A
from experiments.atsw.contracts import (
    ATSWConfig,
    ContractViolation,
    SubstitutabilityProvider,
    TaxonomyProvider,
)
from experiments.atsw.fusion import compute_atsw_weight
from experiments.atsw.screening_adapter import (
    PAIR_FEATURE_NAMES,
    CandidateSkill,
    JobRequirement,
    extract_sparsified_skill_edges,
    make_weight_fn,
    score_candidate_job_max_alignment,
)


class Tax:
    """SYNTHETIC taxonomy: ``table[(s_c, s_r)]`` overrides; unknown pairs are distant."""

    def __init__(self, table=None):
        self.table, self.calls = table or {}, []

    def score_pair(self, s_c, s_r, *, beta=0.1):
        self.calls.append((s_c, s_r, beta))
        row = {
            "relation_type": "exact" if s_c == s_r else "distant",
            "w_tax": 0.0,
            "w_sym_faith": 0.1,
            "non_transversal_mask": 1,
            "prereq_relation": None,
            "ic_mica": 2.0,
            "ic_r": 4.0,
            "ic_c": 3.0,
            "mica": "m",
            "s_c_reuse_level": "sector-specific",
            "s_r_reuse_level": "sector-specific",
        }
        row.update(self.table.get((s_c, s_r), {}))
        return {"s_c": s_c, "s_r": s_r, **row}


class Sub:
    def __init__(self, table=None, discount=0.0):
        self.table, self.discount, self.calls = table or {}, discount, []

    def score_pair(self, s_c, s_r, *, eta=0.7):
        self.calls.append((s_c, s_r, eta))
        value = self.table.get((s_c, s_r), 0.0)
        if value is not None:
            value = value * (1 - eta * self.discount)
        keys = ("s_2nd_inc", "s_2nd_sym", "comp_conj", "s_sub_dist", "n_or", "n_and", "s_alt")
        return {"s_c": s_c, "s_r": s_r, **{k: 0.0 for k in keys}, "s_sub": value}


def rel(relation, w_tax, **kw):
    return {"relation_type": relation, "w_tax": w_tax, **kw}


def weight(s_c, s_r, tax, sub=None, cfg=None, verified=True, quote="quoted text"):
    return compute_atsw_weight(
        s_c,
        s_r,
        evidence_verified=verified,
        verbatim_quote=quote,
        taxonomy=tax,
        subst=sub or Sub(),
        config=cfg or ATSWConfig(),
    )


def test_fixture_providers_satisfy_the_protocols_and_defaults_are_frozen():
    assert isinstance(Tax(), TaxonomyProvider) and isinstance(Sub(), SubstitutabilityProvider)
    c = ATSWConfig()
    assert (c.beta, c.eta, c.tau_min, c.tau_sub, c.tau_edge, c.top_k_skill_edges) == (
        0.1,
        0.7,
        0.25,
        0.30,
        0.55,
        5,
    )
    assert c.enforce_transversal_exclusion and c.enforce_complement_discount


@pytest.mark.parametrize(
    "verified,quote,reason",
    [
        (False, "q", "evidence_not_verified"),
        (True, "  ", "missing_quote"),
        (None, "q", "evidence_not_verified"),
    ],
)
def test_closed_evidence_gate_gives_zero_without_consulting_providers(verified, quote, reason):
    tax, sub = Tax(), Sub()
    p = weight("a", "a", tax, sub, verified=verified, quote=quote)
    assert p.w_atsw == 0.0 and p.gated_out_reason == reason and p.verbatim_quote == ""
    assert tax.calls == [] and sub.calls == [] and p.relation_type == "unevaluated"


def test_exact_is_one_and_provenance_is_complete():
    p = weight("py", "py", Tax())
    assert (p.w_atsw, p.relation_type, p.gated_out_reason, p.verbatim_quote) == (
        1.0,
        "exact",
        None,
        "quoted text",
    )
    assert (
        p.ic_ratio == 0.5
        and p.s_sub is None
        and set(p.to_dict())
        == {
            "s_c",
            "s_r",
            "verbatim_quote",
            "relation_type",
            "mica",
            "ic_ratio",
            "s_sub",
            "w_atsw",
            "gated_out_reason",
        }
    )


def test_child_to_parent_uses_w_tax_with_a_prerequisite_floor():
    tax = Tax(
        {
            ("c", "p"): rel("child_to_parent", 0.2),
            ("c2", "p"): rel("child_to_parent", 0.2, prereq_relation="prereq_to_adv"),
            ("c3", "p"): rel("child_to_parent", 0.6, prereq_relation="prereq_to_adv"),
        }
    )
    assert weight("c", "p", tax).w_atsw == 0.2  # no tau gate without a prerequisite flag
    low = weight("c2", "p", tax)
    assert low.w_atsw == 0.0 and low.gated_out_reason == "prereq_floor_below_tau_min"
    assert weight("c3", "p", tax).w_atsw == 0.6


def test_parent_to_child_gate_and_prerequisite_cap_below_the_reverse_direction():
    tax = Tax(
        {
            ("p", "c"): rel("parent_to_child", 0.24),
            ("p", "d"): rel("parent_to_child", 0.25),
            ("p", "e"): rel("parent_to_child", 0.9, prereq_relation="prereq_to_adv"),
            ("e", "p"): rel("child_to_parent", 0.7),
            ("p", "f"): rel("parent_to_child", 0.9, prereq_relation="prereq_to_adv"),
        }
    )
    assert weight("p", "c", tax).gated_out_reason == "below_tau_min"
    assert weight("p", "d", tax).w_atsw == 0.25
    capped = weight("p", "e", tax).w_atsw
    assert capped < 0.7 and math.isclose(capped, 0.7, abs_tol=1e-5)
    missing = weight("p", "f", tax)
    assert missing.w_atsw == 0.0 and missing.gated_out_reason == "prereq_cap_reference_unavailable"


@pytest.mark.parametrize("relation", ["sibling", "occupation_related"])
def test_sibling_and_occupation_use_the_geometric_mean_with_vetoes(relation):
    tax = Tax(
        {
            ("a", "b"): rel(relation, 0.64),
            ("a", "z"): rel(relation, 0.0),
            ("a", "t"): rel(relation, 0.64, non_transversal_mask=0),
        }
    )
    sub = Sub({("a", "b"): 0.36, ("a", "z"): 0.9, ("a", "t"): 0.9})
    p = weight("a", "b", tax, sub)
    assert math.isclose(p.w_atsw, math.sqrt(0.64 * 0.36)) and p.s_sub == 0.36
    assert weight("a", "b", tax, Sub({("a", "b"): 0.29})).gated_out_reason == "below_tau_sub"
    assert weight("a", "z", tax, sub).w_atsw == 0.0  # either factor near zero removes the credit
    t = weight("a", "t", tax, sub)
    assert t.w_atsw == 0.0 and t.gated_out_reason == "transversal_excluded"
    off = weight("a", "t", tax, sub, ATSWConfig(enforce_transversal_exclusion=False))
    assert off.w_atsw > 0.7


def test_oov_uses_substitutability_alone_and_unknown_substitutability_is_not_invented():
    tax = Tax({("x", "y"): rel("oov", None)})
    assert weight("x", "y", tax, Sub({("x", "y"): 0.5})).w_atsw == 0.5
    assert weight("x", "y", tax, Sub({("x", "y"): 0.1})).w_atsw == 0.0
    unknown = weight("x", "y", tax, Sub({("x", "y"): None}))
    assert (
        unknown.w_atsw == 0.0
        and unknown.s_sub is None
        and unknown.gated_out_reason == "substitutability_unavailable"
    )


def test_distant_is_zero_and_weights_are_clamped():
    assert weight("a", "b", Tax()).gated_out_reason == "distant_relation"
    assert weight("c", "p", Tax({("c", "p"): rel("child_to_parent", 1.7)})).w_atsw == 1.0
    assert weight("c", "p", Tax({("c", "p"): rel("child_to_parent", -0.4)})).w_atsw == 0.0


def test_complement_discount_toggle_is_passed_as_eta():
    tax = Tax({("a", "b"): rel("sibling", 1.0)})
    on, off = Sub({("a", "b"): 0.8}, discount=0.5), Sub({("a", "b"): 0.8}, discount=0.5)
    with_discount = weight("a", "b", tax, on).w_atsw
    without = weight("a", "b", tax, off, ATSWConfig(enforce_complement_discount=False)).w_atsw
    assert on.calls[0][2] == 0.7 and off.calls[0][2] == 0.0 and without > with_discount


@pytest.mark.parametrize(
    "override",
    [{"relation_type": "cousin"}, {"relation_type": "exact"}, {"non_transversal_mask": 2}],
)
def test_provider_contract_violations_raise(override):
    with pytest.raises(ContractViolation):
        weight("a", "b", Tax({("a", "b"): override}))


def test_missing_key_or_wrong_pair_raises():
    class Short(Tax):
        def score_pair(self, s_c, s_r, *, beta=0.1):
            out = super().score_pair(s_c, s_r, beta=beta)
            del out["w_tax"]
            return out

    class Swapped(Tax):
        def score_pair(self, s_c, s_r, *, beta=0.1):
            return super().score_pair(s_r, s_c, beta=beta)

    for provider in (Short(), Swapped()):
        with pytest.raises(ContractViolation):
            weight("a", "b", provider)


# ------------------------------------------------------------------------------ screener
def world():
    tax = Tax(
        {
            ("django", "flask"): rel("sibling", 0.64, s_c_reuse_level="sector-specific"),
            ("talk", "negotiate"): rel("sibling", 0.81, s_c_reuse_level="cross-sectoral"),
        }
    )
    sub = Sub({("django", "flask"): 0.64, ("talk", "negotiate"): 0.49})
    skills = [
        CandidateSkill("python", True, "python", "sector-specific"),
        CandidateSkill("django", True, "django", "sector-specific"),
        CandidateSkill("talk", True, "talk", "cross-sectoral"),
        CandidateSkill("sql", False, "sql"),
    ]
    reqs = [
        JobRequirement("python"),
        JobRequirement("flask"),
        JobRequirement("sql"),
        JobRequirement("negotiate", "preferred"),
    ]
    return tax, sub, skills, reqs


def test_weighted_max_alignment_and_five_features():
    tax, sub, skills, reqs = world()
    r = score_candidate_job_max_alignment(skills, reqs, make_weight_fn(tax, sub))
    flask, nego = 0.64, math.sqrt(0.81 * 0.49)
    assert math.isclose(r["score"], (1.0 + flask + 0.0 + 0.5 * nego) / 3.5)
    f = dict(zip(PAIR_FEATURE_NAMES, r["pair_features"], strict=True))
    assert math.isclose(
        f["exact_required_coverage"], 1 / 3
    )  # the unverified exact sql earns nothing
    assert math.isclose(f["incremental_atsw_required_coverage"], flask / 3)
    assert math.isclose(f["combined_preferred_coverage"], nego)
    assert math.isclose(f["hard_skill_transfer_share"], flask / (flask + 0.5 * nego))
    assert math.isclose(f["unmet_critical_requirement_rate"], 1 / 3)
    assert r["pair_feature_available"] == [True] * 5 and len(r["pair_features"]) == 5
    by = {x["s_r"]: x for x in r["requirements"]}
    assert (
        by["flask"]["best_match"]["s_c"] == "django"
        and by["flask"]["best_match"]["verbatim_quote"] == "django"
    )
    assert by["sql"]["best_match"] is None and "evidence_not_verified" in by["sql"]["gated_out"]


def test_unknown_inputs_are_not_zero_but_an_empty_skill_list_is():
    fn = make_weight_fn(Tax(), Sub())
    none = score_candidate_job_max_alignment(None, [JobRequirement("a")], fn)
    assert (
        none["score"] is None
        and none["pair_features"] is None
        and none["status"] == "candidate_skills_unavailable"
    )
    assert score_candidate_job_max_alignment([], [], fn)["score"] is None
    empty = score_candidate_job_max_alignment([], [JobRequirement("a")], fn)
    assert empty["score"] == 0.0 and empty["pair_features"][4] == 1.0
    assert empty["pair_feature_available"] == [True, True, False, False, True]


def test_requirements_dedupe_to_the_stronger_importance_and_dicts_are_accepted():
    r = score_candidate_job_max_alignment(
        [{"uri": "a", "evidence_verified": True, "verbatim_quote": "a"}],
        [{"uri": "a", "importance": "preferred"}, {"uri": "a", "importance": "required"}],
        make_weight_fn(Tax(), Sub()),
    )
    assert len(r["requirements"]) == 1 and r["requirements"][0]["rho"] == 1.0 and r["score"] == 1.0
    with pytest.raises(ValueError):
        score_candidate_job_max_alignment(
            [], [{"uri": "a", "importance": "nice"}], make_weight_fn(Tax(), Sub())
        )


def test_sparsified_edges_threshold_top_k_and_direction():
    skills = [f"s{i}" for i in range(9)]
    table = {(f"s{i}", "s0"): rel("child_to_parent", 0.5 + i * 0.05) for i in range(1, 9)}
    table[("s0", "s1")] = rel("parent_to_child", 0.54)
    edges = extract_sparsified_skill_edges(skills + ["s0"], Tax(table), Sub())
    assert all(w >= 0.55 for _, _, w in edges) and all(c != r for c, r, _ in edges)
    into_s0 = [e for e in edges if e[1] == "s0"]
    assert [e[0] for e in into_s0] == ["s8", "s7", "s6", "s5", "s4"]  # top 5 substitutes only
    assert not any(e[1] == "s1" for e in edges)  # 0.54 < tau_edge, and the direction matters


# ----------------------------------------------------------------------------- baselines
def run_fn(fn, s_c="a", s_r="b", verified=True):
    return fn(s_c, s_r, evidence_verified=verified, verbatim_quote="q")


def test_baseline_rules_share_the_evidence_gate():
    tax = Tax(
        {
            ("a", "b"): rel("sibling", 0.4, w_sym_faith=0.33, non_transversal_mask=0),
            ("c", "b"): rel("oov", None),
        }
    )
    methods = A.fixed_methods(
        tax, Sub(), ATSWConfig(), similarity=lambda c, r: 0.8 if c == "a" else 0.74
    )
    for name, fn in methods.items():
        assert run_fn(fn, verified=False).w_atsw == 0.0, name
        assert run_fn(fn, "b", "b").w_atsw == 1.0, name
    assert run_fn(methods["Flat-0.5"]).w_atsw == 0.5 and run_fn(methods["Flat-0.7"]).w_atsw == 0.7
    assert run_fn(methods["Flat-0.5"], "z", "b").w_atsw == 0.0  # distant never earns flat credit
    assert run_fn(methods["Sym-FaITH"]).w_atsw == 0.33 and any(call[2] == 1.0 for call in tax.calls)
    assert (
        run_fn(methods["Sym-Cosine"]).w_atsw == 0.8
        and run_fn(methods["Sym-Cosine"], "c", "b").w_atsw == 0.0
    )
    assert (
        run_fn(methods["Tax-Only"]).w_atsw == 0.0
        and run_fn(methods["Tax-Only"], "c", "b").w_atsw == 0.0
    )
    assert any(call[2] == 0.0 for call in tax.calls)  # Tax-Only asks for beta = 0
    assert "Sym-Cosine" not in A.fixed_methods(tax, Sub(), ATSWConfig())


# ----------------------------------------------------------------------- synthetic corpus
RELS = ["child_to_parent", "sibling", "parent_to_child", "occupation_related"]


def synthetic(n_queries=10, per_query=8, seed=1, theta=(0.9, 0.6, 0.35, 0.1)):
    rng = random.Random(seed)
    table, sub, examples = {}, {}, []
    for q in range(n_queries):
        reqs = tuple(JobRequirement(f"r{q}_{i}") for i in range(3))
        for p in range(per_query):
            skills, credit = [], 0.0
            for i, r in enumerate(reqs):
                kind = rng.choice(["exact", "none", *RELS])
                if kind == "none":
                    continue
                uri = r.uri if kind == "exact" else f"c{q}_{p}_{i}"
                if kind != "exact":
                    table[(uri, r.uri)] = rel(kind, 0.7, w_sym_faith=0.5)
                    sub[(uri, r.uri)] = 0.6
                skills.append(CandidateSkill(uri, True, "quote", "sector-specific"))
                credit += 1.0 if kind == "exact" else theta[RELS.index(kind)]
            label = int(credit / 3 + rng.uniform(-0.08, 0.08) > 0.4)
            examples.append(
                A.PairExample(
                    f"job{q}", f"prof{q}_{p}", label, tuple(skills), reqs, 100 + 10 * p + q
                )
            )
    return examples, Tax(table), Sub(sub)


def test_learned_design_equals_direct_screening_for_any_monotone_theta():
    examples, tax, sub = synthetic()
    exact, x = A.learned_design(examples, tax, ATSWConfig())
    theta = np.array([0.8, 0.55, 0.3, 0.2])
    fn = A._gated_weight_fn(
        lambda c, r: (
            tax.score_pair(c, r)["relation_type"],
            dict(zip(A.RELATION_ORDER, theta, strict=True)).get(
                tax.score_pair(c, r)["relation_type"], 0.0
            ),
        )
    )
    assert np.allclose(exact + x @ theta, A.fixed_scores(examples, fn, ATSWConfig()))


def test_learned_fit_respects_order_and_bounds():
    rng = np.random.default_rng(0)
    x = rng.dirichlet(np.ones(5), size=200)[:, :4]
    y = (x @ np.array([0.1, 0.2, 0.8, 0.95]) > 0.35).astype(float)  # data push AGAINST the order
    theta = A.fit_learned_4dof(np.zeros(200), x, y, 0.001)
    assert np.all(np.diff(theta) <= 1e-9) and theta.min() >= 0.0 and theta.max() <= 1.0
    strong = A.fit_learned_4dof(np.zeros(200), x, y, 100.0)
    assert strong.max() < 0.01  # L2 shrinks the thetas


def test_grouped_folds_never_split_a_query():
    queries = [f"q{i % 12}" for i in range(97)]
    folds = A.grouped_folds(queries, 5, seed=3)
    assert set(folds) == set(queries) and set(folds.values()) == set(range(5))
    assert folds == A.grouped_folds(queries, 5, seed=3)
    with pytest.raises(ValueError):
        A.grouped_folds(["a", "b", "c"], 5, seed=1)
    with pytest.raises(AssertionError):
        A.assert_no_query_leak(["a", "b"], ["b"])


def test_nested_cv_covers_each_query_once_and_cutoffs_ignore_the_test_fold():
    examples, tax, sub = synthetic()
    scores = A.fixed_scores(examples, make_weight_fn(tax, sub), ATSWConfig())
    cv = A.nested_cv(examples, fixed=scores)
    tested = [q for f in cv["folds"] for q in f["test_queries"]]
    assert sorted(tested) == sorted({e.job_id for e in examples}) and len(tested) == len(
        set(tested)
    )
    assert not np.isnan(cv["scores"]).any() and not np.isnan(cv["cutoffs"]).any()
    held = set(cv["folds"][0]["test_queries"])
    flipped = [A.replace(e, label=1 - e.label) if e.job_id in held else e for e in examples]
    cv2 = A.nested_cv(flipped, fixed=scores)
    assert cv2["folds"][0]["cutoff"] == cv["folds"][0]["cutoff"]  # no test labels in selection


def test_learned_nested_cv_predictions_do_not_depend_on_test_labels():
    examples, tax, _ = synthetic()
    design = A.learned_design(examples, tax, ATSWConfig())
    cv = A.nested_cv(examples, design=design)
    held = set(cv["folds"][2]["test_queries"])
    flipped = [A.replace(e, label=1 - e.label) if e.job_id in held else e for e in examples]
    cv2 = A.nested_cv(flipped, design=design)
    mask = np.array([e.job_id in held for e in examples])
    assert (
        np.allclose(cv["scores"][mask], cv2["scores"][mask])
        and cv["folds"][2]["theta"] == cv2["folds"][2]["theta"]
    )


def test_run_ablations_reports_every_method_with_holm_adjusted_comparisons():
    examples, tax, sub = synthetic()
    report = A.run_ablations(examples, tax, sub, similarity=lambda c, r: 0.9, n_permutations=500)
    assert set(report["results"]) == {
        "ATSW",
        "ATSW-noTransversalExclusion",
        "ATSW-noComplementDiscount",
        "Flat-0.5",
        "Flat-0.7",
        "Sym-FaITH",
        "Sym-Cosine",
        "Tax-Only",
        "Learned-4DOF",
    }
    assert report["methods_not_run"] == []
    for name, comp in report["atsw_vs_baselines_ndcg_at_10"].items():
        assert comp["p_value_holm"] >= comp["p_value"] - 1e-12, name
    audit = report["results"]["ATSW"]["resume_length_audit"]
    assert audit["status"] == "ready" and sum(q["pairs"] for q in audit["quartiles"]) == len(
        examples
    )
    json.dumps(report)
    without = A.run_ablations(examples, tax, sub, n_permutations=100)
    assert "Sym-Cosine" not in without["results"] and without["methods_not_run"]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def artifacts(tmp_path, examples, extra_labels=()):
    labels = [
        {
            "job_id": e.job_id,
            "profile_id": e.profile_id,
            "split": "train",
            "employer_label": e.label,
        }
        for e in examples
    ]
    pairs = [
        {
            "job_id": e.job_id,
            "profile_id": e.profile_id,
            "resume_length": e.resume_length,
            "candidate_skills": [vars(s) for s in e.candidate_skills],
            "job_requirements": [vars(r) for r in e.job_requirements],
        }
        for e in examples
    ]
    write_jsonl(tmp_path / "labels.jsonl", labels + list(extra_labels))
    write_jsonl(tmp_path / "pairs.jsonl", pairs)
    return tmp_path / "labels.jsonl", tmp_path / "pairs.jsonl"


def test_unknown_labels_and_sealed_splits_are_excluded_and_counted(tmp_path):
    examples, _, _ = synthetic(n_queries=2, per_query=2)
    extra = [
        {"job_id": "j", "profile_id": "u", "split": "train", "employer_label": None},
        {"job_id": "j", "profile_id": "t", "split": "test", "employer_label": 1},
        {"job_id": "j", "profile_id": "h", "split": "historical", "employer_label": 0},
        {"job_id": "j", "profile_id": "n", "split": "train", "employer_label": 1},
    ]
    loaded, excluded = A.load_examples(*artifacts(tmp_path, examples, extra))
    assert len(loaded) == 4 and excluded == {
        "employer_label_unknown": 1,
        "split:test": 1,
        "split:historical": 1,
        "skills_unavailable": 1,
    }


def test_cli_refuses_without_artifacts_and_runs_with_them(tmp_path, monkeypatch, capsys):
    assert (
        A.main(
            [
                "--labels",
                "nope",
                "--pairs",
                "nope",
                "--taxonomy",
                "m:f",
                "--substitutability",
                "m:f",
                "--out",
                "x",
            ]
        )
        == 2
    )
    assert "NOT RUN" in capsys.readouterr().err
    examples, tax, sub = synthetic()
    labels, pairs = artifacts(tmp_path, examples)
    (tmp_path / "synthetic_providers.py").write_text(
        "import sys\nfrom test_fusion_and_eval import synthetic\n"
        "def taxonomy():\n    return synthetic()[1]\ndef subst():\n    return synthetic()[2]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "test_fusion_and_eval", sys.modules[__name__])
    base = ["--labels", str(labels), "--pairs", str(pairs), "--out", str(tmp_path / "r.json")]
    assert (
        A.main(
            [
                *base,
                "--taxonomy",
                "no_such_module:f",
                "--substitutability",
                "synthetic_providers:subst",
            ]
        )
        == 2
    )
    assert (
        A.main(
            [
                *base,
                "--taxonomy",
                "synthetic_providers:taxonomy",
                "--substitutability",
                "synthetic_providers:subst",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["pairs"] == len(examples) and "Learned-4DOF" in report["results"]


def test_no_personal_paths_in_committed_atsw_code():
    root = Path(A.__file__).parent
    marker = "/" + "Users/"
    assert not [p.name for p in root.rglob("*.py") if marker in p.read_text(encoding="utf-8")]


def test_identical_ids_are_exact_even_when_the_taxonomy_reports_oov():
    """The ESCO provider answers "oov" for any unknown term, including identical ones."""
    tax = Tax({("pytorch", "pytorch"): rel("oov", 0.0)})
    p = weight("pytorch", "pytorch", tax)
    assert p.w_atsw == 1.0 and p.relation_type == "exact"


@pytest.mark.parametrize(
    "level,expected",
    [
        (["cross-sector"], 0.0),
        (("sector-specific",), 1.0),
        (["occupation-specific"], 1.0),
        (["transversal"], 0.0),
        ("cross-sectoral", 0.0),
    ],
)
def test_hard_skill_share_accepts_esco_reuse_level_lists(level, expected):
    tax = Tax({("c", "r"): rel("child_to_parent", 0.8)})
    skills = [CandidateSkill("c", True, "q", level)]
    out = score_candidate_job_max_alignment(
        skills, [JobRequirement("r")], make_weight_fn(tax, Sub())
    )
    assert out["pair_features"][3] == expected and out["pair_feature_available"][3] is True
    unknown = score_candidate_job_max_alignment(
        [CandidateSkill("c", True, "q", [])], [JobRequirement("r")], make_weight_fn(tax, Sub())
    )
    assert unknown["pair_feature_available"][3] is False


@pytest.mark.parametrize("uri", [None, "", 5])
def test_missing_or_non_string_uris_are_rejected(uri):
    fn = make_weight_fn(Tax(), Sub())
    with pytest.raises(ValueError):
        score_candidate_job_max_alignment([], [{"uri": uri, "importance": "required"}], fn)
    with pytest.raises(ValueError):
        score_candidate_job_max_alignment(
            [CandidateSkill(uri, True, "q")], [JobRequirement("a")], fn
        )


def test_a_skill_unknown_to_the_substitutability_index_is_unavailable_not_a_crash():
    assert p.w_atsw == 0.0 and p.s_sub is None
    assert p.gated_out_reason == "substitutability_unavailable"

    class OnlyKnown(Sub):
        def score_pair(self, s_c, s_r, *, eta=0.7):
            raise KeyError("unknown ESCO skill URI")

    p = weight("x", "y", Tax({("x", "y"): rel("oov", 0.0)}), OnlyKnown())
    assert (
        p.w_atsw == 0.0 and p.s_sub is None and p.gated_out_reason == "substitutability_unavailable"
    )
    assert weight("x", "x", Tax(), OnlyKnown()).w_atsw == 1.0  # exact never needs the index
