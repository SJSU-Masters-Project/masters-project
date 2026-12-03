"""Synthetic fixtures: no real skills/judgments are evaluated in these tests."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from experiments.atsw.djinni_corpus_stats import (
    PhraseMatcher,
    aliases,
    collect,
    effective_split_exclusions,
    extract_pairs,
    requirement_alternatives,
    split_exclusions,
)
from experiments.atsw.substitutability import SubstitutabilityIndex, build_index, npmi_positive


def matcher():
    return PhraseMatcher(
        {
            "python": "p",
            "java": "j",
            "sql": "s",
            "c++": "cpp",
            "c#": "cs",
            ".net": "net",
            "c": "c",
            "r": "r",
            "mysql": "my",
            "postgresql": "pg",
        }
    )


def pairs(text):
    return extract_pairs(text, matcher().find(text))


def test_disjunction_lists_slashes_and_conjunction_do_not_mix():
    for text in [
        "Python or Java",
        "Python/Java",
        "Python, Java, or SQL",
        "Python (or similar to Java)",
    ]:
        disj, conj = pairs(text)
        assert ("j", "p") in disj and ("j", "p") not in conj
    disj, conj = pairs("Python or unrecognized framework or Java")
    assert ("j", "p") in disj and ("j", "p") not in conj
    disj, conj = pairs("Python and Java with SQL")
    assert not disj and ("j", "p") in conj and ("j", "s") in conj
    disj, conj = pairs("Python or Java. Python and Java.")
    assert ("j", "p") in disj and ("j", "p") not in conj
    disj, conj = pairs("Python (or similar/equivalent)")
    assert not disj and not conj
    assert (
        requirement_alternatives(
            "We offer Python or Java", matcher().find("We offer Python or Java")
        )
        == set()
    )
    for text in ["Requirements: Python or Java", "Experience with Python or Java"]:
        assert ("j", "p") in requirement_alternatives(text, matcher().find(text))


def test_technical_token_boundaries_and_noise():
    m = matcher()
    assert {x[2] for x in m.find("C++ / C# and .NET")} == {"cpp", "cs", "net"}
    assert not m.find("A grade C and the letter R are in the report")
    assert "r" in {x[2] for x in m.find("R programming language")}
    assert {x[2] for x in m.find("MySQL or PostgreSQL")} == {"my", "pg"}
    esco = [
        {"uri": "1", "preferred_label": "SQL", "alt_labels": []},
        {"uri": "2", "preferred_label": "database management", "alt_labels": ["SQL", "the"]},
    ]
    mapped, _ = aliases(esco)
    assert mapped["sql"] == "1" and "the" not in mapped


def test_asymmetry_npmi_and_alternation():
    matrix = sparse.csr_matrix([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    idx = SubstitutabilityIndex(
        ["a", "b", "c"],
        matrix,
        {"a": 10, "b": 10, "c": 10},
        {("a", "b"): (0, 9), ("a", "c"): (4, 0)},
        100,
    )
    ab = idx.score_pair("a", "b")
    ba = idx.score_pair("b", "a")
    assert ab["s_2nd_inc"] == 1 and ba["s_2nd_inc"] == 0.5
    assert ab["comp_conj"] > 0 and ab["s_sub_dist"] < ab["s_2nd_inc"]
    assert idx.score_pair("a", "c")["s_sub"] > 0
    assert npmi_positive(0, 10, 10, 100) == 0
    assert npmi_positive(1, 100, 100, 100) == 0
    with pytest.raises(ValueError):
        npmi_positive(11, 10, 20, 100)
    with pytest.raises(ValueError):
        idx.score_pair("a", "b", eta=2)


def test_role_blocks_and_serialization_roundtrip(tmp_path):
    skills = [
        {"uri": "a", "essential_for_occupations": ["o1"], "optional_for_occupations": []},
        {"uri": "b", "essential_for_occupations": [], "optional_for_occupations": ["o1"]},
    ]
    occ = [{"uri": "o1", "essential_skills": ["a"], "optional_skills": ["b"]}]
    stats = {
        "n_jobs": 10,
        "counts_by_uri": {"a": 3, "b": 3},
        "role_counts": [["a", "r1", 2], ["b", "r1", 2]],
        "pairs": [["a", "b", 1, 1]],
    }
    idx = build_index(skills, occ, stats)
    assert idx.matrix.shape == (2, 2)
    idx.save(tmp_path)
    loaded = SubstitutabilityIndex.load(tmp_path)
    assert loaded.score_pair("a", "b") == idx.score_pair("a", "b")
    ablated = SubstitutabilityIndex.load(tmp_path, min_or=1)
    assert ablated.min_or == 1
    assert ablated.score_pair("a", "b")["s_sub"] != loaded.score_pair("a", "b")["s_sub"]
    assert loaded.top_substitutes("a", min_score=0) == idx.top_substitutes("a", min_score=0)
    assert json.loads((tmp_path / "djinni_skill_counts.json").read_text()) == {"a": 3, "b": 3}


def test_sealed_test_and_historical_excluded_from_job_only_stats(tmp_path):
    manifest = tmp_path / "split.csv"
    manifest.write_text(
        "side,entity_id,split\njob,j1,train\njob,j2,test\njob,j3,historical\nprofile,p1,test\n"
    )
    excluded, known = split_exclusions(manifest)
    assert excluded == {"j2", "j3"} and known == {"j1", "j2", "j3"}
    jobs = tmp_path / "jobs.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "j1",
                    "Position": "Developer",
                    "Long Description": "Requirements: Python or Java",
                    "Primary Keyword": "Engineering",
                },
                {
                    "id": "j2",
                    "Position": "Developer",
                    "Long Description": "Python and Java",
                    "Primary Keyword": "Engineering",
                },
                {
                    "id": "j3",
                    "Position": "Developer",
                    "Long Description": "Python and Java",
                    "Primary Keyword": "Engineering",
                },
            ]
        ),
        jobs,
    )
    result = collect(jobs, matcher(), excluded, known_ids=known)
    assert result["n_jobs"] == 1 and result["skipped"]["excluded"] == 2
    assert result["pairs"] == [["j", "p", 1, 0]]
    with pytest.raises(ValueError, match="missing from the pinned job corpus"):
        collect(jobs, matcher(), excluded, known_ids=known | {"extra"})
    train_only = collect(jobs, matcher(), set(), allowed={"j1"}, known_ids=known)
    assert train_only["n_jobs"] == 1 and train_only["skipped"]["not_allowed"] == 2
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("side,entity_id,split\njob,j1,train\njob,j1,test\n")
    with pytest.raises(ValueError):
        split_exclusions(invalid)
    alternate = tmp_path / "alternate.csv"
    alternate.write_text("side,entity_id,split\njob,j1,train\njob,j2,train\njob,j3,train\n")
    guarded, _ = effective_split_exclusions(alternate, manifest)
    assert guarded == {"j2", "j3"}


def test_mlm_roundtrip_requires_provider_and_zero_scores_are_returned(tmp_path):
    def provider(_a, _b):
        return 0.8

    idx = SubstitutabilityIndex(
        ["a", "b", "c"],
        sparse.csr_matrix([[1, 0], [0, 1], [0, 0]]),
        {},
        {},
        0,
        mlm_provider=provider,
        mlm_weight=0.25,
    )
    idx.save(tmp_path)
    with pytest.raises(ValueError):
        SubstitutabilityIndex.load(tmp_path)
    restored = SubstitutabilityIndex.load(tmp_path, mlm_provider=provider)
    assert restored.score_pair("a", "b")["s_sub"] == pytest.approx(0.2)
    assert len(restored.top_substitutes("a", k=2, min_score=0)) == 2
    zero = SubstitutabilityIndex(["a", "b"], sparse.csr_matrix([[1, 0], [0, 1]]), {}, {}, 0)
    assert zero.top_substitutes("a", k=1, min_score=0) == [("b", 0.0)]


def test_corrupted_saved_index_is_rejected(tmp_path):
    idx = SubstitutabilityIndex(["a"], sparse.csr_matrix([[1.0]]), {"a": 1}, {}, 1)
    idx.save(tmp_path)
    with (tmp_path / "pair_counts.npz").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        SubstitutabilityIndex.load(tmp_path)


def test_nan_laplace_parameter_is_rejected():
    with pytest.raises(ValueError):
        SubstitutabilityIndex(["a"], sparse.csr_matrix([[1.0]]), {}, {}, 0, lambda_0=float("nan"))
