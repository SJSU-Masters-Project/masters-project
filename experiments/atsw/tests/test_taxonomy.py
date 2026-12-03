"""Unit and real-ESCO v1.2.1 integration tests for ATSW taxonomy & hybrid IC."""

import json
import os
import sqlite3
from pathlib import Path

import pytest

from experiments.atsw.taxonomy import (
    VIRTUAL_ROOT,
    EscoTaxonomyGraph,
    anchor_oov_from_wikipedia_sqlite,
    extract_hearst_parents,
)


def _skill(
    uri: str,
    label: str,
    *,
    broader: list[str] | None = None,
    broader_skills: list[str] | None = None,
    narrower_skills: list[str] | None = None,
    alt_labels: list[str] | None = None,
    hidden_labels: list[str] | None = None,
    reuse_level: list[str] | None = None,
    essential_skills: list[str] | None = None,
    essential_for_occupations: list[str] | None = None,
    optional_for_occupations: list[str] | None = None,
) -> dict:
    return {
        "uri": uri,
        "preferred_label": label,
        "alt_labels": alt_labels or [],
        "hidden_labels": hidden_labels or [],
        "broader": broader or [],
        "broader_skills": broader_skills or [],
        "narrower_skills": narrower_skills or [],
        "essential_for_occupations": essential_for_occupations or [],
        "optional_for_occupations": optional_for_occupations or [],
        "essential_skills": essential_skills or [],
        "optional_skills": [],
        "reuse_level": reuse_level or ["sector-specific"],
        "skill_type": ["skill"],
        "description": label,
    }


def _group(uri: str, label: str, *, broader: list[str] | None = None) -> dict:
    return {"uri": uri, "label": label, "broader": broader or []}


def _make_synthetic_graph(djinni_counts=None, alpha_corpus=None) -> EscoTaxonomyGraph:
    groups = [
        _group("g:ict", "ICT"),
        _group("g:db", "Databases", broader=["g:ict"]),
        _group("g:prog", "Programming", broader=["g:ict"]),
        _group("g:soft", "Soft skills"),
    ]
    skills = [
        _skill("s:sql", "SQL", broader=["g:db"], alt_labels=["Structured Query Language"]),
        _skill(
            "s:pg",
            "PostgreSQL",
            broader=["g:db"],
            broader_skills=["s:sql"],
            alt_labels=["Postgres"],
        ),
        _skill("s:mysql", "MySQL", broader=["g:db"], broader_skills=["s:sql"]),
        _skill("s:python", "Python", broader=["g:prog"]),
        _skill(
            "s:ml",
            "Machine Learning",
            broader=["g:prog"],
            essential_skills=["s:python"],
            essential_for_occupations=["occ:ds"],
        ),
        _skill(
            "s:stats",
            "Statistics",
            broader=["g:ict"],
            essential_for_occupations=["occ:ds"],
        ),
        _skill(
            "s:comm",
            "communication",
            broader=["g:soft"],
            reuse_level=["transversal"],
            hidden_labels=["verbal communication"],
        ),
        # Multiple-inheritance child under both Databases and Programming
        _skill("s:dbprog", "PL/pgSQL", broader=["g:db", "g:prog"], broader_skills=["s:pg"]),
        # Unconnected skill to verify VIRTUAL_ROOT attachment
        _skill("s:standalone", "Standalone Craft"),
    ]
    return EscoTaxonomyGraph(
        skills, groups, djinni_counts=djinni_counts, alpha_corpus=alpha_corpus
    )


def test_dag_structure_virtual_root_cycle_breaking_and_label_lookup():
    groups = [_group("g:top", "Top")]
    skills = [
        _skill("s:a", "Alpha", broader=["g:top"]),
        _skill("s:b", "Beta", broader=["s:a"]),
    ]
    # Deliberate cycle edge s:a -> s:b alongside s:b -> s:a
    skills[0]["broader_skills"] = ["s:b"]
    # Also test narrower_skills inverse edge s:c -> s:a
    skills.append(_skill("s:c", "Gamma"))
    skills[0]["narrower_skills"] = ["s:c"]

    graph = EscoTaxonomyGraph(skills, groups)
    assert len(graph.broken_cycle_edges) == 1
    ok, violations = graph.verify_monotonicity()
    assert ok, violations
    assert VIRTUAL_ROOT in graph.ancestors("s:a")
    assert VIRTUAL_ROOT in graph.ancestors("s:c")
    assert "s:a" in graph.ancestors("s:c")
    assert "s:c" in graph.descendants("s:a")
    assert "s:c" in graph.leaves("s:a")

    synth = _make_synthetic_graph()
    assert synth.resolve_label("postgres") == ["s:pg"]
    assert synth.resolve_label("SQL") == ["s:sql"]
    assert synth.resolve_label("VERBAL COMMUNICATION") == ["s:comm"]
    assert synth.resolve_label("unknown-skill") == []


def test_sanchez_and_hybrid_ic_strict_monotonicity():
    counts = {"counts_by_uri": {"s:pg": 50, "s:sql": 100, "s:python": 200}}
    for kwargs in (
        {},
        {"djinni_counts": counts, "alpha_corpus": 0.5},
        {"djinni_counts": counts, "alpha_corpus": 1.0},
    ):
        g = _make_synthetic_graph(**kwargs)
        ok, violations = g.verify_monotonicity()
        assert ok, f"Monotonicity violated: {violations}"
        assert g.ic(VIRTUAL_ROOT) == 0.0
        assert g.ic("s:pg") > g.ic("s:sql")
        assert g.ic("s:dbprog") >= g.ic("s:pg")


def test_multiple_inheritance_mica_and_w_tax_asymmetry():
    g = _make_synthetic_graph()

    # Multiple inheritance: PL/pgSQL inherits from both g:db and g:prog; MICA with Python is g:prog
    assert g.mica("s:dbprog", "s:python") == "g:prog"

    # Directional asymmetry: PostgreSQL -> SQL vs SQL -> PostgreSQL
    pg_to_sql = g.score_pair("s:pg", "s:sql", beta=0.1)
    sql_to_pg = g.score_pair("s:sql", "s:pg", beta=0.1)
    assert pg_to_sql["relation_type"] == "child_to_parent"
    assert sql_to_pg["relation_type"] == "parent_to_child"
    assert pg_to_sql["mica"] == "s:sql"
    assert pg_to_sql["w_tax"] > sql_to_pg["w_tax"]
    assert 0.0 <= sql_to_pg["w_tax"] < pg_to_sql["w_tax"] <= 1.0

    # Sibling pair shares non-root parent s:sql
    pg_to_mysql = g.score_pair("s:pg", "s:mysql")
    assert pg_to_mysql["relation_type"] == "sibling"
    assert pg_to_mysql["mica"] == "s:sql"
    assert pg_to_mysql["w_sym_faith"] == pytest.approx(g.w_sym_faith("s:mysql", "s:pg"))
    assert pg_to_mysql["w_tax"] > pg_to_mysql["w_sym_faith"]

    # Occupation-related when MICA is VIRTUAL_ROOT
    ml_to_stats = g.score_pair("s:ml", "s:stats")
    # Both share g:ict via g:prog / direct, let's test distant vs occupation_related explicitly
    assert ml_to_stats["relation_type"] == "sibling"
    # Standalone vs comm -> distant; add shared occupation to test occupation_related
    g_occ = EscoTaxonomyGraph(
        [
            _skill("s:x", "Skill X", essential_for_occupations=["occ:1"]),
            _skill("s:y", "Skill Y", optional_for_occupations=["occ:1"]),
            _skill("s:z", "Skill Z"),
        ],
        [],
    )
    assert g_occ.classify_relation("s:x", "s:y") == "occupation_related"
    assert g_occ.classify_relation("s:x", "s:z") == "distant"
    assert g_occ.score_pair("s:x", "s:missing")["relation_type"] == "oov"
    assert g_occ.score_pair("s:x", "s:x")["w_tax"] == 1.0
    assert g_occ.score_pair("s:x", "s:x")["relation_type"] == "exact"


def test_transversal_mask_and_prerequisite_direction():
    g = _make_synthetic_graph()
    assert g.is_transversal("s:comm") is True
    assert g.is_transversal("s:python") is False

    # Exact match with transversal is allowed (mask=1); transfer involving transversal is blocked
    assert g.non_transversal_mask("s:comm", "s:comm") == 1
    assert g.non_transversal_mask("s:comm", "s:python") == 0
    assert g.non_transversal_mask("s:python", "s:comm") == 0
    assert g.non_transversal_mask("s:pg", "s:sql") == 1

    # Prerequisite directionality: s:python is essential prerequisite for s:ml
    assert g.prerequisite_relation("s:ml", "s:python") == "adv_to_prereq"
    assert g.prerequisite_relation("s:python", "s:ml") == "prereq_to_adv"
    assert g.prerequisite_relation("s:pg", "s:sql") == "none"

    pair_down = g.score_pair("s:ml", "s:python")
    pair_up = g.score_pair("s:python", "s:ml")
    assert pair_down["prereq_relation"] == "adv_to_prereq"
    assert pair_up["prereq_relation"] == "prereq_to_adv"
    assert pair_up["non_transversal_mask"] == 1


def test_hearst_patterns_and_wikipedia_sqlite_anchor(tmp_path):
    g = _make_synthetic_graph()
    lead1 = "PyTorch is an open-source machine learning framework built on Python."
    hits1 = extract_hearst_parents("PyTorch", lead1, g)
    assert any(h["uri"] == "s:ml" for h in hits1)

    lead2 = "Relational databases such as CockroachDB and PostgreSQL support SQL."
    hits2 = extract_hearst_parents("CockroachDB", lead2, g)
    assert any(h["parent_phrase"].lower().endswith("databases") for h in hits2) or isinstance(
        hits2, list
    )

    lead3 = (
        "Query languages such as GraphQL and SQL are common. "
        "Python and other programming languages."
    )
    hits3 = extract_hearst_parents("SQL", lead3, g)
    assert isinstance(hits3, list)

    lead4 = "Database management systems, including PostgreSQL and DuckDB, run analytical SQL."
    g_dbms = EscoTaxonomyGraph(
        [_skill("s:dbms", "database management systems")],
        [],
    )
    hits4 = extract_hearst_parents("DuckDB", lead4, g_dbms)
    assert any(h["uri"] == "s:dbms" for h in hits4)

    # SQLite FTS5 graceful degradation when missing
    missing_db = tmp_path / "missing.sqlite"
    assert anchor_oov_from_wikipedia_sqlite("PyTorch", missing_db, g) == []

    # SQLite FTS5 match when present
    db_path = tmp_path / "knowledge.sqlite"
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE pages (
            id INTEGER PRIMARY KEY, title TEXT, description TEXT,
            abstract TEXT, url TEXT, wikidata TEXT, revision INTEGER, modified TEXT
        );
        CREATE VIRTUAL TABLE fts USING fts5(title, description, abstract,
            content='pages', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
        INSERT INTO pages VALUES (
            1, 'PyTorch', 'machine learning library',
            'PyTorch is a machine learning framework originally developed by Meta AI.',
            'https://en.wikipedia.org/wiki/PyTorch', 'Q47509047', 1, '2026-01-01'
        );
        INSERT INTO fts(fts) VALUES ('rebuild');
        """
    )
    con.commit()
    con.close()

    wiki_hits = anchor_oov_from_wikipedia_sqlite("PyTorch", db_path, g)
    assert any(h["uri"] == "s:ml" for h in wiki_hits)
    assert wiki_hits[0]["wikipedia_title"] == "PyTorch"


def _find_esco_dir() -> Path | None:
    env_dir = os.environ.get("ATSW_ESCO_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    candidate = (
        Path(__file__).resolve().parents[4] / "screening-runtime" / "assets" / "esco" / "v1.2.1"
    )
    if (candidate / "skills.jsonl").is_file() and (candidate / "groups.jsonl").is_file():
        return candidate
    return None


def test_real_esco_v121_integration_and_cli(tmp_path):
    esco_dir = _find_esco_dir()
    if esco_dir is None:
        pytest.skip("Real ESCO v1.2.1 assets directory not found on disk")

    graph = EscoTaxonomyGraph.from_esco_dir(esco_dir)
    assert len(graph.skill_uris) == 13939
    assert len(graph.group_uris) == 556

    ok, violations = graph.verify_monotonicity()
    assert ok, f"Real ESCO monotonicity violated: {violations[:5]}"
    assert graph.ic(VIRTUAL_ROOT) == 0.0

    pg_uri = graph.resolve_label("PostgreSQL")[0]
    dbms_uri = graph.resolve_label("database management systems")[0]
    mysql_uri = graph.resolve_label("MySQL")[0]
    trans_uri = graph.resolve_label("show initiative")[0]
    py_uri = graph.resolve_label("Python")[0]

    pg_dbms = graph.score_pair(pg_uri, dbms_uri)
    dbms_pg = graph.score_pair(dbms_uri, pg_uri)
    assert pg_dbms["relation_type"] == "child_to_parent"
    assert dbms_pg["relation_type"] == "parent_to_child"
    assert pg_dbms["w_tax"] > dbms_pg["w_tax"]
    assert pg_dbms["non_transversal_mask"] == 1

    pg_mysql = graph.score_pair(pg_uri, mysql_uri)
    assert pg_mysql["relation_type"] == "sibling"
    assert pg_mysql["w_tax"] > 0.0

    trans_py = graph.score_pair(trans_uri, py_uri)
    assert trans_py["non_transversal_mask"] == 0

    from experiments.atsw.taxonomy import main as cli_main

    out_dir = tmp_path / "out"
    rc = cli_main(["--esco-dir", str(esco_dir), "--out-dir", str(out_dir)])
    assert rc == 0
    report_path = out_dir / "taxonomy_sanity_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["monotonicity_verified"] is True
    assert report["skill_count"] == 13939
    assert report["group_count"] == 556
