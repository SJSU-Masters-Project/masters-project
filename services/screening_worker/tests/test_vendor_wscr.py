"""Unit tests verifying producer wscr logic fidelity (headings, ESCO graph, quotes, FTS5)."""

import sqlite3

from services.screening_worker.vendor_wscr import (
    EscoGraph,
    Span,
    cheap_alias_lookup,
    check_knowledge_db,
    find_quote,
    heading_text,
    requirements_with_mentions,
    search_knowledge,
)


def test_section_headings_and_requirement_weights():
    assert heading_text("✅ **We offer:**") == "We offer"
    assert heading_text("Nice to have:") == "Nice to have"
    assert heading_text("- bold list item") is None

    text = (
        "Requirements:\n"
        "Python and SQL.\n"
        "Nice to have:\n"
        "Docker.\n"
        "✅ **We offer:**\n"
        "Gym membership and Rust snacks.\n"
    )
    py_s = text.index("Python")
    sql_s = text.index("SQL")
    doc_s = text.index("Docker")
    rust_s = text.index("Rust")
    linked = [
        (Span(py_s, py_s + 6, "Python", "skill"), "esco:py"),
        (Span(sql_s, sql_s + 3, "SQL", "skill"), "esco:sql"),
        (Span(doc_s, doc_s + 6, "Docker", "skill"), "esco:docker"),
        (Span(rust_s, rust_s + 4, "Rust", "skill"), "esco:rust"),
    ]
    weights, mentions = requirements_with_mentions(text, linked, optional_weight=0.5)
    assert weights == {"esco:py": 1.0, "esco:sql": 1.0, "esco:docker": 0.5}
    assert "esco:rust" not in weights
    assert len(mentions["esco:py"]) == 1


def test_esco_graph_reuse_level_licensing_and_cheap_alias():
    skills = [
        {
            "uri": "s:sql",
            "preferred_label": "SQL",
            "alt_labels": ["Structured Query Language"],
            "hidden_labels": [],
            "description": "Query language",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:db"],
            "broader_skills": [],
            "narrower_skills": ["s:postgres"],
            "essential_skills": [],
            "optional_skills": [],
        },
        {
            "uri": "s:postgres",
            "preferred_label": "PostgreSQL",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Relational DB",
            "reuse_level": ["occupation-specific"],
            "broader": ["g:db"],
            "broader_skills": ["s:sql"],
            "narrower_skills": [],
            "essential_skills": [],
            "optional_skills": [],
        },
        {
            "uri": "s:comm",
            "preferred_label": "Communication",
            "alt_labels": [],
            "hidden_labels": [],
            "description": "Transversal skill",
            "reuse_level": ["transversal"],
            "broader": ["g:soft"],
            "broader_skills": [],
            "narrower_skills": [],
            "essential_skills": [],
            "optional_skills": [],
        },
    ]
    graph = EscoGraph(skills, [], [])
    assert graph.licence("s:sql", "s:postgres") == "child"
    assert graph.licence("s:sql", "s:comm") is None
    assert graph.licence("s:comm", "s:postgres") == "any"
    assert cheap_alias_lookup("SQL", graph.alias) == ("s:sql", "alias")
    assert cheap_alias_lookup("PostgreSQL 16", graph.alias) == ("s:postgres", "version")


def test_find_quote_allows_whitespace_runs_and_fts5_knowledge(tmp_path):
    text = "Built   distributed\nPython services at scale."
    span = find_quote(text, "Built distributed Python")
    assert span is not None
    assert text[span[0] : span[1]] == "Built   distributed\nPython"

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
            1, 'SQLite', 'Database engine',
            'SQLite is a C library providing a SQL database.',
            'https://en.wikipedia.org/wiki/SQLite', 'Q315476', 12345, '2026-05-01'
        );
        INSERT INTO pages SELECT
            2, title, description, abstract, url, wikidata, revision, modified
            FROM pages WHERE id = 1;
        INSERT INTO fts(fts) VALUES ('rebuild');
        """
    )
    con.commit()
    con.close()

    ok, reason = check_knowledge_db(db_path)
    assert ok is True and reason is None
    hits = search_knowledge("SQLite", db_path, k=1)
    assert [hit["id"] for hit in hits] == [1]
    assert hits[0]["title"] == "SQLite"
    assert [hit["id"] for hit in search_knowledge("SQLite nonexistent", db_path, k=2)] == [1, 2]
