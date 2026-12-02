"""Requirement sections and the score's monotonicity under added evidence."""
import random

from screening.extract import Span
from screening.score import add_evidence, requirements, score, sections

POSTING = """We build payment APIs.
Requirements:
- 3+ years of Python
- PostgreSQL
Will be a plus:
- Kubernetes
We offer:
- English lessons
"""


def test_sections_and_weights():
    kinds = [k for _, k in sections(POSTING)]
    assert kinds == ["required", "required", "optional", "excluded"]
    def at(word, uri):
        i = POSTING.index(word)
        return Span(i, i + len(word), word, "knowledge"), uri
    reqs = requirements(POSTING, [at("Python", "py"), at("PostgreSQL", "pg"), at("Kubernetes", "k8s"),
                                  at("English", "en"), at("payment", "pay")])
    assert reqs == {"pay": 1.0, "py": 1.0, "pg": 1.0, "k8s": 0.5}


def test_sections_and_weights_with_windows_line_ends():
    crlf = POSTING.replace("\n", "\r\n")
    assert [k for _, k in sections(crlf)] == ["required", "required", "optional", "excluded"]
    def at(word, uri):
        i = crlf.index(word)
        return Span(i, i + len(word), word, "knowledge"), uri
    reqs = requirements(crlf, [at("Python", "py"), at("Kubernetes", "k8s"), at("English", "en")])
    assert reqs == {"py": 1.0, "k8s": 0.5}


def test_skill_keeps_highest_weight():
    text = "Nice to have:\nDocker\nRequirements:\nDocker\n"
    a, b = text.index("Docker"), text.rindex("Docker")
    reqs = requirements(text, [(Span(a, a + 6, "Docker", "knowledge"), "d"), (Span(b, b + 6, "Docker", "knowledge"), "d")])
    assert reqs == {"d": 1.0}


def test_score_never_decreases_when_evidence_is_added():
    rng = random.Random(0)
    uris = [f"s{i}" for i in range(12)]
    for _ in range(3000):
        reqs = {u: rng.choice([1.0, 0.5]) for u in rng.sample(uris, rng.randint(1, 8))}
        omega = rng.choice([0.25, 0.5, 0.75])
        ev = {}
        for u in rng.sample(uris, rng.randint(0, 6)):
            add_evidence(ev, u, rng.choice([1.0, omega]))
        before = score(reqs, ev)
        for u in rng.sample(uris, rng.randint(1, 4)):
            add_evidence(ev, u, rng.choice([1.0, omega]))
        assert score(reqs, ev) >= before - 1e-12


def test_no_requirements_gives_no_score():
    assert score({}, {"a": 1.0}) is None


def test_heading_forms():
    from screening.score import sections
    forms = {"Nice to have:": "optional", "**Nice to have:**": "optional", "**Nice to have**:": "optional",
             "**Nice to have: **": "optional", "**We offer**": "excluded", "### **What we offer**": "excluded",
             "## Nice to have": "optional", "# About us:": "excluded", "Requirements:": "required",
             "\u2714\ufe0f **Nice to have:**": "optional", "\u2705 **We offer:**": "excluded",
             "Nice to have:\xa0": "optional", "\u2705 We offer:": "excluded",
             "**Responsibilities:": "required", "*We offer:*": "excluded", "- **Nice to have:**": "optional",
             "About\u202fus:": "excluded"}
    for head, kind in forms.items():
        for end in ("\n", "\r\n"):
            text = "Intro" + end + head + end + "Docker" + end
            secs = sections(text)
            assert secs[-1] == (text.index(head), kind), (head, end, secs)
    for line in ("We are a team", "Senior Python Developer", "#remote #frontend", "**Python** and Go", "", "  ",
                 "\u2022 **We offer**", "\u23f0 **Flexible schedule**", "Experience with: Python and Go"):
        assert sections("x\n" + line + "\ny\n") == [(0, "required")], line
