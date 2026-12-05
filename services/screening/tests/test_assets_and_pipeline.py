import pytest

from screening import assets
from screening.pipeline import check_nesting, evidence_sets, query_words


def test_esco_hash_mismatch_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "esco_path", lambda name: tmp_path / f"{name}.jsonl")
    for name in assets.ESCO_SHA256:
        (tmp_path / f"{name}.jsonl").write_text("{}\n")
    with pytest.raises(assets.AssetError, match="SHA-256"):
        assets.check_esco()


def test_missing_esco_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "esco_path", lambda name: tmp_path / f"{name}.jsonl")
    with pytest.raises(assets.AssetError, match="missing"):
        assets.check_esco()


def test_query_words_drop_stop_words_and_cap_at_six():
    assert query_words("Working with the Node.js and React frameworks for web apps quickly") == [
        "node", "js", "react", "frameworks", "web", "apps"]


def test_evidence_sets_nest():
    sets = evidence_sets({"a": 1.0}, {"b"}, ["c"], ["d"], 0.5)
    assert sets["BTU"] == {"a": 1.0, "b": 1.0, "c": 0.5, "d": 0.5}
    assert check_nesting(sets)
