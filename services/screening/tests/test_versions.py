import pytest

from screening import versions


def test_bootstrap_activates_the_agents_off_twin_on_an_empty_database(db):
    v = versions.bootstrap(db, "v1-off")
    assert v["version"] == "v1-off" and v["active"] and versions.active(db)["version"] == "v1-off"


def test_bootstrap_refuses_when_a_version_is_already_active(db):
    versions.bootstrap(db, "v1-off")
    with pytest.raises(versions.VersionError, match="already active"):
        versions.bootstrap(db, "v1-off")


def test_bootstrap_refuses_an_agents_on_version(db):
    with pytest.raises(versions.VersionError, match="agents-off"):
        versions.bootstrap(db, "v1")
    assert versions.active(db) is None


def test_dev_activate_refuses_outside_local_and_test(db, monkeypatch):
    monkeypatch.setenv("SCREENING_ENV", "staging")
    with pytest.raises(versions.VersionError, match="staging"):
        versions.dev_activate(db, "v1")


def test_dev_activate_switches_the_active_version(db):
    versions.bootstrap(db, "v1-off")
    versions.dev_activate(db, "v1")
    assert versions.active(db)["version"] == "v1"
    assert db.pipeline_versions.count_documents({"active": True}) == 1
