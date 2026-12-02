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


def test_the_prompt_pins_match_the_code_and_a_change_is_refused(monkeypatch):
    from screening import mechanisms
    for vid in ("v1", "v1-dev"):
        versions.check_prompts(versions.load(vid))
    monkeypatch.setattr(mechanisms, "T_SYSTEM", mechanisms.T_SYSTEM + " ")
    with pytest.raises(versions.VersionError, match="prompts"):
        versions.check_prompts(versions.load("v1"))
