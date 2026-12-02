import os
import uuid

import pytest
from pymongo.errors import PyMongoError

from screening.settings import database


@pytest.fixture
def db():
    """A fresh database on the local replica set, dropped afterwards; skipped when none is running."""
    d = database(f"screening_test_{uuid.uuid4().hex[:8]}")
    try:
        d.client.admin.command("ping")
    except PyMongoError:
        pytest.skip("no MongoDB replica set reachable at MONGODB_URI")
    yield d
    d.client.drop_database(d.name)


@pytest.fixture(autouse=True)
def test_environment(monkeypatch):
    monkeypatch.setenv("SCREENING_ENV", os.environ.get("SCREENING_TEST_ENV", "test"))
