"""Settings from the environment, shared by the worker and the command-line tools.

SCREENING_ENV      local | test | staging | production (default local)
MONGODB_URI        connection string (default: the local replica set on port 27017)
MONGODB_DATABASE   database name (default careers_portal, as the careers API)
"""
import os

from pymongo import MongoClient

ENVIRONMENTS = {"local", "test", "staging", "production"}


def environment():
    env = os.environ.get("SCREENING_ENV", "local")
    if env not in ENVIRONMENTS:
        raise ValueError(f"SCREENING_ENV must be one of {sorted(ENVIRONMENTS)}, not {env!r}")
    return env


def is_development():
    return environment() in {"local", "test"}


def database(name=None):
    uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/?directConnection=true")
    client = MongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)
    return client[name or os.environ.get("MONGODB_DATABASE", "careers_portal")]
