"""Settings from the environment, shared by the worker and the command-line tools.

SCREENING_ENV      local | test | staging | production (default local)
MONGODB_URI        connection string (default: the local replica set on port 27017)
MONGODB_DATABASE   database name (default career_portal, as the careers API)
KNOWLEDGE_URI      connection string of the knowledge cluster (default: MONGODB_URI)
KNOWLEDGE_DATABASE knowledge database name (default knowledge)

Any secret setting may instead name an SSM SecureString parameter: `<NAME>_PARAMETER`, read once at start.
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


LOCAL_URI = "mongodb://localhost:27017/?directConnection=true"


def secret(name, default=None):
    """The setting from the environment, or from the SSM parameter named by `<name>_PARAMETER`. Never logged."""
    if os.environ.get(name):
        return os.environ[name]
    parameter = os.environ.get(f"{name}_PARAMETER")
    if parameter:
        import boto3
        return boto3.client("ssm").get_parameter(Name=parameter, WithDecryption=True)["Parameter"]["Value"]
    return default


def database(name=None):
    client = MongoClient(secret("MONGODB_URI", LOCAL_URI), serverSelectionTimeoutMS=3000, tz_aware=True)
    return client[name or os.environ.get("MONGODB_DATABASE", "career_portal")]


def knowledge_database():
    uri = secret("KNOWLEDGE_URI") or secret("MONGODB_URI", LOCAL_URI)
    client = MongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)
    return client[os.environ.get("KNOWLEDGE_DATABASE", "knowledge")]
