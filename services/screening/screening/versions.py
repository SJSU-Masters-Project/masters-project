"""Pipeline versions: the records that pin everything that changes outputs, and the first activation.

    python -m screening.versions show
    python -m screening.versions bootstrap <id>       # first activation in an environment (agents-off only)
    python -m screening.versions dev-activate <id>    # local and test stacks only

Records live in `services/screening/versions/<id>.json` and are copied into the `pipeline_versions` collection
when they are activated. Later activations go through the API's activation endpoint.
"""
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from screening.settings import database, environment, is_development

RECORDS = Path(__file__).resolve().parents[1] / "versions"


class VersionError(RuntimeError):
    pass


def load(version_id):
    path = RECORDS / f"{version_id}.json"
    if not path.exists():
        raise VersionError(f"no version record {path.name}")
    record = json.loads(path.read_text())
    if record["version"] != version_id:
        raise VersionError(f"{path.name} names version {record['version']!r}")
    return record


def active(db):
    return db.pipeline_versions.find_one({"active": True})


def _activate(db, record):
    now = datetime.now(UTC)

    def txn(session):
        db.pipeline_versions.update_many({"active": True, "version": {"$ne": record["version"]}},
                                         {"$set": {"active": False, "retired_at": now}}, session=session)
        db.pipeline_versions.update_one(
            {"version": record["version"]},
            {"$set": {**record, "active": True, "activated_at": now, "activation_requested": False}},
            upsert=True, session=session)

    with db.client.start_session() as s:
        s.with_transaction(txn)
    return active(db)


def bootstrap(db, version_id):
    """Mark an agents-off version active where no version is active yet, without re-processing."""
    record = load(version_id)
    if record["agents"]:
        raise VersionError("bootstrap accepts only an agents-off version; others go through the gate")
    current = active(db)
    if current is not None:
        raise VersionError(f"version {current['version']} is already active; use the activation endpoint")
    return _activate(db, record)


def dev_activate(db, version_id):
    """Activate any version, reports or not, on a local or test stack."""
    if not is_development():
        raise VersionError(f"dev-activate is refused in the {environment()} environment")
    return _activate(db, load(version_id))


def main(argv):
    db = database()
    if argv[:1] == ["show"]:
        v = active(db)
        print(json.dumps({"active": v and v["version"], "environment": environment()}))
    elif argv[:1] == ["bootstrap"] and len(argv) == 2:
        print(f"active: {bootstrap(db, argv[1])['version']}")
    elif argv[:1] == ["dev-activate"] and len(argv) == 2:
        print(f"active: {dev_activate(db, argv[1])['version']}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except VersionError as e:
        sys.exit(f"refused: {e}")
