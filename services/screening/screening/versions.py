"""Pipeline versions: the records that pin everything that changes outputs, and the first activation.

    python -m screening.versions show
    python -m screening.versions bootstrap <id>       # first activation in an environment (agents-off only)
    python -m screening.versions dev-activate <id>    # local and test stacks only
    python -m screening.versions register <id>        # copy a record into the database, not active
    python -m screening.versions check-deploy <id>    # exit 0 only if <id> is active or has activation requested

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


def prompt_pins():
    """SHA-256 of every prompt and schema the agents send, as a version pins them."""
    import hashlib

    from screening.handlers import P_SCHEMA, P_SYSTEM
    from screening.mechanisms import T_SYSTEM, U_SYSTEM

    def h(s):
        return hashlib.sha256(s.encode()).hexdigest()
    return {"u_system": h(U_SYSTEM), "t_system": h(T_SYSTEM), "profile_system": h(P_SYSTEM),
            "profile_schema": h(json.dumps(P_SCHEMA, sort_keys=True))}


def check_prompts(record):
    """A version with its agents on runs only with the prompts it pins."""
    if record.get("agents") and record.get("prompts") != prompt_pins():
        raise VersionError(f"version {record['version']}: the code's prompts differ from the version's pins")


def register(db, version_id):
    """Write a version record (with its reports) to the database without activating it."""
    record = load(version_id)
    db.pipeline_versions.update_one({"version": version_id}, {"$set": record,
                                                              "$setOnInsert": {"active": False}}, upsert=True)
    return db.pipeline_versions.find_one({"version": version_id})


def check_deploy(db, version_id):
    """A deploy goes ahead only for the active version or one whose activation has been requested."""
    v = db.pipeline_versions.find_one({"version": version_id}, {"active": 1, "activation_requested": 1})
    if v is None or not (v.get("active") or v.get("activation_requested")):
        raise VersionError(f"version {version_id} is neither active nor requested for activation")


def activate_on_start(db, version_id):
    """Design 7.5 step 3: a worker starting at a version whose activation was requested makes it active, retires
    the old version and enqueues `version.reprocess`, in one transaction. Returns the active version id."""
    from screening import queue as q

    def txn(session):
        v = db.pipeline_versions.find_one({"version": version_id}, session=session)
        if v is None or not v.get("activation_requested"):
            return q.active_version(db, session)
        now = datetime.now(UTC)
        db.pipeline_versions.update_many({"active": True, "version": {"$ne": version_id}},
                                         {"$set": {"active": False, "retired_at": now}}, session=session)
        db.pipeline_versions.update_one({"version": version_id}, {
            "$set": {"active": True, "activated_at": now, "activation_requested": False},
            "$unset": {"reprocessed_at": ""}}, session=session)
        dead = db.tasks.find_one({"kind": "version.reprocess", "key": version_id, "status": "dead"}, {"_id": 1},
                                 session=session)
        if dead:
            q.revive(db, dead["_id"], session=session)
        q.enqueue(db, "version.reprocess", version_id, session=session, priority=1)
        return version_id

    with db.client.start_session() as s:
        return s.with_transaction(txn)


def main(argv):
    db = database()
    if argv[:1] == ["show"]:
        v = active(db)
        print(json.dumps({"active": v and v["version"], "environment": environment()}))
    elif argv[:1] == ["bootstrap"] and len(argv) == 2:
        print(f"active: {bootstrap(db, argv[1])['version']}")
    elif argv[:1] == ["dev-activate"] and len(argv) == 2:
        print(f"active: {dev_activate(db, argv[1])['version']}")
    elif argv[:1] == ["register"] and len(argv) == 2:
        print(f"registered: {register(db, argv[1])['version']}")
    elif argv[:1] == ["check-deploy"] and len(argv) == 2:
        check_deploy(db, argv[1])
        print(f"deploy of {argv[1]} may go ahead")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except VersionError as e:
        sys.exit(f"refused: {e}")
