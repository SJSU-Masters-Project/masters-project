"""Database users from `db_privileges.json`: one custom role per user with exactly the listed actions per
collection, and the check that each user's reported privileges equal its entry.

    python -m screening.privileges roles            # create or update the roles (an admin connection)
    python -m screening.privileges check <user>     # compare a signed-in user's privileges with the file

Users and their passwords are created by the account owner, each granted only its role; passwords go to SSM.
"""
import json
import sys
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "db_privileges.json"


def spec():
    return json.loads(FILE.read_text())


def role_name(user):
    return f"screening_{user}"


def privileges(entry):
    return [{"resource": {"db": p.get("database", entry["database"]), "collection": p["collection"]},
             "actions": sorted(p["actions"])} for p in entry["privileges"]]


def ensure_roles(admin_client, users=None):
    """Create or update every role in the file (on the admin database, so one role can span databases)."""
    admin = admin_client.admin
    for user, entry in spec()["users"].items():
        if users and user not in users:
            continue
        name, privs = role_name(user), privileges(entry)
        if admin.command("rolesInfo", name)["roles"]:
            admin.command("updateRole", name, privileges=privs, roles=[])
        else:
            admin.command("createRole", name, privileges=privs, roles=[])


def normalise(privs):
    """{(db, collection): set(actions)} from a privileges list."""
    out = {}
    for p in privs:
        r = p["resource"]
        if "db" not in r:
            continue
        out.setdefault((r["db"], r.get("collection", "")), set()).update(p["actions"])
    return out


def reported(client):
    """The signed-in user's privileges as the server reports them."""
    status = client.admin.command("connectionStatus", showPrivileges=True)
    return normalise(status["authInfo"].get("authenticatedUserPrivileges", []))


def expected(user):
    return normalise(privileges(spec()["users"][user]))


def main(argv):
    from screening.settings import database
    client = database().client
    if argv[:1] == ["roles"]:
        ensure_roles(client)
        print(f"roles: {', '.join(role_name(u) for u in spec()['users'])}")
    elif argv[:1] == ["check"] and len(argv) == 2:
        got, want = reported(client), expected(argv[1])
        if got != want:
            sys.exit(f"privileges differ:\n reported {sorted(got.items())}\n expected {sorted(want.items())}")
        print(f"{argv[1]}: privileges equal the file")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
