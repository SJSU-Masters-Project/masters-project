"""external_jobs collection: listings from employers' public job boards (api/external_jobs.py)."""

import re
from datetime import timedelta

from bson import ObjectId
from pymongo import UpdateOne

from api.mongo import get_database
from api.timeutils import to_iso, utcnow

FIELDS = (
    "company_name",
    "title",
    "location",
    "work_mode",
    "employment_type",
    "apply_url",
    "posted_at",
)
SERVED_WINDOW = timedelta(hours=48)  # listings not seen by a sync for this long are never served


def _col():
    return get_database().external_jobs


def sync_board(source: str, board: str, company: str, listings: list[dict]) -> dict:
    """Bring one board's stored listings in line with what the board returned.

    A fixed handful of commands per board however many listings it has, to stay well inside the
    Atlas free tier's throughput: find, insert_many, update_one only for changed listings,
    update_many for everything seen, update_many to close the rest.
    """
    now = utcnow()
    col = _col()
    key = {"source": source, "board": board}
    incoming = {i["source_id"]: {**i, "company_name": company} for i in listings}
    existing = {
        d["source_id"]: d
        for d in col.find(
            {**key, "source_id": {"$in": list(incoming)}}, {f: 1 for f in ("source_id", *FIELDS)}
        )
    }

    new = [
        {
            "_id": ObjectId(),
            **key,
            **{f: item.get(f) for f in ("source_id", *FIELDS)},
            "status": "open",
            "closed_at": None,
            "first_seen_at": now,
            "last_seen_at": now,
        }
        for sid, item in incoming.items()
        if sid not in existing
    ]
    if new:
        col.insert_many(new, ordered=False)
    updates = []
    for sid, item in incoming.items():
        old = existing.get(sid)
        if old is None:
            continue
        changes = {f: item.get(f) for f in FIELDS if old.get(f) != item.get(f)}
        if changes:
            updates.append(UpdateOne({"_id": old["_id"]}, {"$set": changes}))
    if updates:
        col.bulk_write(updates, ordered=False)
    if existing:
        col.update_many(
            {**key, "source_id": {"$in": list(existing)}},
            {"$set": {"status": "open", "closed_at": None, "last_seen_at": now}},
        )
    closed = col.update_many(
        {**key, "status": "open", "source_id": {"$nin": list(incoming)}},
        {"$set": {"status": "closed", "closed_at": now}},
    ).modified_count
    return {"inserted": len(new), "closed": closed}


def close_stale(cutoff) -> int:
    """Close open listings not seen since ``cutoff`` (failing or removed boards)."""
    return (
        _col()
        .update_many(
            {"status": "open", "last_seen_at": {"$lt": cutoff}},
            {"$set": {"status": "closed", "closed_at": utcnow()}},
        )
        .modified_count
    )


def to_api(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "source": doc["source"],
        "company_name": doc["company_name"],
        "title": doc["title"],
        "location": doc.get("location"),
        "work_mode": doc.get("work_mode"),
        "employment_type": doc.get("employment_type"),
        "apply_url": doc["apply_url"],
        "posted_at": to_iso(doc["posted_at"]) if doc.get("posted_at") else None,
        "last_seen_at": to_iso(doc["last_seen_at"]),
    }


def search(filters: dict, page: dict) -> tuple[list[dict], int]:
    query: dict = {"status": "open", "last_seen_at": {"$gte": utcnow() - SERVED_WINDOW}}
    if filters.get("q"):
        query["$text"] = {"$search": filters["q"]}
    if filters.get("work_mode"):
        query["work_mode"] = filters["work_mode"]
    if filters.get("employment_type"):
        query["employment_type"] = filters["employment_type"]
    if filters.get("location"):
        query["location"] = {"$regex": re.escape(filters["location"]), "$options": "i"}
    col = _col()
    total = col.count_documents(query)
    if filters.get("q"):
        cursor = col.find(query, {"score": {"$meta": "textScore"}}).sort(
            [("score", {"$meta": "textScore"}), ("posted_at", -1), ("_id", -1)]
        )
    else:
        cursor = col.find(query).sort([("posted_at", -1), ("_id", -1)])
    return list(cursor.skip(page["offset"]).limit(page["limit"])), total
