"""Listings from employers' public job boards: parsing, syncing and the public endpoint."""

import itertools
from datetime import timedelta
from types import SimpleNamespace

import pytest
from api import external_jobs as ej
from api.repositories import external_jobs as repo
from api.timeutils import utcnow
from django.core.management import call_command
from django.core.management.base import CommandError
from pymongo import monitoring

# Shapes and values copied from real board responses (2026-12-15), trimmed to the fields we read.
GREENHOUSE = {
    "jobs": [
        {
            "id": 101,
            "title": "Software Engineer, New Grad",
            "absolute_url": "https://stripe.com/jobs/search?gh_jid=101",
            "first_published": "2026-11-06T14:41:16-05:00",
            "updated_at": "2026-12-15T17:30:31-05:00",
            "location": {"name": "Chicago, IL; New York, NY; San Francisco, CA"},
        },
        {
            "id": 102,
            "title": "Software Engineering Intern",
            "absolute_url": "http://www.squarespace.com/about/careers?gh_jid=102",
            "first_published": "2026-12-01T10:00:00-05:00",
            "location": {"name": "Remote - US: All locations"},
        },
        {
            "id": 103,
            "title": "Account Executive, China",
            "absolute_url": "https://stripe.com/jobs/search?gh_jid=103",
            "first_published": "2026-12-06T19:17:18-05:00",
            "location": {"name": "Singapore"},
        },
        {
            "id": 104,
            "title": "Backend Engineer",
            "absolute_url": "javascript:alert(1)",
            "location": {"name": "Seattle, WA"},
        },
    ]
}
LEVER = [
    {
        "id": "ab7e3425",
        "text": "Backend Software Engineer",
        "hostedUrl": "https://jobs.lever.co/palantir/ab7e3425",
        "createdAt": 1710191082166,
        "country": "US",
        "workplaceType": "hybrid",
        "categories": {"commitment": "Full-time", "location": "New York, NY"},
    },
    {
        "id": "774cf5c9",
        "text": "Deployment Strategist, Internship",
        "hostedUrl": "https://jobs.lever.co/palantir/774cf5c9",
        "createdAt": 1778517108152,
        "country": "FR",
        "workplaceType": "onsite",
        "categories": {"commitment": "Internship", "location": "Paris, France"},
    },
]
ASHBY = {
    "jobs": [
        {
            "id": "8fb1615c",
            "title": "Technical Program Manager",
            "jobUrl": "https://jobs.ashbyhq.com/openai/8fb1615c",
            "publishedAt": "2026-11-05T02:20:02.702+00:00",
            "location": "San Francisco",
            "isRemote": True,
            "workplaceType": "Hybrid",
            "employmentType": "FullTime",
            "isListed": True,
            "address": {"postalAddress": {"addressCountry": "United States"}},
        },
        {
            "id": "c0ffee01",
            "title": "Research Intern",
            "jobUrl": "https://jobs.ashbyhq.com/openai/c0ffee01",
            "publishedAt": "2026-12-01T00:00:00Z",
            "location": "New York",
            "employmentType": "Intern",
            "address": {"postalAddress": {"addressCountry": "USA"}},
        },
        {
            "id": "hidden01",
            "title": "Unlisted role",
            "jobUrl": "https://jobs.ashbyhq.com/openai/hidden01",
            "location": "San Francisco",
            "isListed": False,
            "address": {"postalAddress": {"addressCountry": "United States"}},
        },
        {
            "id": "lon00001",
            "title": "Solutions Engineer",
            "jobUrl": "https://jobs.ashbyhq.com/openai/lon00001",
            "location": "London",
            "address": {"postalAddress": {"addressCountry": "United Kingdom"}},
        },
    ]
}


# --- Parsing -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,us_only,expected",
    [
        ("Chicago, IL; New York, NY", False, True),
        ("Mountain View, California (HQ)", False, True),
        ("California - LA", False, True),
        ("Remote", False, True),
        ("Remote - United States", False, True),
        ("Mexico City or Remote US", False, True),
        ("New Mexico", False, True),
        ("Remote Mexico", False, False),
        ("Dublin or Germany (Berlin or Remote)", False, False),
        ("Berlin, DE", False, False),
        ("Toronto, CA", False, False),
        ("Singapore", False, False),
        ("Distributed", False, False),
        ("Distributed", True, True),
        ("London, UK", True, False),
        (None, False, False),
        (None, True, True),
    ],
)
def test_us_location(text, us_only, expected):
    assert ej.is_us_location(text, us_only) is expected


def test_parse_greenhouse_keeps_us_listings_with_safe_links():
    items = {i["source_id"]: i for i in ej.parse_greenhouse(GREENHOUSE)}
    assert set(items) == {"101", "102"}  # Singapore dropped; the javascript: link dropped
    assert items["101"]["employment_type"] == "full_time"
    assert items["101"]["posted_at"].isoformat().startswith("2026-11-06T19:41:16")
    assert items["102"]["employment_type"] == "internship"
    assert items["102"]["work_mode"] == "remote"
    assert items["102"]["apply_url"].startswith("https://www.squarespace.com/")  # http upgraded


def test_parse_lever_uses_country_and_commitment():
    items = ej.parse_lever(LEVER)
    assert [i["source_id"] for i in items] == ["ab7e3425"]
    assert items[0]["work_mode"] == "hybrid"
    assert items[0]["employment_type"] == "full_time"
    assert items[0]["apply_url"] == "https://jobs.lever.co/palantir/ab7e3425"


def test_parse_ashby_skips_unlisted_and_non_us():
    items = {i["source_id"]: i for i in ej.parse_ashby(ASHBY)}
    assert set(items) == {"8fb1615c", "c0ffee01"}  # both US spellings kept
    assert items["8fb1615c"]["work_mode"] == "hybrid"
    assert items["c0ffee01"]["employment_type"] == "internship"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://example.com/job/1", "https://example.com/job/1"),
        ("http://example.com/job/1", "https://example.com/job/1"),
        ("javascript:alert(1)", None),
        ("//example.com/job/1", None),
        ("", None),
        ("https://", None),
        (None, None),
    ],
)
def test_https_url(url, expected):
    assert ej._https_url(url) == expected


@pytest.mark.parametrize(
    "bad",
    [None, [], {"jobs": None}, {"no_jobs": []}, "text"],
)
def test_malformed_responses_fail_instead_of_emptying_the_board(bad):
    for parser in (ej.parse_greenhouse, ej.parse_ashby):
        with pytest.raises(ej.FetchError):
            parser(bad)
    if not isinstance(bad, list):
        with pytest.raises(ej.FetchError):
            ej.parse_lever(bad)


def test_board_listings_caps_newest_first(monkeypatch):
    monkeypatch.setattr(ej, "PER_BOARD_CAP", 2)
    jobs = [
        {
            "id": n,
            "title": f"Engineer {n}",
            "absolute_url": f"https://x.example/{n}",
            "first_published": f"2026-12-{n:02d}T00:00:00Z",
            "location": {"name": "Austin, TX"},
        }
        for n in range(1, 6)
    ]
    items = ej.board_listings(
        {"source": "greenhouse", "board": "x", "company": "X"}, fetch=lambda *_: {"jobs": jobs}
    )
    assert [i["source_id"] for i in items] == ["5", "4"]


def test_fetch_rejects_oversized_responses(monkeypatch):
    class Resp:
        def __init__(self):
            self.left = 3

        def read(self, n):
            self.left -= 1
            return b"x" * n if self.left >= 0 else b""

    monkeypatch.setattr(ej, "MAX_BYTES", 300 * 1024)
    with pytest.raises(ej.FetchError, match="too large"):
        ej._read_capped(Resp())


def test_fetch_deadline_applies_to_a_slow_trickle(monkeypatch):
    """read1 returns what has arrived, so the deadline is checked while bytes trickle in."""
    clock = itertools.count(0, 10)  # each reading is 10 s later than the last
    monkeypatch.setattr(ej, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    class Trickle:
        def read(self, n):
            raise AssertionError("read() waits for the whole chunk; read1() must be used")

        def read1(self, n):
            return b"x"

    with pytest.raises(ej.FetchError, match="too slow"):
        ej._read_capped(Trickle())


def test_company_list_is_valid():
    boards = ej.load_boards()
    assert len(boards) >= 40
    assert len({(b["source"], b["board"]) for b in boards}) == len(boards)


# --- Sync ----------------------------------------------------------------------------------------

BOARD = {"source": "greenhouse", "board": "acme", "company": "Acme"}


def _job(n, title=None, location="Austin, TX"):
    return {
        "id": n,
        "title": title or f"Engineer {n}",
        "absolute_url": f"https://acme.example/jobs/{n}",
        "first_published": "2026-12-01T00:00:00Z",
        "location": {"name": location},
    }


def _fetch(jobs_by_board):
    def fetch(source, board):
        jobs = jobs_by_board[board]
        if isinstance(jobs, Exception):
            raise jobs
        return {"jobs": jobs}

    return fetch


def _open_ids(db, board="acme"):
    return sorted(d["source_id"] for d in db.external_jobs.find({"board": board, "status": "open"}))


def test_sync_inserts_updates_closes_and_reopens(db):
    ej.sync([BOARD], fetch=_fetch({"acme": [_job(1), _job(2)]}))
    first = db.external_jobs.find_one({"source_id": "1"})
    assert _open_ids(db) == ["1", "2"]
    assert first["company_name"] == "Acme" and first["closed_at"] is None

    ej.sync([BOARD], fetch=_fetch({"acme": [_job(1, title="Senior Engineer 1")]}))
    again = db.external_jobs.find_one({"source_id": "1"})
    assert again["title"] == "Senior Engineer 1"
    assert again["first_seen_at"] == first["first_seen_at"]
    assert again["last_seen_at"] >= first["last_seen_at"]
    assert _open_ids(db) == ["1"]
    closed = db.external_jobs.find_one({"source_id": "2"})
    assert closed["status"] == "closed" and closed["closed_at"] is not None

    ej.sync([BOARD], fetch=_fetch({"acme": [_job(1), _job(2)]}))
    reopened = db.external_jobs.find_one({"source_id": "2"})
    assert reopened["status"] == "open" and reopened["closed_at"] is None


def test_failed_board_changes_nothing_and_others_still_sync(db):
    other = {"source": "greenhouse", "board": "globex", "company": "Globex"}
    ej.sync([BOARD, other], fetch=_fetch({"acme": [_job(1)], "globex": [_job(7)]}))
    summary = ej.sync(
        [BOARD, other],
        fetch=_fetch({"acme": ej.FetchError("HTTP 404"), "globex": [_job(7), _job(8)]}),
    )
    assert summary["failed"] == 1 and summary["ok"] == 1
    assert _open_ids(db) == ["1"]
    assert _open_ids(db, "globex") == ["7", "8"]


def test_write_error_on_one_board_leaves_the_others_synced(db, monkeypatch):
    real = repo.sync_board

    def flaky(source, board, company, listings):
        if board == "acme":
            raise RuntimeError("write failed")
        return real(source, board, company, listings)

    monkeypatch.setattr(repo, "sync_board", flaky)
    other = {"source": "greenhouse", "board": "globex", "company": "Globex"}
    summary = ej.sync([BOARD, other], fetch=_fetch({"acme": [_job(1)], "globex": [_job(7)]}))
    assert summary["failed"] == 1
    assert _open_ids(db, "globex") == ["7"]


def test_unseen_listings_close_after_48_hours(db):
    ej.sync([BOARD], fetch=_fetch({"acme": [_job(1)]}))
    db.external_jobs.update_many({}, {"$set": {"last_seen_at": utcnow() - timedelta(hours=49)}})
    # acme was removed from the company list: a full run closes its stale listings
    ej.sync([], fetch=_fetch({}))
    assert _open_ids(db) == []


def test_partial_run_does_not_close_stale_listings(db):
    ej.sync([BOARD], fetch=_fetch({"acme": [_job(1)]}))
    db.external_jobs.update_many({}, {"$set": {"last_seen_at": utcnow() - timedelta(hours=49)}})
    ej.sync([], fetch=_fetch({}), full_run=False)
    assert _open_ids(db) == ["1"]


def test_same_id_on_two_boards_stays_separate(db):
    other = {"source": "greenhouse", "board": "globex", "company": "Globex"}
    ej.sync([BOARD, other], fetch=_fetch({"acme": [_job(1)], "globex": [_job(1)]}))
    ej.sync([BOARD], fetch=_fetch({"acme": []}), full_run=False)
    assert _open_ids(db) == []
    assert _open_ids(db, "globex") == ["1"]


def test_switch_off_fetches_nothing(db, settings):
    settings.EXTERNAL_JOBS_ENABLED = False

    def fetch(*_):
        raise AssertionError("must not fetch")

    assert ej.sync([BOARD], fetch=fetch)["disabled"] is True
    assert db.external_jobs.count_documents({}) == 0


def test_database_commands_per_board_do_not_grow_with_listings(db):
    class Counter(monitoring.CommandListener):
        def __init__(self):
            self.count = 0

        def started(self, event):
            if event.command_name in {"find", "insert", "update"}:
                self.count += 1

        def succeeded(self, event):
            pass

        def failed(self, event):
            pass

    def commands_for(n):
        db.external_jobs.delete_many({})
        listener = Counter()
        monitoring.register(listener)
        # A fresh client picks up the listener; the repository uses get_database().
        from api.mongo import get_database

        get_database.cache_clear()
        try:
            ej.sync([BOARD], fetch=_fetch({"acme": [_job(i) for i in range(n)]}), full_run=False)
            # every listing changed: the updates still go out as one batch
            renamed = [_job(i, title=f"Lead {i}") for i in range(n)]
            ej.sync([BOARD], fetch=_fetch({"acme": renamed}), full_run=False)
        finally:
            monitoring._LISTENERS.command_listeners.remove(listener)
            get_database.cache_clear()
        return listener.count

    assert commands_for(5) == commands_for(150)


def test_command_exits_nonzero_when_every_board_fails(db, monkeypatch):
    monkeypatch.setattr(ej, "load_boards", lambda: [BOARD])

    def fail(*_):
        raise ej.FetchError("HTTP 500")

    monkeypatch.setattr(ej, "fetch_board", fail)
    with pytest.raises(CommandError):
        call_command("sync_external_jobs")


# --- Endpoint ------------------------------------------------------------------------------------


def _seed(db):
    boards = [BOARD, {"source": "greenhouse", "board": "globex", "company": "Globex"}]
    ej.sync(
        boards,
        fetch=_fetch(
            {
                "acme": [
                    _job(1, "Data Engineer"),
                    _job(2, "Software Engineering Intern", "Remote"),
                ],
                "globex": [_job(3, "Product Designer", "Boston, MA")],
            }
        ),
    )


def test_endpoint_lists_open_recent_listings(api, db):
    _seed(db)
    db.external_jobs.update_one({"source_id": "3"}, {"$set": {"status": "closed"}})
    res = api.get("/api/v1/external-jobs")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 2 and body["limit"] == 20 and body["offset"] == 0
    item = body["items"][0]
    assert set(item) == {
        "id", "source", "company_name", "title", "location", "work_mode", "employment_type",
        "apply_url", "posted_at", "last_seen_at",
    }  # fmt: skip
    assert item["apply_url"].startswith("https://")


def test_endpoint_filters(api, db):
    _seed(db)
    assert api.get("/api/v1/external-jobs", {"employment_type": "internship"}).json()["total"] == 1
    assert api.get("/api/v1/external-jobs", {"work_mode": "remote"}).json()["total"] == 1
    assert api.get("/api/v1/external-jobs", {"location": "boston"}).json()["total"] == 1
    assert api.get("/api/v1/external-jobs", {"location": "(.*"}).json()["total"] == 0
    assert api.get("/api/v1/external-jobs", {"q": "designer"}).json()["total"] == 1
    assert api.get("/api/v1/external-jobs", {"q": "globex"}).json()["total"] == 1
    page = api.get("/api/v1/external-jobs", {"limit": 1, "offset": 1}).json()
    assert page["total"] == 3 and len(page["items"]) == 1


def test_endpoint_hides_listings_not_seen_for_48_hours(api, db):
    _seed(db)
    db.external_jobs.update_many({}, {"$set": {"last_seen_at": utcnow() - timedelta(hours=49)}})
    assert api.get("/api/v1/external-jobs").json()["total"] == 0


def test_endpoint_empty_when_switched_off(api, db, settings):
    _seed(db)
    settings.EXTERNAL_JOBS_ENABLED = False
    assert api.get("/api/v1/external-jobs").json() == {
        "items": [], "total": 0, "limit": 20, "offset": 0
    }  # fmt: skip


def test_outside_listings_never_reach_employer_jobs(api, db):
    _seed(db)
    listing = db.external_jobs.find_one()
    assert api.get("/api/v1/jobs").json()["total"] == 0
    assert api.get(f"/api/v1/jobs/{listing['_id']}").status_code == 404


def test_indexes(db):
    info = db.external_jobs.index_information()
    assert info["ttl_closed_30d"]["expireAfterSeconds"] == 30 * 24 * 3600
    assert info["source_board_id"]["unique"] is True
