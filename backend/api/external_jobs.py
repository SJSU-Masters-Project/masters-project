"""Live job listings from employers' public job boards (Greenhouse, Lever and Ashby).

Listings live in their own ``external_jobs`` collection, apart from employer-posted ``jobs``, so
applications, matching and screening never see them. Candidates read and apply on the employer's
own posting page. No description text is stored: only title, company, location, type, dates and
the posting link.

``sync`` is run by ``python manage.py sync_external_jobs`` (a systemd timer in production).
"""

import json
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from django.conf import settings

from api.repositories import external_jobs as repo
from api.timeutils import utcnow

log = logging.getLogger(__name__)

BOARDS_FILE = Path(__file__).with_name("external_job_boards.json")
SOURCES = ("greenhouse", "lever", "ashby")
BOARD_URLS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{board}/jobs",
    "lever": "https://api.lever.co/v0/postings/{board}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{board}",
}
USER_AGENT = "myAcademicCareers-jobs-sync/1.0 (+https://careers.myacademic.org)"
SOCKET_TIMEOUT = 20  # seconds per socket operation
FETCH_DEADLINE = 60  # seconds for one whole response, so a slow drip cannot stall a run
MAX_BYTES = 30 * 1024 * 1024  # the largest board seen (Greenhouse without content) is far smaller
PER_BOARD_CAP = (
    200  # newest US listings kept per company, so a few large employers do not flood the page
)
STALE_AFTER = timedelta(hours=48)

_BOARD_RE = re.compile(r"^[A-Za-z0-9_-]{1,100}$")


class FetchError(Exception):
    """A board could not be fetched or parsed; nothing is changed for it in this run."""


# --- Locations -----------------------------------------------------------------------------------

_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}  # fmt: skip
# Georgia is left out of the names on purpose: it is also a country.
_US_NAMES = [n for n in _STATES.values() if n != "Georgia"] + [
    "United States", "USA", "U.S.", "U.S.A.", "Bay Area", "Silicon Valley", "San Francisco",
    "Los Angeles", "San Diego", "San Jose", "Palo Alto", "Mountain View", "Menlo Park",
    "Sunnyvale", "Redwood City", "Seattle", "Boston", "Chicago", "Austin", "Dallas", "Houston",
    "Denver", "Atlanta", "Miami", "Philadelphia", "Pittsburgh", "Brooklyn", "Manhattan", "NYC",
    "Salt Lake City", "Nashville", "Raleigh", "Phoenix", "Minneapolis", "Detroit", "Portland",
]  # fmt: skip
_US_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(n) for n in _US_NAMES) + r")(?![A-Za-z])"
    r"|\bUS\b"
    r"|,\s*(?:" + "|".join(_STATES) + r")\b",
)
# Countries and big non-US cities that show up on US companies' boards. A location naming one of
# these is not treated as US even if it also says "Remote".
_NON_US = [
    "Canada", "Mexico", "Brazil", "Argentina", "Colombia", "Chile", "Peru", "United Kingdom",
    "UK", "England", "Scotland", "Ireland", "France", "Germany", "Spain", "Portugal", "Italy",
    "Netherlands", "Belgium", "Switzerland", "Austria", "Sweden", "Norway", "Denmark", "Finland",
    "Poland", "Czech", "Romania", "Greece", "Turkey", "Israel", "UAE", "United Arab Emirates",
    "Saudi Arabia", "India", "China", "Hong Kong", "Taiwan", "Japan", "Korea", "Singapore",
    "Malaysia", "Indonesia", "Philippines", "Thailand", "Vietnam", "Australia", "New Zealand",
    "South Africa", "Nigeria", "Kenya", "Egypt", "EMEA", "APAC", "LATAM", "Europe", "London",
    "Dublin", "Paris", "Berlin", "Munich", "Amsterdam", "Madrid", "Barcelona", "Lisbon", "Zurich",
    "Stockholm", "Warsaw", "Tel Aviv", "Bangalore", "Bengaluru", "Hyderabad", "Mumbai", "Pune",
    "Delhi", "Tokyo", "Seoul", "Sydney", "Melbourne", "Toronto", "Vancouver", "Montreal",
    "Sao Paulo", "São Paulo", "Mexico City",
]  # fmt: skip
_NON_US_RE = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in _NON_US) + r")\b", re.I)
_NEW_MEXICO_RE = re.compile(r"new mexico", re.I)  # a US state that contains a country name
_COUNTRY_US_RE = re.compile(r"\bUnited States\b|\bUSA\b|\bUS\b|\bU\.S\.")
_REMOTE_ONLY_RE = re.compile(r"^\s*(?:fully\s+)?remote\s*$|^\s*anywhere\s*$", re.I)


def is_us_location(text: str | None, us_only_board: bool = False) -> bool:
    """Best-effort US check for free-text locations.

    Naming the US as a country wins ("Mexico City or Remote US"); otherwise any non-US country or
    city rules it out ("Remote Mexico", "Berlin, DE"); otherwise a US state, state code or metro,
    a plain "Remote", or a board marked ``us_only`` counts as US.

    This is a keyword rule, so a few US cities that share a name abroad (Dublin, CA) are
    missed, and a city outside the list whose country code is also a state code ("Hamburg, DE")
    passes; boards that need more get ``us_only`` in the company list.
    """
    if not text:
        return us_only_board
    if _COUNTRY_US_RE.search(text):
        return True
    if _NON_US_RE.search(_NEW_MEXICO_RE.sub("", text)):
        return False
    if us_only_board or _REMOTE_ONLY_RE.search(text):
        return True
    return bool(_US_RE.search(text))


# --- Field mapping -------------------------------------------------------------------------------

_INTERN_RE = re.compile(r"\bintern(?:ship)?s?\b", re.I)
_COOP_RE = re.compile(r"\bco-?op\b", re.I)


def _employment(title: str, kind: str | None) -> str | None:
    """Map the source's employment type (and the title) onto the platform's five values."""
    if _COOP_RE.search(title):
        return "co_op"
    if _INTERN_RE.search(title):
        return "internship"
    k = re.sub(r"[^a-z]", "", (kind or "").lower())
    if not k:
        return None
    if k.startswith("intern"):
        return "internship"
    if k.startswith("parttime"):
        return "part_time"
    if k.startswith(("contract", "temporary", "temp", "fixedterm", "freelance")):
        return "contract"
    if k.startswith("fulltime"):
        return "full_time"
    return None


def _work_mode(kind: str | None) -> str | None:
    k = re.sub(r"[^a-z]", "", (kind or "").lower())
    if k == "remote":
        return "remote"
    if k == "hybrid":
        return "hybrid"
    if k == "onsite":
        return "on_site"
    return None


def _clean(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text[:limit] or None


def _https_url(value) -> str | None:
    """Accept only absolute web URLs, served as https; others (javascript:, //host) are dropped.

    A few employers still list ``http://`` posting links; those are upgraded to ``https://``.
    """
    if not isinstance(value, str) or len(value) > 2000:
        return None
    url = value.strip()
    if url[:7].lower() == "http://":
        url = "https://" + url[7:]
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        return None
    return url


def _date(value) -> datetime | None:
    try:
        if isinstance(value, int | float):  # Lever: milliseconds since the epoch
            dt = datetime.fromtimestamp(value / 1000, UTC)
        elif isinstance(value, str):
            dt = datetime.fromisoformat(value)
            dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        else:
            return None
    except (ValueError, OverflowError, OSError):
        return None
    return dt.replace(microsecond=(dt.microsecond // 1000) * 1000)


def _listing(source_id, title, location, work_mode, employment_type, url, posted) -> dict | None:
    title = _clean(title, 200)
    apply_url = _https_url(url)
    if source_id in (None, "") or not title or not apply_url:
        return None
    return {
        "source_id": str(source_id)[:100],
        "title": title,
        "location": _clean(location, 200),
        "work_mode": work_mode,
        "employment_type": employment_type,
        "apply_url": apply_url,
        "posted_at": _date(posted),
    }


# --- Parsers (one per source) --------------------------------------------------------------------


def parse_greenhouse(data, us_only: bool = False) -> list[dict]:
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise FetchError("unexpected Greenhouse response")
    out = []
    for j in data["jobs"]:
        if not isinstance(j, dict):
            continue
        loc = (j.get("location") or {}).get("name") if isinstance(j.get("location"), dict) else None
        if not is_us_location(loc, us_only):
            continue
        title = j.get("title") or ""
        mode = "remote" if loc and re.search(r"\bremote\b", loc, re.I) else None
        mode = "hybrid" if loc and re.search(r"\bhybrid\b", loc, re.I) else mode
        # Greenhouse lists no employment type; postings are full time unless the title says so.
        kind = _employment(title, None) or "full_time"
        posted = j.get("first_published") or j.get("updated_at")
        item = _listing(j.get("id"), title, loc, mode, kind, j.get("absolute_url"), posted)
        if item:
            out.append(item)
    return out


def parse_lever(data, us_only: bool = False) -> list[dict]:
    if not isinstance(data, list):
        raise FetchError("unexpected Lever response")
    out = []
    for p in data:
        if not isinstance(p, dict):
            continue
        cats = p.get("categories") if isinstance(p.get("categories"), dict) else {}
        loc = cats.get("location")
        country = p.get("country")
        us = country == "US" if country else is_us_location(loc, us_only)
        if not us:
            continue
        title = p.get("text") or ""
        item = _listing(
            p.get("id"),
            title,
            loc,
            _work_mode(p.get("workplaceType")),
            _employment(title, cats.get("commitment")),
            p.get("hostedUrl"),
            p.get("createdAt"),
        )
        if item:
            out.append(item)
    return out


def parse_ashby(data, us_only: bool = False) -> list[dict]:
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise FetchError("unexpected Ashby response")
    out = []
    for j in data["jobs"]:
        if not isinstance(j, dict) or j.get("isListed") is False:
            continue
        loc = j.get("location")
        address = (j.get("address") or {}).get("postalAddress") or {}
        country = address.get("addressCountry") if isinstance(address, dict) else None
        if country:
            us = country.strip().lower() in {
                "united states",
                "usa",
                "us",
                "united states of america",
            }
        else:
            us = is_us_location(loc, us_only)
        if not us:
            continue
        title = j.get("title") or ""
        mode = _work_mode(j.get("workplaceType")) or (
            "remote" if j.get("isRemote") is True else None
        )
        item = _listing(
            j.get("id"),
            title,
            loc,
            mode,
            _employment(title, j.get("employmentType")),
            j.get("jobUrl"),
            j.get("publishedAt"),
        )
        if item:
            out.append(item)
    return out


PARSERS = {"greenhouse": parse_greenhouse, "lever": parse_lever, "ashby": parse_ashby}


# --- Fetching ------------------------------------------------------------------------------------


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise FetchError(f"refused redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_HttpsOnlyRedirects)


def _read_capped(resp) -> bytes:
    deadline = time.monotonic() + FETCH_DEADLINE
    chunks, size = [], 0
    # read1 returns whatever has arrived, so a slow trickle still hits the deadline check.
    read = getattr(resp, "read1", resp.read)
    while chunk := read(256 * 1024):
        size += len(chunk)
        if size > MAX_BYTES:
            raise FetchError("response too large")
        if time.monotonic() > deadline:
            raise FetchError("response too slow")
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_board(source: str, board: str):
    """GET one board and return its parsed JSON. Retries once on network errors, 429 and 5xx."""
    if source not in BOARD_URLS or not _BOARD_RE.match(board):
        raise FetchError(f"invalid board {source}:{board}")
    request = urllib.request.Request(
        BOARD_URLS[source].format(board=board),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    for attempt in (1, 2):
        try:
            with _opener.open(request, timeout=SOCKET_TIMEOUT) as resp:
                return json.loads(_read_capped(resp))
        except urllib.error.HTTPError as e:
            if attempt == 2 or not (e.code == 429 or e.code >= 500):
                raise FetchError(f"HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 2:
                raise FetchError(str(e)) from e
        except ValueError as e:  # not JSON
            raise FetchError("response is not JSON") from e
        time.sleep(3)
    raise FetchError("unreachable")  # pragma: no cover


# --- Sync ----------------------------------------------------------------------------------------


def load_boards(path: Path = BOARDS_FILE) -> list[dict]:
    boards = json.loads(path.read_text())
    for b in boards:
        if b.get("source") not in SOURCES or not _BOARD_RE.match(b.get("board", "")):
            raise ValueError(f"bad board entry: {b}")
        if not isinstance(b.get("company"), str) or not b["company"].strip():
            raise ValueError(f"board entry needs a company name: {b}")
    return boards


def board_listings(entry: dict, fetch=None) -> list[dict]:
    """Fetch and parse one board: its newest US listings, at most ``PER_BOARD_CAP``."""
    data = (fetch or fetch_board)(entry["source"], entry["board"])
    items = PARSERS[entry["source"]](data, bool(entry.get("us_only")))
    oldest = datetime.min.replace(tzinfo=UTC)
    items.sort(key=lambda i: i["posted_at"] or oldest, reverse=True)
    unique = {}
    for item in items:
        unique.setdefault(item["source_id"], item)
    return list(unique.values())[:PER_BOARD_CAP]


def sync(boards: list[dict], fetch=None, full_run: bool = True) -> dict:
    """Sync every board. A board that fails is left as it was; the run continues with the next."""
    summary = {"boards": len(boards), "ok": 0, "failed": 0, "listings": 0, "closed": 0, "stale": 0}
    if not settings.EXTERNAL_JOBS_ENABLED:
        log.info("external jobs are switched off; nothing synced")
        return {**summary, "disabled": True}
    for entry in boards:
        try:
            listings = board_listings(entry, fetch)
            result = repo.sync_board(entry["source"], entry["board"], entry["company"], listings)
        except Exception as e:  # noqa: BLE001 - one bad board must not stop the others
            summary["failed"] += 1
            log.warning("external jobs: %s:%s failed: %s", entry["source"], entry["board"], e)
            continue
        summary["ok"] += 1
        summary["listings"] += len(listings)
        summary["closed"] += result["closed"]
    if full_run:
        summary["stale"] = repo.close_stale(utcnow() - STALE_AFTER)
    return summary
