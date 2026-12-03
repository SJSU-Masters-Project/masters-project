"""Source text access for judges, validators and exports.

Real records come only from the two pinned Djinni Parquet snapshots (digests checked against the
source lock). Text policy v1, one exact string per entity:

* job     -> ``Long Description`` (judged text) and ``Position`` (title)
* profile -> ``CV``. In the pinned release the ``CV`` string already CONTAINS ``Moreinfo``,
  ``Highlights`` and ``Looking For`` verbatim, so the candidate's stated preference is a literal
  span of ``CV``. That span is located once and (a) shown alone to candidate-direction judges,
  (b) masked with an equal-length filler for employer-direction judges.

``DictStore`` is for fixtures only (SYNTHETIC unless a test says otherwise).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .spans import mask_spans

JOB_FIELDS = ("Position", "Long Description")
PROFILE_FIELDS = ("CV", "Looking For")
SOURCE_LOCK = {
    "jobs": {
        "repo": "lang-uk/recruitment-dataset-job-descriptions-english",
        "revision": "b56a6054c10f1266a141e37c8df66c79ff2863af",
        "sha256": "71dddaf0d9660f34ddf946953b67f54f1e7d60e22dcf9a4b8139b6378b18aab9",
    },
    "profiles": {
        "repo": "lang-uk/recruitment-dataset-candidate-profiles-english",
        "revision": "86255174c6c378a2b52cd7e81d79002c64d899a6",
        "sha256": "a7b1378e0b231507c377659bf2c80fa4ba60c4e31e1107b13425d103879ecc3b",
    },
}


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceRef:
    entity: str  # "job" | "profile"
    entity_id: str  # NATIVE Djinni id, as a string
    field: str  # "Long Description" | "Position" | "CV"

    def key(self) -> str:
        return f"{self.entity}:{self.entity_id}#{self.field}"


@dataclass(frozen=True)
class PreferenceSpan:
    """Where the candidate's ``Looking For`` text sits inside the exact ``CV`` string."""

    start: int
    end: int
    occurrences: int  # >1 => ambiguous placement (the last occurrence is used)

    @property
    def text_len(self) -> int:
        return self.end - self.start


def locate_preference(cv_text: str, looking_for: str | None) -> PreferenceSpan | None:
    """Exact-string location of the preference field inside the CV; None when unavailable."""
    if not looking_for or not looking_for.strip() or not cv_text:
        return None
    n, pos, last = 0, cv_text.find(looking_for), -1
    while pos >= 0:
        n += 1
        last = pos
        pos = cv_text.find(looking_for, pos + 1)
    if n == 0:
        return None
    return PreferenceSpan(last, last + len(looking_for), n)


def preference_occurrences(cv_text: str, looking_for: str | None) -> list[tuple[int, int]]:
    """EVERY exact occurrence of the preference string inside the CV (all must be masked)."""
    if not looking_for or not looking_for.strip() or not cv_text:
        return []
    out, pos = [], cv_text.find(looking_for)
    while pos >= 0:
        out.append((pos, pos + len(looking_for)))
        pos = cv_text.find(looking_for, pos + len(looking_for))
    return out


class DictStore:
    """In-memory store. ``jobs``/``profiles`` map id -> {field: text}."""

    def __init__(self, jobs: dict, profiles: dict):
        self._jobs, self._profiles = jobs, profiles

    def job(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def profile(self, profile_id: str) -> dict:
        return self._profiles[profile_id]

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def has_profile(self, profile_id: str) -> bool:
        return profile_id in self._profiles

    def text(self, ref: SourceRef) -> str:
        rec = self.job(ref.entity_id) if ref.entity == "job" else self.profile(ref.entity_id)
        return rec[ref.field]


class ParquetStore(DictStore):
    """Loads only the requested rows from the pinned Parquet files (batched id filter)."""

    def __init__(self, jobs_path, profiles_path, *, verify_digest=True):
        self.jobs_path, self.profiles_path = Path(jobs_path), Path(profiles_path)
        if verify_digest:
            for kind, path in (("jobs", self.jobs_path), ("profiles", self.profiles_path)):
                got = _file_sha256(path)
                if got != SOURCE_LOCK[kind]["sha256"]:
                    raise ValueError(f"source_digest_mismatch:{kind}")
        super().__init__({}, {})

    def load(self, job_ids=(), profile_ids=()):
        import pyarrow.parquet as pq

        want_j = [i for i in dict.fromkeys(job_ids) if i not in self._jobs]
        if want_j:
            t = pq.read_table(
                self.jobs_path,
                columns=["id", *JOB_FIELDS, "Exp Years", "English Level", "Primary Keyword"],
                filters=[("id", "in", want_j)],
            ).to_pydict()
            for i, row in enumerate(t["id"]):
                self._jobs[row] = {k: t[k][i] or "" for k in t if k != "id"}
        want_p = [i for i in dict.fromkeys(profile_ids) if i not in self._profiles]
        if want_p:
            t = pq.read_table(
                self.profiles_path,
                columns=["id", "CV", "Looking For", "Experience Years", "English Level",
                         "Primary Keyword"],
                filters=[("id", "in", want_p)],
            ).to_pydict()  # fmt: skip
            for i, row in enumerate(t["id"]):
                self._profiles[row] = {k: t[k][i] or "" for k in t if k != "id"}
        return self


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def employer_view_cv(profile: dict) -> tuple[str, PreferenceSpan | None]:
    """CV shown to EMPLOYER-direction judges: preference span masked, offsets unchanged."""
    cv = profile["CV"]
    span = locate_preference(cv, profile.get("Looking For"))
    if span is None:
        return cv, None
    return mask_spans(cv, preference_occurrences(cv, profile.get("Looking For"))), span


def candidate_view_preference(profile: dict) -> tuple[str, PreferenceSpan | None]:
    """Preference text shown to CANDIDATE-direction judges (the ``Looking For`` field only)."""
    span = locate_preference(profile["CV"], profile.get("Looking For"))
    if span is None:
        return "", None
    return profile["CV"][span.start : span.end], span
