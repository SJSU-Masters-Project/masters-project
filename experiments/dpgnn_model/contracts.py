"""Shared contract loaders, split-dominance resolution, and leakage guards for DPGNN."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_SIDES = frozenset({"job", "profile"})
ALLOWED_SPLITS = frozenset({"train", "validation", "test", "historical"})
ALLOWED_DIRECTIONS = frozenset({"candidate_to_job", "employer_to_candidate"})

_SPLIT_PRIORITY = {
    "historical": 4,
    "test": 3,
    "validation": 2,
    "train": 1,
}


class SplitLeakageError(ValueError):
    """Raised when a split manifest, training graph, or label set violates split isolation."""


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_optional_binary_label(raw: object) -> int | None:
    """Parse directional label preserving blank/null as unknown (None), never 0."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Expected 1, 0, or null for directional label, got bool {raw!r}")
    if isinstance(raw, int):
        if raw in (0, 1):
            return raw
        raise ValueError(f"Expected 1, 0, or null for directional label, got {raw!r}")
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "null", "none", "unknown", "na", "nan"):
            return None
        if s in ("0", "1"):
            return int(s)
        if s == "positive":
            return 1
        if s == "negative":
            return 0
    raise ValueError(f"Invalid directional label value: {raw!r}")


def resolve_pair_split(job_split: str, profile_split: str) -> str:
    """Derive the most restrictive partition from both endpoints.

    Rule from Shared Contract:
    - Any historical endpoint -> 'historical' (excluded from fresh benchmark)
    - Any test endpoint -> 'test' (never enters train or validation)
    - Any validation endpoint -> 'validation'
    - Both train -> 'train'
    """
    if job_split not in ALLOWED_SPLITS:
        raise ValueError(f"Unknown job_split: {job_split!r}")
    if profile_split not in ALLOWED_SPLITS:
        raise ValueError(f"Unknown profile_split: {profile_split!r}")
    return (
        job_split
        if _SPLIT_PRIORITY[job_split] >= _SPLIT_PRIORITY[profile_split]
        else profile_split
    )


@dataclass(frozen=True)
class SplitEntry:
    side: str
    entity_id: str
    split: str
    duplicate_group_id: str


@dataclass
class SplitManifest:
    """Validated split manifest mapping native Djinni job/profile IDs to splits and dup groups."""

    job_splits: dict[str, str]
    profile_splits: dict[str, str]
    job_dup_groups: dict[str, str]
    profile_dup_groups: dict[str, str]
    source_sha256: str | None = None

    def get_split(self, side: str, entity_id: str) -> str | None:
        if side == "job":
            return self.job_splits.get(str(entity_id))
        if side == "profile":
            return self.profile_splits.get(str(entity_id))
        raise ValueError(f"Invalid side: {side!r}")

    def pair_split(self, job_id: str, profile_id: str) -> str:
        js = self.job_splits.get(str(job_id))
        ps = self.profile_splits.get(str(profile_id))
        if js is None:
            raise SplitLeakageError(f"job_id {job_id!r} missing from split manifest")
        if ps is None:
            raise SplitLeakageError(f"profile_id {profile_id!r} missing from split manifest")
        return resolve_pair_split(js, ps)

    def entities_in_split(self, side: str, split: str) -> list[str]:
        table = self.job_splits if side == "job" else self.profile_splits
        return sorted(eid for eid, sp in table.items() if sp == split)

    def validate_duplicate_isolation(self) -> None:
        """Ensure no duplicate_group_id spans across train/validation/test splits on a side."""
        for side, splits_map, groups_map in (
            ("job", self.job_splits, self.job_dup_groups),
            ("profile", self.profile_splits, self.profile_dup_groups),
        ):
            group_to_splits: dict[str, set[str]] = defaultdict(set)
            for eid, grp in groups_map.items():
                sp = splits_map[eid]
                if sp != "historical":
                    group_to_splits[grp].add(sp)
            leaking = {g: sorted(sps) for g, sps in group_to_splits.items() if len(sps) > 1}
            if leaking:
                sample = next(iter(leaking.items()))
                raise SplitLeakageError(
                    f"Duplicate group leakage on side={side!r}: group {sample[0]!r} "
                    f"appears in splits {sample[1]}"
                )


@dataclass(frozen=True)
class RetrievalRecord:
    direction: str
    query_id: str
    target_id: str
    method: str
    rank: int
    score: float
    split: str


@dataclass(frozen=True)
class JudgingPoolEntry:
    job_id: str
    profile_id: str
    split: str
    sources: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class DirectionalLabel:
    job_id: str
    profile_id: str
    split: str
    candidate_label: int | None
    employer_label: int | None
    evidence: dict[str, list[dict]] = field(default_factory=dict)
    rubric_version: str = ""
    label_source: str = ""
    provenance_pair_id: str | None = None

    @property
    def pair_key(self) -> tuple[str, str]:
        return (self.job_id, self.profile_id)


@dataclass(frozen=True)
class ModelScoreRecord:
    job_id: str
    profile_id: str
    candidate_score: float | None
    employer_score: float | None
    model: str
    checkpoint_id: str
    split: str


def _iter_rows(path: Path) -> Iterable[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    yield json.loads(text)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            yield from data
        else:
            raise ValueError(f"Expected JSON array in {path}")
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            yield from csv.DictReader(handle)


def load_split_manifest(path: Path) -> SplitManifest:
    """Load and validate a shared-contract split manifest (CSV or JSONL)."""
    path = Path(path)
    job_splits: dict[str, str] = {}
    profile_splits: dict[str, str] = {}
    job_dup_groups: dict[str, str] = {}
    profile_dup_groups: dict[str, str] = {}

    for row in _iter_rows(path):
        side = str(row["side"]).strip()
        entity_id = str(row["entity_id"]).strip()
        split = str(row["split"]).strip()
        dup_group = str(row["duplicate_group_id"]).strip()
        if side not in ALLOWED_SIDES:
            raise ValueError(f"Invalid side {side!r} in {path}")
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid split {split!r} in {path}")
        if not entity_id:
            raise ValueError(f"Blank entity_id in {path}")

        target_splits = job_splits if side == "job" else profile_splits
        target_groups = job_dup_groups if side == "job" else profile_dup_groups
        if entity_id in target_splits:
            if target_splits[entity_id] != split:
                raise SplitLeakageError(
                    f"Conflicting splits for {side} {entity_id!r}: "
                    f"{target_splits[entity_id]!r} vs {split!r}"
                )
            continue
        target_splits[entity_id] = split
        target_groups[entity_id] = dup_group or entity_id

    manifest = SplitManifest(
        job_splits=job_splits,
        profile_splits=profile_splits,
        job_dup_groups=job_dup_groups,
        profile_dup_groups=profile_dup_groups,
        source_sha256=file_sha256(path),
    )
    manifest.validate_duplicate_isolation()
    return manifest


def load_retrieval_runs(path: Path) -> list[RetrievalRecord]:
    """Load shared-contract retrieval results (CSV or JSONL)."""
    path = Path(path)
    records: list[RetrievalRecord] = []
    for row in _iter_rows(path):
        direction = str(row["direction"]).strip()
        if direction not in ALLOWED_DIRECTIONS:
            raise ValueError(f"Invalid retrieval direction {direction!r}")
        split = str(row["split"]).strip()
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid retrieval split {split!r}")
        rank = int(row["rank"])
        if rank < 1:
            raise ValueError(f"Retrieval rank must be one-based (>=1), got {rank}")
        records.append(
            RetrievalRecord(
                direction=direction,
                query_id=str(row["query_id"]).strip(),
                target_id=str(row["target_id"]).strip(),
                method=str(row["method"]).strip(),
                rank=rank,
                score=float(row["score"]),
                split=split,
            )
        )
    return records


def load_judging_pool(path: Path) -> list[JudgingPoolEntry]:
    """Load shared-contract judging pool (CSV or JSONL)."""
    path = Path(path)
    entries: list[JudgingPoolEntry] = []
    for row in _iter_rows(path):
        raw_sources = row.get("sources")
        if isinstance(raw_sources, str):
            sources = json.loads(raw_sources) if raw_sources.strip() else []
        elif isinstance(raw_sources, list):
            sources = raw_sources
        else:
            sources = []
        split = str(row["split"]).strip()
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid judging pool split {split!r}")
        entries.append(
            JudgingPoolEntry(
                job_id=str(row["job_id"]).strip(),
                profile_id=str(row["profile_id"]).strip(),
                split=split,
                sources=sources,
            )
        )
    return entries


def load_directional_labels(
    path: Path,
    *,
    split_manifest: SplitManifest | None = None,
    allow_historical_cv_id_alias: bool = False,
) -> list[DirectionalLabel]:
    """Load shared-contract directional labels, enforcing unique pairs and strict unknown masking.

    If `split_manifest` is provided, verifies every pair's declared split against the
    most restrictive split implied by `(job_id, profile_id)`.
    """
    path = Path(path)
    seen: dict[tuple[str, str], DirectionalLabel] = {}
    labels: list[DirectionalLabel] = []

    for row in _iter_rows(path):
        job_id = str(row["job_id"]).strip()
        raw_profile = row.get("profile_id")
        if raw_profile is None and allow_historical_cv_id_alias:
            raw_profile = row.get("cv_id")
        if raw_profile is None or not str(raw_profile).strip():
            raise ValueError(f"Missing profile_id in directional label row: {row}")
        profile_id = str(raw_profile).strip()

        raw_split = str(row.get("split", "")).strip()
        if raw_split == "valid":
            raw_split = "validation"
        if raw_split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid label split {raw_split!r} for pair ({job_id}, {profile_id})")

        if "candidate_label" in row or "employer_label" in row:
            cand_label = parse_optional_binary_label(row.get("candidate_label"))
            emp_label = parse_optional_binary_label(row.get("employer_label"))
        elif allow_historical_cv_id_alias and "label" in row:
            # Historical Workbook 2 export: employer-side qualification judgment only.
            cand_label = None
            emp_label = parse_optional_binary_label(row.get("label"))
        else:
            raise ValueError(
                f"Directional label row missing candidate_label/employer_label: {row}"
            )

        raw_ev = row.get("evidence")
        if isinstance(raw_ev, str):
            evidence = json.loads(raw_ev) if raw_ev.strip() else {}
        elif isinstance(raw_ev, dict):
            evidence = raw_ev
        else:
            evidence = {}

        if split_manifest is not None:
            expected_split = split_manifest.pair_split(job_id, profile_id)
            if raw_split != expected_split:
                raise SplitLeakageError(
                    f"Pair ({job_id}, {profile_id}) declares split={raw_split!r}, "
                    f"but manifest requires {expected_split!r}"
                )

        item = DirectionalLabel(
            job_id=job_id,
            profile_id=profile_id,
            split=raw_split,
            candidate_label=cand_label,
            employer_label=emp_label,
            evidence=evidence,
            rubric_version=str(row.get("rubric_version") or ""),
            label_source=str(row.get("label_source") or ""),
            provenance_pair_id=(
                str(row["pair_id"]).strip() if row.get("pair_id") not in (None, "") else None
            ),
        )
        if item.pair_key in seen:
            raise SplitLeakageError(f"Duplicate directional label for pair {item.pair_key}")
        seen[item.pair_key] = item
        labels.append(item)

    return labels


def assert_no_split_leakage(
    split_manifest: SplitManifest,
    train_labels: Iterable[DirectionalLabel],
    eval_labels: Iterable[DirectionalLabel] = (),
    graph_edge_pairs: Iterable[tuple[str, str]] = (),
    *,
    eval_split: str | None = None,
) -> None:
    """Verify strict split isolation across manifest, training labels, graph edges, and eval."""
    split_manifest.validate_duplicate_isolation()

    train_pairs: set[tuple[str, str]] = set()
    for lbl in train_labels:
        derived = split_manifest.pair_split(lbl.job_id, lbl.profile_id)
        if derived != "train" or lbl.split != "train":
            raise SplitLeakageError(
                f"Non-train pair ({lbl.job_id}, {lbl.profile_id}) with derived={derived!r}, "
                f"declared={lbl.split!r} entered training labels"
            )
        train_pairs.add(lbl.pair_key)

    for job_id, profile_id in graph_edge_pairs:
        js = split_manifest.get_split("job", job_id)
        ps = split_manifest.get_split("profile", profile_id)
        if js != "train" or ps != "train":
            raise SplitLeakageError(
                f"Held-out or non-train endpoint in training graph edge: "
                f"job={job_id!r} ({js!r}), profile={profile_id!r} ({ps!r})"
            )

    for lbl in eval_labels:
        derived = split_manifest.pair_split(lbl.job_id, lbl.profile_id)
        if derived == "historical":
            raise SplitLeakageError(
                f"Historical pair ({lbl.job_id}, {lbl.profile_id}) entered fresh evaluation"
            )
        if eval_split is not None and derived != eval_split:
            raise SplitLeakageError(
                f"Evaluation pair ({lbl.job_id}, {lbl.profile_id}) has derived split={derived!r}, "
                f"expected {eval_split!r}"
            )
        if lbl.pair_key in train_pairs:
            raise SplitLeakageError(
                f"Pair ({lbl.job_id}, {lbl.profile_id}) appears in both train and eval"
            )


def write_model_scores(path: Path, records: Iterable[ModelScoreRecord]) -> Path:
    """Write shared-contract model scores CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "job_id",
        "profile_id",
        "candidate_score",
        "employer_score",
        "model",
        "checkpoint_id",
        "split",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "job_id": rec.job_id,
                    "profile_id": rec.profile_id,
                    "candidate_score": (
                        "" if rec.candidate_score is None else f"{rec.candidate_score:.8f}"
                    ),
                    "employer_score": (
                        "" if rec.employer_score is None else f"{rec.employer_score:.8f}"
                    ),
                    "model": rec.model,
                    "checkpoint_id": rec.checkpoint_id,
                    "split": rec.split,
                }
            )
    return path
