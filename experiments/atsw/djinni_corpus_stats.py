"""ESCO surface matching and local alternation statistics from Djinni jobs only.

No résumé inputs are accepted. All counts are document frequencies. Exact surface
matching is an approximation, not validation of skill semantics or requirements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq

JOB_SHA256 = "71dddaf0d9660f34ddf946953b67f54f1e7d60e22dcf9a4b8139b6378b18aab9"
SKILLS_SHA256 = "94a8c542e0a739b05f3ce9938737dcc0b92a97d1f7fe593e35d905b293967937"
STOP = frozenset(
    (
        "a an and or the for with to of in on at by as is it be do if go no us we me you "
        "he she they your our my one two how can get use work working job jobs role "
        "company team skills experience knowledge support good strong ability required "
        "requirements software technology technical development developer engineer project "
        "management business systems tools data system service services using "
        "including must preferred"
    ).split()
)
SHORT = frozenset({"c", "r"})
# Curated Stage-U tech concepts genuinely absent from ESCO v1.2.1 (never overrides ESCO).
OOV_TECH_LEXICON: dict[str, tuple[str, ...]] = {
    "oov:pytorch": ("pytorch",),
    "oov:tensorflow": ("tensorflow",),
    "oov:keras": ("keras",),
    "oov:scikit_learn": ("scikit-learn", "sklearn"),
    "oov:react": ("react", "reactjs", "react.js"),
    "oov:vue": ("vue", "vuejs", "vue.js"),
    "oov:angular": ("angular", "angularjs"),
    "oov:nextjs": ("next.js", "nextjs"),
    "oov:nodejs": ("node.js", "nodejs"),
    "oov:fastapi": ("fastapi",),
    "oov:django": ("django",),
    "oov:flask": ("flask",),
    "oov:docker": ("docker",),
    "oov:kubernetes": ("kubernetes", "k8s"),
    "oov:terraform": ("terraform",),
    "oov:ansible": ("ansible",),
    "oov:aws": ("aws", "amazon web services"),
    "oov:gcp": ("gcp", "google cloud platform", "google cloud"),
    "oov:azure": ("azure", "microsoft azure"),
    "oov:graphql": ("graphql",),
    "oov:kafka": ("kafka", "apache kafka"),
    "oov:rabbitmq": ("rabbitmq",),
    "oov:airflow": ("airflow", "apache airflow"),
    "oov:dbt": ("dbt",),
    "oov:spark": ("apache spark", "pyspark"),
    "oov:redis": ("redis",),
    "oov:mongodb": ("mongodb",),
    "oov:elasticsearch": ("elasticsearch",),
    "oov:linux": ("linux",),
    "oov:spring_boot": ("spring boot",),
    "oov:dotnet": (".net", "dotnet", "asp.net"),
    "oov:golang": ("golang",),
    "oov:rust": ("rust",),
    "oov:kotlin": ("kotlin",),
    "oov:swift": ("swift",),
    "oov:flutter": ("flutter",),
    "oov:react_native": ("react native",),
    "oov:jenkins": ("jenkins",),
    "oov:gitlab": ("gitlab",),
    "oov:prometheus": ("prometheus",),
    "oov:grafana": ("grafana",),
}
TECH_CONTEXT = re.compile(
    r"\b(?:programming|language|developer|development|software|coding|engineer|code|"
    r"statistics|statistical|data science)\b",
    re.I,
)
CONNECTORS = re.compile(r"^(?:\s*(?:[,/|&+]|\bor\b|\band\b|\bwith\b)\s*)+$", re.I)
OR_TOKEN = re.compile(r"\bor\b|[/|]", re.I)
REQUIREMENT_HEADER = re.compile(
    r"\b(?:requirements?|qualifications?|must.haves?|your skills|what you(?:'ll| will)? need)\s*:",
    re.I,
)
SECTION_END = re.compile(
    r"\b(?:responsibilities|what you will do|what we offer|we offer|benefits|"
    r"about us|about the company|nice to have|our offer)\s*:",
    re.I,
)
REQUIREMENT_CUE = re.compile(
    r"\b(?:requir\w*|qualifications?|experience|proficien\w*|skills?|knowledge|"
    r"must|familiar\w*|expertise|ability|minimum|at least)\b",
    re.I,
)
CLAUSE_END = re.compile(r"(?<=[.!?])\s+|[\n;]")
OR_SIMILAR = re.compile(
    r"\s*\(\s*or\s+(?:similar|equivalent)(?:\s*/\s*(?:similar|equivalent))?(?:\s+(?:to|such\s+as))?\s*$",
    re.I,
)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(text):
    return (
        unicodedata.normalize("NFKC", str(text or ""))
        .casefold()
        .replace("–", "-")
        .replace("—", "-")
        .replace("’", "'")
    )


def load_skills(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aliases(skills, *, include_oov_lexicon: bool = False):
    """Resolve only unambiguous exact ESCO surfaces; exact preferred label wins.

    Ambiguous aliases are excluded instead of assigning multiple unrelated skills.
    When ``include_oov_lexicon=True``, curated Stage-U software terms that have no exact ESCO
    surface are added under ``oov:<slug>`` identifiers without overriding any ESCO concept.
    """
    choices = defaultdict(set)
    preferred = defaultdict(set)
    for row in skills:
        uri = row["uri"]
        for label in [row.get("preferred_label", ""), *(row.get("alt_labels") or [])]:
            label = clean(label).strip()
            if not label or label in STOP or (len(label) < 2 and label not in SHORT):
                continue
            choices[label].add(uri)
        label = clean(row.get("preferred_label", "")).strip()
        if label:
            preferred[label].add(uri)
    resolved = {}
    ambiguous = 0
    for label, uris in choices.items():
        exact = preferred.get(label, set())
        if len(exact) == 1:
            resolved[label] = next(iter(exact))
        elif len(uris) == 1:
            resolved[label] = next(iter(uris))
        else:
            ambiguous += 1
    if include_oov_lexicon:
        for oov_uri, forms in sorted(OOV_TECH_LEXICON.items()):
            for form in forms:
                key = clean(form).strip()
                if key and key not in resolved and key not in choices:
                    resolved[key] = oov_uri
    return resolved, ambiguous


class PhraseMatcher:
    """Deterministic Aho-Corasick automaton over case-normalized ESCO surfaces."""

    def __init__(self, surfaces):
        self.next = [{}]
        self.fail = [0]
        self.output = [[]]
        for phrase, uri in sorted(surfaces.items()):
            state = 0
            for c in phrase:
                nxt = self.next[state].get(c)
                if nxt is None:
                    nxt = len(self.next)
                    self.next[state][c] = nxt
                    self.next.append({})
                    self.fail.append(0)
                    self.output.append([])
                state = nxt
            self.output[state].append((phrase, uri))
        q = deque(self.next[0].values())
        while q:
            state = q.popleft()
            for ch, nxt in self.next[state].items():
                q.append(nxt)
                f = self.fail[state]
                while f and ch not in self.next[f]:
                    f = self.fail[f]
                self.fail[nxt] = self.next[f].get(ch, 0)
                self.output[nxt].extend(self.output[self.fail[nxt]])

    def find(self, text):
        text = clean(text)
        state = 0
        results = []
        for pos, ch in enumerate(text):
            while state and ch not in self.next[state]:
                state = self.fail[state]
            state = self.next[state].get(ch, 0)
            for phrase, uri in self.output[state]:
                start = pos - len(phrase) + 1
                end = pos + 1
                if start and (text[start - 1].isalnum() or text[start - 1] == "_"):
                    continue
                if end < len(text) and (
                    text[end].isalnum()
                    or text[end] == "_"
                    or (phrase in SHORT and text[end] in "+#")
                ):
                    continue
                if phrase in SHORT and not TECH_CONTEXT.search(
                    text[max(0, start - 70) : min(len(text), end + 70)]
                ):
                    continue
                results.append((start, end, uri, phrase))
        # Keep longest non-overlapping match, to avoid nested alias double-counts.
        accepted = []
        last_end = -1
        for match in sorted(results, key=lambda x: (x[0], -(x[1] - x[0]), x[2])):
            if match[0] >= last_end:
                accepted.append(match)
                last_end = match[1]
        return accepted


def pair_key(a, b):
    return (a, b) if a < b else (b, a)


def extract_pairs(text, matches):
    """Find explicit local OR/AND groups; all other document co-mentions are AND.

    Bare '(or similar)' does not identify a second ESCO skill and creates no pair.
    A pair appearing in any disjunction is excluded from conjunction for that job.
    """
    norm = clean(text)
    ors = set()
    # Adjacent matched surfaces connect only through a local connector; sentence
    # punctuation/text terminates groups. A serial comma participates in OR lists.
    groups = []
    group = []
    for match in matches:
        if not group:
            group = [match]
            continue
        between = norm[group[-1][1] : match[0]]
        if (
            len(between) <= 50
            and "\n" not in between
            and (CONNECTORS.fullmatch(between) or OR_SIMILAR.fullmatch(between))
        ):
            group.append(match)
        else:
            if len(group) > 1:
                groups.append(group)
            group = [match]
    if len(group) > 1:
        groups.append(group)
    for group in groups:
        # Split strong conjunctions; ordinary commas may precede a final OR.
        parts = [[group[0]]]
        for prev, cur in zip(group, group[1:], strict=False):
            between = norm[prev[1] : cur[0]]
            if re.search(r"\b(?:and|with)\b|[&+]", between, re.I):
                parts.append([cur])
            else:
                parts[-1].append(cur)
        for part in parts:
            if len(part) > 1 and OR_TOKEN.search(norm[part[0][1] : part[-1][0]]):
                ors.update(
                    pair_key(a[2], b[2]) for a, b in itertools.combinations(part, 2) if a[2] != b[2]
                )
    # Unknown intervening alternatives must not become conjunctive co-mentions.
    # These local gaps may conservatively exclude ambiguous examples from AND.
    for left, right in zip(matches, matches[1:], strict=False):
        between = norm[left[1] : right[0]]
        if (
            left[2] != right[2]
            and len(between) <= 100
            and OR_TOKEN.search(between)
            and not re.search(r"[\n;.!?]|\b(?:and|with)\b|[&+]", between, re.I)
        ):
            ors.add(pair_key(left[2], right[2]))
    allskills = sorted({m[2] for m in matches})
    allpairs = set(itertools.combinations(allskills, 2))
    return ors, allpairs - ors


def requirement_alternatives(text, matches):
    """Only count OR in explicit requirement sections or cue-bearing clauses.

    This is a conservative rule-based approximation, not a validated parser.
    ORs elsewhere still exclude a pair from conjunctive counts.
    """
    norm = clean(text)
    spans = []
    for header in REQUIREMENT_HEADER.finditer(norm):
        end = SECTION_END.search(norm, header.end())
        spans.append((header.end(), end.start() if end else len(norm)))
    start = 0
    for boundary in CLAUSE_END.finditer(norm):
        end = boundary.start()
        if REQUIREMENT_CUE.search(norm[start:end]):
            spans.append((start, end))
        start = boundary.end()
    if REQUIREMENT_CUE.search(norm[start:]):
        spans.append((start, len(norm)))
    result = set()
    for start, end in spans:
        selected = [match for match in matches if start <= match[0] and match[1] <= end]
        if len(selected) > 1:
            alternatives, _ = extract_pairs(norm, selected)
            result.update(alternatives)
    return result


def read_ids(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text())
        return set(value if isinstance(value, list) else value.keys())
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not ({"job_id", "entity_id", "id"} & set(reader.fieldnames)):
            raise ValueError("ID CSV needs job_id, entity_id or id")
        return {
            row.get("job_id") or row.get("entity_id") or row.get("id")
            for row in reader
            if not row.get("side") or row["side"] == "job"
        }


def split_exclusions(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"side", "entity_id", "split"} <= set(rows[0]):
        raise ValueError("invalid split manifest")
    jobs = [r for r in rows if r["side"] == "job"]
    ids = [r["entity_id"] for r in jobs]
    if not jobs or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("missing or duplicate job IDs in split")
    if any(r["split"] not in {"train", "validation", "test", "historical"} for r in jobs):
        raise ValueError("unknown job split")
    return {r["entity_id"] for r in jobs if r["split"] in {"test", "historical"}}, set(ids)


def effective_split_exclusions(selected, canonical=None):
    """Never allow an alternate split to re-admit canonical sealed/historical jobs."""
    excluded, known = split_exclusions(selected)
    if canonical is not None and Path(canonical).exists():
        canonical_excluded, canonical_known = split_exclusions(canonical)
        if known != canonical_known:
            raise ValueError("alternate split job IDs differ from canonical split")
        excluded |= canonical_excluded
    return excluded, known


def role_bucket(position, keyword):
    def part(value):
        return re.sub(r"\s+", " ", re.sub(r"[^\w+#.]", " ", clean(value))).strip()[:100]

    return (part(position) or "unknown") + " | " + (part(keyword) or "unknown")


def collect(jobs, matcher, excluded, allowed=None, max_jobs=None, known_ids=None):
    counts = Counter()
    roles = Counter()
    ors = Counter()
    ands = Counter()
    seen = set()
    processed = []
    skipped = Counter()
    start = time.monotonic()
    parquet = pq.ParquetFile(jobs)
    for batch in parquet.iter_batches(
        batch_size=512, columns=["id", "Position", "Long Description", "Primary Keyword"]
    ):
        for row in batch.to_pylist():
            ident = row["id"]
            if not ident or ident in seen:
                raise ValueError("missing or duplicate job ID")
            seen.add(ident)
            if known_ids is not None and ident not in known_ids:
                raise ValueError("job ID absent from frozen split")
            if ident in excluded:
                skipped["excluded"] += 1
                continue
            if allowed is not None and ident not in allowed:
                skipped["not_allowed"] += 1
                continue
            text = row["Long Description"] or ""
            if not text.strip():
                skipped["blank_description"] += 1
                continue
            if max_jobs is not None and len(processed) >= max_jobs:
                break
            processed.append(ident)
            found = matcher.find(text)
            skills = {m[2] for m in found}
            counts.update(skills)
            role = role_bucket(row["Position"], row["Primary Keyword"])
            roles.update((uri, role) for uri in skills)
            _, conj = extract_pairs(text, found)
            disj = requirement_alternatives(text, found)
            ors.update(disj)
            ands.update(conj - disj)
        if max_jobs is not None and len(processed) >= max_jobs:
            break
    if max_jobs is None and known_ids is not None and seen != known_ids:
        raise ValueError("frozen split contains IDs missing from the pinned job corpus")
    return {
        "schema_version": "atsw.djinni_stats.v1",
        "n_jobs": len(processed),
        "counts_by_uri": dict(sorted(counts.items())),
        "role_counts": [[uri, role, n] for (uri, role), n in sorted(roles.items())],
        "pairs": [[a, b, ors[a, b], ands[a, b]] for a, b in sorted(ors.keys() | ands.keys())],
        "skipped": dict(skipped),
        "seen_job_ids": len(seen),
        "processed_ids_sha256": hashlib.sha256("\n".join(sorted(processed)).encode()).hexdigest(),
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--skills", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    workspace = Path(__file__).resolve().parents[4]
    default = workspace / "research/2026-12-02/dpgnn/retrieval_artifacts_v3/split_manifest.csv"
    parser.add_argument(
        "--split-manifest", type=Path, default=default if default.exists() else None
    )
    parser.add_argument("--exclude-job-ids", type=Path)
    parser.add_argument("--allowed-job-ids", type=Path)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument(
        "--include-oov-lexicon",
        action="store_true",
        help="Include curated Stage-U software tech terms absent from ESCO v1.2.1",
    )
    args = parser.parse_args()
    if args.max_jobs is not None and args.max_jobs <= 0:
        parser.error("--max-jobs must be positive")
    if sha256(args.jobs) != JOB_SHA256:
        raise ValueError("pinned Djinni jobs checksum mismatch")
    if sha256(args.skills) != SKILLS_SHA256:
        raise ValueError("ESCO v1.2.1 skills checksum mismatch")
    if args.split_manifest is None:
        parser.error("a frozen split manifest is required to verify test exclusion")
    excludes, known = effective_split_exclusions(args.split_manifest, default)
    if args.exclude_job_ids:
        excludes |= read_ids(args.exclude_job_ids)
    allowed = read_ids(args.allowed_job_ids) if args.allowed_job_ids else None
    if allowed is not None and not allowed:
        raise ValueError("allowed job IDs are empty")
    skills = load_skills(args.skills)
    surface, ambiguous = aliases(skills, include_oov_lexicon=args.include_oov_lexicon)
    matcher = PhraseMatcher(surface)
    stats = collect(args.jobs, matcher, excludes, allowed, args.max_jobs, known)
    stats["provenance"] = {
        "jobs_sha256": sha256(args.jobs),
        "esco_skills_sha256": sha256(args.skills),
        "split_sha256": sha256(args.split_manifest),
        "canonical_split_sha256": sha256(default) if default.exists() else None,
        "exclude_ids_sha256": sha256(args.exclude_job_ids) if args.exclude_job_ids else None,
        "allowed_ids_sha256": sha256(args.allowed_job_ids) if args.allowed_job_ids else None,
        "excludes_test_and_historical": bool(args.split_manifest),
        "allowlist_supplied": allowed is not None,
        "include_oov_lexicon": bool(args.include_oov_lexicon),
        "alias_count": len(surface),
        "ambiguous_aliases_excluded": ambiguous,
        "rule": (
            "job document frequencies; OR requires an explicit requirement header or cue-bearing "
            "clause; global co-mentions exclude any detected OR pair; no resume text"
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "djinni_skill_counts.json").write_text(
        json.dumps(stats["counts_by_uri"], sort_keys=True) + "\n"
    )
    (args.output / "djinni_corpus_stats.json").write_text(
        json.dumps(stats, sort_keys=True, separators=(",", ":")) + "\n"
    )
    print(
        json.dumps(
            {
                "n_jobs": stats["n_jobs"],
                "seen": stats["seen_job_ids"],
                "skipped": stats["skipped"],
                "matched_skills": len(stats["counts_by_uri"]),
                "role_rows": len(stats["role_counts"]),
                "pairs": len(stats["pairs"]),
                "seconds": stats["elapsed_seconds"],
                "split_applied": bool(args.split_manifest),
            }
        )
    )


if __name__ == "__main__":
    main()
