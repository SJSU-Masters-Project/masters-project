"""Frozen run-bundle reader (replay only; NOT an engine and NOT a live scorer).

Reads the canonical ``rescored3`` U/T configuration runs of the frozen study bundle:

* ``main``        Qwen/Qwen3-14B-AWQ, 540 pairs
* ``sensitivity`` microsoft/phi-4, 200 pairs (a subset of main540)

Guarantees
----------
* Every output is ``execution_mode: "frozen"``. Frozen replay is never new inference and must
  never be presented as support for a newly edited source.
* Manifest hashes are verified before any table is exposed (``BundleIntegrityError`` otherwise).
* Native Djinni ids (``job_id`` / ``profile_id``) are preserved verbatim and never mixed with
  portal ObjectIds.
* ``NaN`` scores mean *unscorable* and are returned as ``None`` with status ``unscorable``;
  they are never converted to zero and never counted as "does not advance".
* Only the files listed in the run manifest are opened. Prompt/reply logs (``llm_calls.jsonl``),
  restricted model labels and verdict files are never touched (``touched_files`` records this).
* Aggregates and provenance never contain pair texts, quotes, prompts or replies.
* Raw resolution/inference rows may be returned *privately* for downstream audits, always flagged
  ``validated: False``: a historical quote is not validated source evidence for any current
  document, and accepted quote spans do not prove semantic support.
* The bundle holds no raw requirement/source text and no scorer, so a per-requirement
  contribution reconstruction is reported as unavailable instead of being fabricated.

Requires ``pyarrow`` (imported lazily). Python 3.12 ML interpreter + the offline review deps
directory on PYTHONPATH works; no pandas is needed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

EXECUTION_MODE = "frozen"
CONFIGS = ("B", "BU", "BT", "BTU")
SCORE_COLUMNS = {c: f"score_{c}" for c in CONFIGS}
THRESHOLD = 0.25  # study design constant (screening threshold), not a calibrated probability
RESCORED_REL = Path("outputs") / "withheld" / "rescored3"

# Pins that identify the two canonical runs inside the bundle (manifest facts, not tuning).
ROLE_PINS = {
    "main": {
        "model": "Qwen/Qwen3-14B-AWQ",
        "source_run": "configurations-main-20261103T115953.965316Z",
        "pairs": 540,
    },
    "sensitivity": {
        "model": "microsoft/phi-4",
        "source_run": "configurations-main-20261103T143429.799201Z",
        "pairs": 200,
    },
}
REQUIRED_OUTPUTS = ("scores.parquet", "summary.json")
TABLES = ("scores.parquet", "resolutions.parquet", "inferences.parquet")
# Never opened, by construction. The reader only follows paths named in a run manifest.
FORBIDDEN_FRAGMENTS = ("llm_calls", "model-labels", "restricted", "verdict", "adjudication")


class BundleError(Exception):
    """Stable, content-free error for bundle problems."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


class BundleIntegrityError(BundleError):
    pass


def _pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BundleError(
            "pyarrow_unavailable",
            "install/point PYTHONPATH at pyarrow (python3.12 ML interpreter)",
        ) from exc
    return pq


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _is_nan(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


@dataclass(frozen=True)
class FrozenPair:
    """One frozen pair. Ids are NATIVE Djinni ids. configs[c] = {status, score, advances}."""

    job_id: str
    profile_id: str
    in_category: bool
    nested: bool
    configs: dict
    execution_mode: str = EXECUTION_MODE
    id_kind: str = "native_djinni"

    def score_tuple(self) -> tuple:
        return tuple(self.configs[c]["score"] for c in CONFIGS)


def config_entry(score) -> dict:
    """NaN/None -> unscorable (score/advances null). Never zero."""
    if _is_nan(score):
        return {"status": "unscorable", "score": None, "advances": None}
    s = float(score)
    return {"status": "ready", "score": s, "advances": s >= THRESHOLD}


class FrozenBundle:
    """A bundle root. ``touched_files`` lists every file this object has opened."""

    def __init__(self, root):
        self.root = Path(root)
        self.rescored_dir = self.root / RESCORED_REL
        self.touched_files: list[str] = []
        if not self.rescored_dir.is_dir():
            raise BundleError("bundle_layout_missing", "outputs/withheld/rescored3 not found")

    def _open_guard(self, path: Path) -> Path:
        rel = str(path.relative_to(self.root)).lower()
        if any(f in rel for f in FORBIDDEN_FRAGMENTS):
            raise BundleError("forbidden_file", "refusing to open prompt logs or restricted files")
        self.touched_files.append(rel)
        return path

    def _read_json(self, path: Path) -> dict:
        with self._open_guard(path).open(encoding="utf-8") as fh:
            return json.load(fh)

    def roles(self) -> tuple:
        return tuple(ROLE_PINS)

    def run(self, role: str) -> FrozenRun:
        if role not in ROLE_PINS:
            raise BundleError("unknown_role", f"role must be one of {sorted(ROLE_PINS)}")
        pin = ROLE_PINS[role]
        found = []
        for d in sorted(p for p in self.rescored_dir.iterdir() if p.is_dir()):
            mpath = d / "manifest.json"
            if not mpath.is_file() or not d.name.startswith("configurations-main-"):
                continue
            manifest = self._read_json(mpath)
            cfg = manifest.get("config") or {}
            if cfg.get("source_run") == pin["source_run"] and cfg.get("model") == pin["model"]:
                found.append((d, manifest))
        if len(found) != 1:
            raise BundleError("canonical_run_not_unique", f"{role}: found {len(found)} manifests")
        d, manifest = found[0]
        missing = [f for f in REQUIRED_OUTPUTS if f not in (manifest.get("outputs") or {})]
        if missing:
            raise BundleError("manifest_incomplete", f"missing output hashes: {missing}")
        return FrozenRun(self, role, d, manifest)


@dataclass
class FrozenRun:
    bundle: FrozenBundle
    role: str
    directory: Path
    manifest: dict
    _verified: dict = field(default_factory=dict, repr=False)
    _pairs: list | None = field(default=None, repr=False)

    execution_mode = EXECUTION_MODE

    # ---------------------------------------------------------------- integrity
    def verify(self, files=None, *, raise_on_mismatch=True) -> dict:
        """SHA-256 of manifest-listed outputs vs the recorded hashes. Cached per file."""
        outputs = self.manifest["outputs"]
        result = {}
        for name in files or sorted(outputs):
            if name not in outputs:
                raise BundleError("not_in_manifest", name)
            path = self.bundle._open_guard(self.directory / name)
            if name not in self._verified:
                actual = sha256_file(path) if path.is_file() else None
                self._verified[name] = (outputs[name], actual)
            expected, actual = self._verified[name]
            result[name] = {"expected": expected, "actual": actual, "ok": expected == actual}
        bad = [n for n, r in result.items() if not r["ok"]]
        if bad and raise_on_mismatch:
            raise BundleIntegrityError("manifest_hash_mismatch", ", ".join(bad))
        return result

    # --------------------------------------------------------------- provenance
    def provenance(self) -> dict:
        """Sanitised version provenance: no pair content, no host/file paths."""
        m, cfg = self.manifest, self.manifest.get("config", {})
        git = m.get("git") or {}
        return {
            "execution_mode": EXECUTION_MODE,
            "role": self.role,
            "run": self.directory.name,
            "source_run": cfg.get("source_run"),
            "base_run": cfg.get("base_run"),
            "model": cfg.get("model"),
            "linker_threshold": cfg.get("threshold"),
            "occupation_threshold": cfg.get("occupation_threshold"),
            "omega": cfg.get("omega"),
            "passage_candidates": cfg.get("passage_candidates"),
            "seed": m.get("seed"),
            "sample_file": Path(cfg["pairs_file"]).name if cfg.get("pairs_file") else None,
            "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty"),
            "git_diff_sha256": git.get("diff_sha256"),
            "data_lock_sha256": m.get("data_lock_sha256"),
            "packages": dict(m.get("packages") or {}),
            "python": m.get("python"),
            "started_utc": m.get("started_utc"),
            "finished_utc": m.get("finished_utc"),
            "output_sha256": dict(m.get("outputs") or {}),
            "limitations": [
                "frozen replay: not new inference and not valid for any edited source",
                "git.dirty may be true: the producing tree is not claimed byte-identical",
                "model labels are not human ground truth",
            ],
        }

    def summary(self) -> dict:
        self.verify(["summary.json"])
        return self.bundle._read_json(self.directory / "summary.json")

    # ------------------------------------------------------------------- tables
    def _table(self, name: str, columns=None):
        if name not in TABLES:
            raise BundleError("not_a_bundle_table", name)
        self.verify([name])
        pq = _pyarrow()
        return pq.read_table(self.directory / name, columns=columns)

    def pairs(self) -> list[FrozenPair]:
        """All scored pairs (hash-verified). Native ids; NaN -> unscorable, never zero."""
        if self._pairs is None:
            table = self._table("scores.parquet")
            need = {"job_id", "profile_id", "in_category", "nested", *SCORE_COLUMNS.values()}
            if not need <= set(table.schema.names):
                raise BundleError("scores_schema_mismatch", sorted(need - set(table.schema.names)))
            cols = {n: table.column(n).to_pylist() for n in table.schema.names}
            out = []
            for i in range(table.num_rows):
                out.append(
                    FrozenPair(
                        job_id=str(cols["job_id"][i]),
                        profile_id=str(cols["profile_id"][i]),
                        in_category=bool(cols["in_category"][i]),
                        nested=bool(cols["nested"][i]),
                        configs={c: config_entry(cols[SCORE_COLUMNS[c]][i]) for c in CONFIGS},
                    )
                )
            self._pairs = out
        return list(self._pairs)

    def score_tuples(self) -> list[tuple]:
        """(job_id, profile_id, B, BU, BT, BTU) with None for unscorable."""
        return [(p.job_id, p.profile_id, *p.score_tuple()) for p in self.pairs()]

    def lookup(self, job_id: str, profile_id: str) -> FrozenPair | None:
        for p in self.pairs():
            if p.job_id == job_id and p.profile_id == profile_id:
                return p
        return None

    # ---------------------------------------------------------------- aggregates
    def counts(self) -> dict:
        ps = self.pairs()
        per = {}
        for c in CONFIGS:
            vals = [p.configs[c] for p in ps]
            ready = [v["score"] for v in vals if v["status"] == "ready"]
            per[c] = {
                "unscorable": sum(v["status"] == "unscorable" for v in vals),
                "ready": len(ready),
                "zero_scores": sum(s == 0.0 for s in ready),
                "advancing": sum(s >= THRESHOLD for s in ready),
                "mean_ready": (sum(ready) / len(ready)) if ready else None,
            }
        return {
            "execution_mode": EXECUTION_MODE,
            "pairs": len(ps),
            "unique_jobs": len({p.job_id for p in ps}),
            "unique_profiles": len({p.profile_id for p in ps}),
            "in_category_true": sum(p.in_category for p in ps),
            "in_category_false": sum(not p.in_category for p in ps),
            "nested_true": sum(p.nested for p in ps),
            "rows_all_unscorable": sum(
                all(p.configs[c]["status"] == "unscorable" for c in CONFIGS) for p in ps
            ),
            "per_configuration": per,
            "advance_threshold": THRESHOLD,
        }

    def invariants(self, tol: float = 1e-12) -> dict:
        """Recheck the structural invariants. Pure recomputation; no expected-value pinning."""
        ps = self.pairs()
        pin = ROLE_PINS[self.role]
        checks = {}

        def add(name, ok, detail=None):
            checks[name] = {"ok": bool(ok), "detail": detail}

        add("pair_count_matches_pin", len(ps) == pin["pairs"], {"pairs": len(ps)})
        keys = [(p.job_id, p.profile_id) for p in ps]
        add("unique_pair_keys", len(keys) == len(set(keys)))
        add("all_nested_flag_true", all(p.nested for p in ps))
        partial = [
            p
            for p in ps
            if 0 < sum(p.configs[c]["status"] == "unscorable" for c in CONFIGS) < len(CONFIGS)
        ]
        add("nan_is_all_or_none_per_row", not partial, {"partial_nan_rows": len(partial)})

        def leq(a, b):
            return a is None or b is None or a <= b + tol

        mono = [
            p
            for p in ps
            if not (
                leq(p.configs["B"]["score"], p.configs["BU"]["score"])
                and leq(p.configs["B"]["score"], p.configs["BT"]["score"])
                and leq(p.configs["BU"]["score"], p.configs["BTU"]["score"])
                and leq(p.configs["BT"]["score"], p.configs["BTU"]["score"])
            )
        ]
        add("monotone_B<=BU,BT<=BTU", not mono, {"violations": len(mono)})
        bad_range = [
            p
            for p in ps
            for c in CONFIGS
            if p.configs[c]["score"] is not None and not 0.0 <= p.configs[c]["score"] <= 1.0
        ]
        add("scores_in_unit_interval", not bad_range, {"violations": len(bad_range)})
        summ = self.summary()
        add("summary_pairs_matches", summ.get("pairs") == len(ps), {"summary": summ.get("pairs")})
        add(
            "summary_nesting_violations_recomputed",
            summ.get("nesting_violations") == len(mono),
            {"summary": summ.get("nesting_violations"), "recomputed": len(mono)},
        )
        add("summary_source_run_matches_pin", summ.get("source_run") == pin["source_run"])
        return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}

    # ------------------------------------------- raw records (private, unvalidated)
    def raw_resolutions(self, columns=None) -> list[dict]:
        """PRIVATE. U records as stored. May contain passages: do not log or report them."""
        return self._raw("resolutions.parquet", columns)

    def raw_inferences(self, columns=None) -> list[dict]:
        """PRIVATE. T records as stored. May contain quotes: do not log or report them."""
        return self._raw("inferences.parquet", columns)

    def _raw(self, name, columns):
        rows = self._table(name, columns).to_pylist()
        for r in rows:  # NaN-valued doubles become None; flags prevent misuse as validated
            for k, v in list(r.items()):
                if isinstance(v, float) and math.isnan(v):
                    r[k] = None
            r["validated"] = False
            r["execution_mode"] = EXECUTION_MODE
        return rows

    def inference_summary(self) -> dict:
        """Content-free aggregates of T records (statuses/relations only)."""
        rows = self._raw("inferences.parquet", ["status", "relation", "run", "quote_start"])
        by: dict = {"status": {}, "run": {}, "relation": {}}
        for r in rows:
            for key in by:
                v = "null" if r.get(key) is None else r[key]
                by[key][v] = by[key].get(v, 0) + 1
        inferred = [r for r in rows if r.get("status") == "inferred"]
        return {
            "execution_mode": EXECUTION_MODE,
            "rows": len(rows),
            "by_status": by["status"],
            "by_run": by["run"],
            "by_relation": by["relation"],
            "inferred_with_span": sum(r.get("quote_start") is not None for r in inferred),
            "validated_against_current_sources": False,
        }

    def resolution_summary(self) -> dict:
        """Content-free aggregates of U records (outcomes/confidence only)."""
        rows = self._raw("resolutions.parquet", ["outcome", "confidence", "uri", "profile_id"])
        outcomes: dict = {}
        conf: dict = {}
        for r in rows:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            k = r["confidence"] if r["confidence"] is not None else "null"
            conf[k] = conf.get(k, 0) + 1
        esco = [r for r in rows if r["outcome"] == "esco_skill"]
        return {
            "execution_mode": EXECUTION_MODE,
            "rows": len(rows),
            "profiles": len({r["profile_id"] for r in rows}),
            "by_outcome": outcomes,
            "by_confidence": conf,
            "esco_skill_rows_with_uri": sum(r["uri"] is not None for r in esco),
            "esco_skill_rows": len(esco),
            "validated_against_current_sources": False,
        }

    # ------------------------------------------------------ honest capability note
    def contribution_reconstruction(self) -> dict:
        """Per-requirement credits cannot be rebuilt from this bundle; say so explicitly."""
        return {
            "available": False,
            "execution_mode": EXECUTION_MODE,
            "reason": (
                "the bundle has final scores plus U/T rows, but not the per-pair requirement "
                "lists, B-link spans or source texts, and no scorer parity check has been run"
            ),
            "what_is_available": ["scores_by_configuration", "U_rows", "T_rows"],
        }
