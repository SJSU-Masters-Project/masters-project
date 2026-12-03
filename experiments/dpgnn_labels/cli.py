"""Command line. Everything runs locally; nothing contacts a model or an external service.

    python -m dpgnn_labels coverage       --out DIR
    python -m dpgnn_labels historical     --pairs-dir DIR --out-dir DIR
    python -m dpgnn_labels pilot          --pool CSV --out-dir DIR [--n 160 --seed 295]
    python -m dpgnn_labels review-export  --pilot-pairs CSV --out-dir DIR
    python -m dpgnn_labels validate       --export JSONL [--check-sources]
    python -m dpgnn_labels protocol

Run with PYTHONPATH=<repo>/experiments (and a Python that has pyarrow for real-data commands).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

HF = Path.home() / ".cache" / "huggingface" / "hub"


def default_parquet(kind: str) -> str | None:
    repo = {"jobs": "job-descriptions", "profiles": "candidate-profiles"}[kind]
    hits = glob.glob(str(HF / f"datasets--lang-uk--recruitment-dataset-{repo}-english/snapshots/*/data/*.parquet"))
    return hits[0] if hits else None


def _add_sources(p):
    p.add_argument("--jobs", default=default_parquet("jobs"))
    p.add_argument("--profiles", default=default_parquet("profiles"))


def _store(a):
    from .sources import ParquetStore

    return ParquetStore(a.jobs, a.profiles)


def cmd_coverage(a):
    from .coverage import measure, write_report

    r = measure(a.jobs, a.profiles, sample_pairs=a.sample_pairs, seed=a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_report(r, Path(a.out) / "preference_coverage.json")
    print(json.dumps({k: r[k] for k in ("profiles", "seconds")}, indent=1)[:1500])


def cmd_historical(a):
    from .export import validate_export, write_directional_labels
    from .historical import import_historical, read_final_labels, verify_preserved

    final = read_final_labels(a.pairs_dir)
    store = _store(a).load([r["job_id"] for r in final], [r["cv_id"] for r in final])
    rows, report = import_historical(a.pairs_dir, store)
    check = verify_preserved(rows, a.pairs_dir)
    if not (check["same_pairs"] and check["same_labels"]):
        sys.exit(f"historical import does not preserve the original labels: {check}")
    manifest = write_directional_labels(rows, a.out_dir, "historical_employer_labels")
    (Path(a.out_dir) / "historical_import_report.json").write_text(json.dumps({**report, "preserved": check}, indent=2, sort_keys=True))
    v = validate_export(Path(a.out_dir) / "historical_employer_labels.jsonl", store)
    print(json.dumps({"manifest": manifest["pair_status_counts"], "report": report["evidence_status"], "validation": v}, indent=1))


def cmd_targeted(a):
    from .historical import read_final_labels
    from .pilot import build_targeted_supplement, write_pool_csv

    hist = {(r["job_id"], r["cv_id"]) for r in read_final_labels(a.exclude_historical_dir)} if a.exclude_historical_dir else set()
    rows, meta = build_targeted_supplement(a.jobs, a.profiles, a.split_manifest, per_stratum=a.per_stratum, seed=a.seed, exclude_pairs=hist)
    write_pool_csv(rows, a.out)
    print(json.dumps(meta, indent=1))


def cmd_pilot(a):
    from .historical import read_final_labels
    from .pilot import read_pool_csv, sample_pilot, write_pilot

    pool, seen = [], set()
    for path in a.pool:  # several pools: earlier files win on duplicate pairs
        for r in read_pool_csv(path):
            if (r["job_id"], r["profile_id"]) not in seen:
                seen.add((r["job_id"], r["profile_id"]))
                pool.append(r)
    hist = set()
    if a.exclude_historical_dir:
        hist = {(r["job_id"], r["cv_id"]) for r in read_final_labels(a.exclude_historical_dir)}
    rows, manifest = sample_pilot(pool, _store(a), n=a.n, seed=a.seed, exclude_pairs=hist)
    print(json.dumps(write_pilot(rows, manifest, a.out_dir, a.pool[0]), indent=1)[:2500])


def _pilot_pairs(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [(r["job_id"], r["profile_id"]) for r in rows], {(r["job_id"], r["profile_id"]): r["split"] for r in rows}


def cmd_judge(a):
    from .panel import ApprovalRequired, dry_run, run_panel

    pairs, _ = _pilot_pairs(a.pilot_pairs)
    store = _store(a).load([p[0] for p in pairs], [p[1] for p in pairs])
    if a.dry_run:
        r = dry_run(pairs, store, seed=a.seed, repetitions=a.repetitions)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    if not a.approved_by_user:  # refuse BEFORE reading judge configs or touching anything
        sys.exit("NOT RUN: real judging needs --approved-by-user (no model verdict is produced without the user's authorization)")
    judges = json.loads(Path(a.judges).read_text())
    try:
        summary = run_panel(
            pairs,
            store,
            judges,
            a.out_dir,
            seed=a.seed,
            repetitions=a.repetitions,
            approved_by_user=a.approved_by_user,
            allow_external=a.allow_external,
            limit=a.limit,
        )
    except ApprovalRequired as e:
        sys.exit(f"NOT RUN: {e}")
    print(json.dumps(summary))


def cmd_aggregate(a):
    from .panel import aggregate_votes

    pairs, splits = _pilot_pairs(a.pilot_pairs)
    store = _store(a).load([p[0] for p in pairs], [p[1] for p in pairs])
    r = aggregate_votes(Path(a.out_dir) / "votes", splits, a.out_dir)
    from .export import validate_export

    v = validate_export(Path(a.out_dir) / "panel_directional_labels.jsonl", store)
    print(json.dumps({"pair_status": r["stats"]["manifest_pair_status"], "validation": v}, indent=1))


def cmd_review_export(a):
    from .review import export_review

    with open(a.pilot_pairs, newline="", encoding="utf-8") as fh:
        pairs = [(r["job_id"], r["profile_id"]) for r in csv.DictReader(fh)]
    store = _store(a).load([p[0] for p in pairs], [p[1] for p in pairs])
    print(json.dumps(export_review(pairs, store, a.out_dir, seed=a.seed), indent=1))


def cmd_validate(a):
    from .export import validate_export

    store = _store(a) if a.check_sources else None
    if store is not None:
        from .export import read_rows

        rows = read_rows(a.export)
        store.load([r["job_id"] for r in rows], [r["profile_id"] for r in rows])
    r = validate_export(a.export, store)
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["ok"] else 1)


def cmd_protocol(_a):
    print((Path(__file__).parent / "protocol.json").read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dpgnn_labels", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coverage")
    _add_sources(p)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-pairs", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=295)
    p.set_defaults(fn=cmd_coverage)
    p = sub.add_parser("historical")
    _add_sources(p)
    p.add_argument("--pairs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_historical)
    p = sub.add_parser("targeted")
    _add_sources(p)
    p.add_argument("--split-manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-stratum", type=int, default=60)
    p.add_argument("--seed", type=int, default=295)
    p.add_argument("--exclude-historical-dir")
    p.set_defaults(fn=cmd_targeted)
    p = sub.add_parser("pilot")
    _add_sources(p)
    p.add_argument("--pool", required=True, nargs="+")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--seed", type=int, default=295)
    p.add_argument("--exclude-historical-dir")
    p.set_defaults(fn=cmd_pilot)
    p = sub.add_parser("judge", help="dry-run by default; real runs need --approved-by-user")
    _add_sources(p)
    p.add_argument("--pilot-pairs", required=True)
    p.add_argument("--out-dir")
    p.add_argument("--judges")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--approved-by-user", action="store_true")
    p.add_argument("--allow-external", action="store_true")
    p.add_argument("--repetitions", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=295)
    p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("aggregate")
    _add_sources(p)
    p.add_argument("--pilot-pairs", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_aggregate)
    p = sub.add_parser("review-export")
    _add_sources(p)
    p.add_argument("--pilot-pairs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=295)
    p.set_defaults(fn=cmd_review_export)
    p = sub.add_parser("validate")
    _add_sources(p)
    p.add_argument("--export", required=True)
    p.add_argument("--check-sources", action="store_true")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("protocol")
    p.set_defaults(fn=cmd_protocol)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
