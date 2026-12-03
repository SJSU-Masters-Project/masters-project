"""Model-panel runner for the two directions (resumable, blind, approval-gated).

NOTHING here runs a model unless ``--approved-by-user`` is passed AND every selected judge is
declared in the judges file. A judge may be marked ``"external": true`` (sends text to an
outside provider); external judges additionally need ``--allow-external``. Without these flags
only ``dry_run`` works: it renders every prompt, audits blindness and counts batches, with no
subprocess and no network.

Judges file (JSON list), same shape as the old panel harness plus provenance fields:
  {"name": "...", "model_family": "...", "model_version": "...", "cmd": [...], "input": "stdin",
   "timeout": 300, "external": false}
Each vote record keeps judge name/family/version, rubric version and hash, prompt hash, order
seed and presentation index. Raw replies go to a separate local file (they quote source text).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from . import schema as S
from .export import row_from_aggregation, write_directional_labels
from .prompts import build_batch_prompt, parse_batch_answer, prompt_blindness_problems
from .votes import Vote, extract_json, order_flip_rate, pair_labels

BATCH_SIZE = 6


class ApprovalRequired(RuntimeError):
    pass


def make_batches(pairs, direction, store, *, seed, repetition=0, batch_size=BATCH_SIZE):
    """Group pairs by job; chunk to ``batch_size``. Each repetition re-seeds the shuffle."""
    by_job = defaultdict(list)
    for job_id, profile_id in dict.fromkeys(pairs):
        by_job[job_id].append(profile_id)
    batches = []
    for job_id in sorted(by_job):
        ids = by_job[job_id]
        for i in range(0, len(ids), batch_size):
            batches.append((job_id, ids[i : i + batch_size]))
    return [
        {"batch_id": f"{direction[:3]}-r{repetition}-{n:04d}", "direction": direction, "job_id": j,
         "profile_ids": ps, "seed": seed + 1000 * repetition}
        for n, (j, ps) in enumerate(batches)
    ]  # fmt: skip


def dry_run(pairs, store, *, directions=S.DIRECTIONS, seed=295, repetitions=2) -> dict:
    """Render every prompt, audit blindness, count. No model, no subprocess, no network."""
    report = {"directions": {}, "blindness_problems": [], "truncated_documents": 0}
    for d in directions:
        n_batches = n_cands = 0
        for rep in range(repetitions):
            for b in make_batches(pairs, d, store, seed=seed, repetition=rep):
                bp = build_batch_prompt(d, store, b["job_id"], b["profile_ids"], seed=b["seed"])
                report["blindness_problems"] += prompt_blindness_problems(bp, store)
                report["truncated_documents"] += sum(bp.truncations.values())
                n_batches += 1
                n_cands += len(b["profile_ids"])
        report["directions"][d] = {"batches": n_batches, "candidate_slots": n_cands,
                                   "rubric_version": S.RUBRIC_VERSIONS[d]}  # fmt: skip
    report["ok"] = not report["blindness_problems"]
    return report


def _call(judge: dict, prompt: str, cwd: Path) -> str:
    cmd, mode = list(judge["cmd"]), judge.get("input", "stdin")
    if mode == "arg":
        cmd.append(prompt)
    p = subprocess.run(
        cmd, input=prompt if mode == "stdin" else None, capture_output=True, text=True,
        timeout=judge.get("timeout", 300), cwd=cwd, encoding="utf-8", errors="replace",
    )  # fmt: skip
    if p.returncode != 0 and not (p.stdout or "").strip():
        raise RuntimeError(f"exit {p.returncode}")
    return p.stdout or ""


def check_approval(judges, *, approved_by_user: bool, allow_external: bool):
    if not approved_by_user:
        raise ApprovalRequired("real judging needs --approved-by-user (the user has not authorized a run)")
    ext = [j["name"] for j in judges if j.get("external")]
    if ext and not allow_external:
        raise ApprovalRequired(f"judges {ext} send text to an external provider; needs --allow-external")


def run_panel(pairs, store, judges, outdir, *, directions=S.DIRECTIONS, seed=295, repetitions=2,
              approved_by_user=False, allow_external=False, limit=0):  # fmt: skip
    """Resumable run. Appends one JSON line per (judge, batch) to ``votes/<judge>.jsonl``."""
    check_approval(judges, approved_by_user=approved_by_user, allow_external=allow_external)
    out = Path(outdir)
    (out / "votes").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    cwd = out / "_empty_cwd"
    cwd.mkdir(exist_ok=True)  # judges run in an empty folder: no project files are visible
    summary = Counter()
    for judge in judges:
        vpath = out / "votes" / f"{judge['name']}.jsonl"
        done = set()
        if vpath.exists():
            done = {json.loads(line)["batch_id"] for line in vpath.open() if line.strip() and json.loads(line).get("status") == "ok"}
        n_new = 0
        for d in directions:
            for rep in range(repetitions):
                for b in make_batches(pairs, d, store, seed=seed, repetition=rep):
                    if b["batch_id"] in done or (limit and n_new >= limit):
                        continue
                    bp = build_batch_prompt(d, store, b["job_id"], b["profile_ids"], seed=b["seed"])
                    rec = {"batch_id": b["batch_id"], "judge": judge["name"], "model_family": judge.get("model_family", ""),
                           "model_version": judge.get("model_version", ""), "direction": d, "repetition": rep,
                           "seed": b["seed"], "job_id": b["job_id"], "rubric_version": bp.rubric_version,
                           "rubric_sha256": bp.rubric_sha256, "prompt_sha256": bp.prompt_sha256,
                           "truncations": bp.truncations, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
                    try:
                        raw = _call(judge, bp.prompt, cwd)
                        with (out / "raw" / f"{judge['name']}.jsonl").open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({"batch_id": b["batch_id"], "raw": raw[-20000:]}) + "\n")
                        votes = parse_batch_answer(
                            bp,
                            extract_json(raw),
                            store,
                            judge["name"],
                            model_family=judge.get("model_family", ""),
                            model_version=judge.get("model_version", ""),
                        )
                        rec.update(status="ok", votes=[asdict(v) for v in votes])
                        summary["batches_ok"] += 1
                    except Exception as ex:  # noqa: BLE001 - every failure is recorded
                        rec.update(status="error", error=str(ex)[:300])
                        summary["batches_error"] += 1
                    n_new += 1
                    with vpath.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
    return dict(summary)


def load_votes(votes_dir) -> list[tuple[dict, Vote]]:
    """(batch record, Vote) for every vote in every ok batch; latest ok record per batch wins."""
    out = []
    for path in sorted(Path(votes_dir).glob("*.jsonl")):
        latest = {}
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    latest[r["batch_id"]] = r
        for r in latest.values():
            out += [(r, Vote(**v)) for v in r["votes"]]
    return out


def aggregate_votes(votes_dir, pairs_with_split, outdir, *, name="panel_directional_labels", human=None) -> dict:
    """Aggregate all votes per pair and direction; write the shared export and a stats report.

    ``pairs_with_split``: {(job_id, profile_id): split}. ``human``: {(pair): {direction: 1|0|'unknown'}}.
    Votes from repetition > 0 are order-flip probes; they also count as votes of that judge.
    """
    loaded = load_votes(votes_dir)
    by_pair = defaultdict(lambda: {d: [] for d in S.DIRECTIONS})
    reps = defaultdict(lambda: defaultdict(list))
    for rec, v in loaded:
        by_pair[(v.job_id, v.profile_id)][v.direction].append(v)
        reps[(v.direction, rec["repetition"])][v.judge].append(v)
    human = human or {}
    rows = []
    for pair, split in pairs_with_split.items():
        votes = by_pair.get(pair, {d: [] for d in S.DIRECTIONS})
        agg = pair_labels(votes, human.get(pair))
        rows.append(row_from_aggregation(pair[0], pair[1], split, agg, votes, label_source="panel_v1"))
    manifest = write_directional_labels(rows, outdir, name)
    stats = {"judge_valid_rate": {}, "order_flip_rate": {}, "unknown_rate_by_direction": {}}
    for judge in sorted({v.judge for _, v in loaded}):
        vs = [v for _, v in loaded if v.judge == judge]
        stats["judge_valid_rate"][judge] = {
            "votes": len(vs), "valid": sum(v.valid for v in vs), "rate": (sum(v.valid for v in vs) / len(vs)) if vs else None,
            "top_problems": Counter(p for v in vs for p in v.problems).most_common(8),
        }  # fmt: skip
    for d in S.DIRECTIONS:
        r0 = [v for vs in reps[(d, 0)].values() for v in vs]
        r1 = [v for vs in reps[(d, 1)].values() for v in vs]
        if r1:
            stats["order_flip_rate"][d] = order_flip_rate(r0, r1)
        valid = [v for _, v in loaded if v.direction == d and v.valid]
        stats["unknown_rate_by_direction"][d] = (sum(v.label is None for v in valid) / len(valid)) if valid else None
    stats["manifest_pair_status"] = manifest["pair_status_counts"]
    (Path(outdir) / f"{name}.panel_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True, default=str))
    return {"manifest": manifest, "stats": stats}
