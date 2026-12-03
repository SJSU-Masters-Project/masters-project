"""Blind human review: export, merge, adjudication and agreement tables.

Blindness rules enforced here and in tests:
* one file PER REVIEWER and PER DIRECTION, each with its own seeded shuffle and opaque item ids;
* a reviewer sees only the job posting and the direction-specific candidate text (employer
  direction: résumé with the stated preference masked; candidate direction: the preference
  statement only) and the question; never a retrieval rank, a score, any model vote, the other
  direction's text or verdict, or the other reviewer's answer;
* the item -> (pair, direction) key is written to a SEPARATE file that is not given to reviewers;
* adjudication sheets show the two human answers only, never model votes.

All files contain real text and stay local (ignored by Git).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from . import schema as S
from .prompts import rubric_text
from .sources import candidate_view_preference, employer_view_cv
from .spans import locate_quote

QUESTIONS = {
    S.EMPLOYER: "Would a competent technical recruiter invite this candidate to a first interview for this job, based ONLY on the posting and the résumé below?",
    S.CANDIDATE: "Does this job posting fit what the candidate EXPLICITLY says they want in the statement below? Answer only from that statement and the posting.",
}
ANSWER_COLUMNS = ["label", "reason_code", "quote_posting", "quote_candidate", "notes"]
REVIEW_COLUMNS = ["item_id", "question", "job_title", "job_text", "candidate_text", *ANSWER_COLUMNS]
HIDDEN_COLUMN_WORDS = (
    "rank",
    "score",
    "vote",
    "panel",
    "judge",
    "model",
    "retriev",
    "bm25",
    "other",
    "split",
    "stratum",
    "pair_id",
    "profile_id",
    "job_id",
)
LABELS = {"1": 1, "0": 0, "unknown": "unknown"}


def item_id(seed, reviewer, direction, job_id, profile_id) -> str:
    h = hashlib.sha256(f"{seed}|{reviewer}|{direction}|{job_id}|{profile_id}".encode()).hexdigest()
    return h[:12]


def build_items(pairs, store, direction, *, reviewer, seed):
    """pairs: iterable of (job_id, profile_id). Returns (rows, key) in a seeded shuffled order."""
    rows, key = [], {}
    for job_id, profile_id in pairs:
        job, prof = store.job(job_id), store.profile(profile_id)
        if direction == S.EMPLOYER:
            cand_text, _ = employer_view_cv(prof)
        else:
            cand_text, _ = candidate_view_preference(prof)
            cand_text = cand_text or "(the candidate states no preference)"
        iid = item_id(seed, reviewer, direction, job_id, profile_id)
        rows.append({"item_id": iid, "question": QUESTIONS[direction], "job_title": job.get("Position", ""),
                     "job_text": job["Long Description"], "candidate_text": cand_text,
                     **{c: "" for c in ANSWER_COLUMNS}})  # fmt: skip
        key[iid] = {
            "job_id": job_id,
            "profile_id": profile_id,
            "direction": direction,
            "reviewer": reviewer,
        }
    random.Random(f"{seed}|{reviewer}|{direction}").shuffle(rows)
    return rows, key


def assert_blind_columns(columns):
    bad = [c for c in columns if any(w in c.lower() for w in HIDDEN_COLUMN_WORDS)]
    if bad:
        raise ValueError(f"review_columns_not_blind:{bad}")


def export_review(pairs, store, outdir, *, reviewers=("R1", "R2"), seed=295) -> dict:
    """Write reviewer files + a separate key file + instructions. Returns the manifest dict."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = list(dict.fromkeys(pairs))
    assert_blind_columns(REVIEW_COLUMNS)
    key_all, files = {}, []
    for reviewer in reviewers:
        for direction in S.DIRECTIONS:
            rows, key = build_items(pairs, store, direction, reviewer=reviewer, seed=seed)
            path = out / f"review_{reviewer}_{direction}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
                w.writeheader()
                w.writerows(rows)
            key_all.update(key)
            files.append(path.name)
    (out / "review_KEY_do_not_share.json").write_text(json.dumps(key_all, indent=1), encoding="utf-8")
    (out / "REVIEWER_INSTRUCTIONS.md").write_text(reviewer_instructions(), encoding="utf-8")
    manifest = {"pairs": len(pairs), "reviewers": list(reviewers), "files": files, "seed": seed,
                "items_per_file": len(pairs), "key_file": "review_KEY_do_not_share.json"}  # fmt: skip
    (out / "review_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def reviewer_instructions() -> str:
    return f"""# Reviewer instructions (blind)

Work alone. Do not discuss items with the other reviewer until adjudication. You have two files per
direction type. Do the EMPLOYER file and the CANDIDATE file in separate sittings.

For each row fill `label`: `1`, `0` or `unknown`; `reason_code`; optional exact quotes; optional notes.
- `unknown` means the text does not let you decide. It is NOT a rejection. Use it when the candidate
  states no concrete want, or the posting is silent on a hard want, or the résumé is too vague.
- A block of █ characters is text that was hidden on purpose. Ignore it.
- Quote word for word from the posting / candidate text (optional, helps adjudication).

## Employer file rubric
{rubric_text(S.EMPLOYER).split("## Output format")[0].split("## Decision rules", 1)[1]}

## Candidate file rubric
{rubric_text(S.CANDIDATE).split("## Output format")[0].split("## What counts as a stated want", 1)[1]}
"""


def load_answers(path, key, texts=None) -> dict:
    """item_id -> {label, reason_code, quotes, valid_quotes}. ``texts``: item_id -> (job, cand)."""
    out = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            iid = row["item_id"]
            if iid not in key:
                raise ValueError(f"unknown_item_id:{iid}")
            raw = (row.get("label") or "").strip().lower()
            label = LABELS.get(raw) if raw else None
            if raw and label is None:
                raise ValueError(f"label_not_1_0_unknown:{iid}:{raw!r}")
            valid_q = True
            if texts is not None:
                jt, ct = texts[iid]
                for col, text in (("quote_posting", jt), ("quote_candidate", ct)):
                    q = (row.get(col) or "").strip()
                    if q and locate_quote(text, q) is None:
                        valid_q = False
            out[iid] = {"label": label, "reason_code": (row.get("reason_code") or "").strip(),
                        "quotes_valid": valid_q, "answered": label is not None}  # fmt: skip
    return out


# ------------------------------------------------------------------------------ statistics
def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum((pa[k] / n) * (pb[k] / n) for k in set(pa) | set(pb))
    return None if pe >= 1 else round((po - pe) / (1 - pe), 4)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - m) / d, 4), round((c + m) / d, 4)]


def _norm(v):
    return "unknown" if v is None else v


def human_agreement(ans1: dict, ans2: dict, key: dict, direction: str) -> dict:
    """Reviewer 1 vs 2 for one direction. ``ansX``: pair -> label (1, 0, 'unknown', None=unanswered)."""
    both = [p for p in ans1 if p in ans2 and ans1[p] is not None and ans2[p] is not None]
    a, b = [_norm(ans1[p]) for p in both], [_norm(ans2[p]) for p in both]
    binary = [(x, y) for x, y in zip(a, b, strict=True) if x in (0, 1) and y in (0, 1)]
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    return {
        "direction": direction,
        "items_answered_by_both": len(both),
        "exact_agreement": (agree / len(both)) if both else None,
        "exact_agreement_wilson95": wilson(agree, len(both)),
        "cohen_kappa_3way_incl_unknown": cohen_kappa(a, b),
        "binary_overlap_items": len(binary),
        "cohen_kappa_binary_overlap": cohen_kappa([x for x, _ in binary], [y for _, y in binary]),
        "unknown_rate": {
            "R1": (sum(x == "unknown" for x in a) / len(a)) if a else None,
            "R2": (sum(y == "unknown" for y in b) / len(b)) if b else None,
        },  # fmt: skip
        "disagreements": len(both) - agree,
    }


def adjudication_rows(pair_answers: dict, store, direction: str) -> list[dict]:
    """Disagreements only, with the two HUMAN answers (no model votes, no scores)."""
    rows = []
    for (job_id, profile_id), (a1, a2) in pair_answers.items():
        if a1 is None or a2 is None or _norm(a1) == _norm(a2):
            continue
        prof = store.profile(profile_id)
        text = (employer_view_cv(prof)[0] if direction == S.EMPLOYER
                else candidate_view_preference(prof)[0] or "(the candidate states no preference)")  # fmt: skip
        rows.append({"item_id": item_id("adj", "A", direction, job_id, profile_id), "question": QUESTIONS[direction],
                     "job_title": store.job(job_id).get("Position", ""), "job_text": store.job(job_id)["Long Description"],
                     "candidate_text": text, "reviewer_1_label": _norm(a1), "reviewer_2_label": _norm(a2),
                     "adjudicated_label": "", "adjudication_notes": "", "_job_id": job_id, "_profile_id": profile_id})  # fmt: skip
    return rows


def final_human_labels(agreed: dict, adjudicated: dict) -> dict:
    """(job, profile) -> 1 | 0 | 'unknown' from agreement plus adjudication; missing stays absent."""
    out = {}
    for pair, (a1, a2) in agreed.items():
        if a1 is not None and a2 is not None and _norm(a1) == _norm(a2):
            out[pair] = _norm(a1)
    out.update({p: v for p, v in adjudicated.items() if v in (0, 1, "unknown")})
    return out


# ------------------------------------------------------------------- panel vs human table
def panel_vs_human(panel: dict, human: dict, groups: dict | None = None) -> dict:
    """One direction. ``panel``: pair -> 1|0|None (None = unknown/abstain/unresolved);
    ``human``: pair -> 1|0|'unknown'. Reports coverage, abstention, balance and agreement."""
    pairs = [p for p in human if p in panel]
    n = len(pairs)
    panel_known = [p for p in pairs if panel[p] in (0, 1)]
    human_known = [p for p in pairs if human[p] in (0, 1)]
    both = [p for p in pairs if panel[p] in (0, 1) and human[p] in (0, 1)]
    agree = sum(panel[p] == human[p] for p in both)
    conf = Counter((panel[p], human[p]) for p in both)
    false_known = [p for p in pairs if panel[p] in (0, 1) and human[p] == "unknown"]
    missed_known = [p for p in pairs if panel[p] is None and human[p] in (0, 1)]
    out = {
        "items": n,
        "panel_coverage": (len(panel_known) / n) if n else None,
        "panel_abstention": ((n - len(panel_known)) / n) if n else None,
        "human_abstention": ((n - len(human_known)) / n) if n else None,
        "class_balance_panel": dict(Counter(panel[p] for p in panel_known)),
        "class_balance_human": dict(Counter(human[p] for p in human_known)),
        "binary_overlap": len(both),
        "agreement_on_binary_overlap": (agree / len(both)) if both else None,
        "agreement_wilson95": wilson(agree, len(both)),
        "cohen_kappa_on_binary_overlap": cohen_kappa([panel[p] for p in both], [human[p] for p in both]),
        "confusion_panel_human": {f"{k[0]}|{k[1]}": v for k, v in sorted(conf.items(), key=str)},
        "panel_known_but_human_unknown": len(false_known),
        "panel_unknown_but_human_known": len(missed_known),
    }
    if groups:
        by = {}
        for g in sorted(set(groups.get(p, "ungrouped") for p in both)):
            gp = [p for p in both if groups.get(p, "ungrouped") == g]
            by[g] = {"n": len(gp), "agreement": sum(panel[p] == human[p] for p in gp) / len(gp)}
        out["agreement_by_group"] = by
    return out


def acceptance_check(
    table: dict,
    protocol: dict,
    direction: str,
    human_kappa=None,
    order_flip=None,
    valid_vote_rate=None,
) -> dict:
    """Compare a direction's pilot results with the PRE-DECLARED protocol thresholds."""
    t = protocol["thresholds"]
    n_min = t["min_binary_overlap_items"]
    checks = {}

    def check(name, value, ok, need=None):
        checks[name] = {"value": value, "ok": ok, "required": need}

    n = table.get("binary_overlap", 0)
    check("enough_binary_overlap_items", n, n >= n_min, f">={n_min}")
    agr = table.get("agreement_on_binary_overlap")
    check(
        "panel_human_agreement",
        agr,
        agr is not None and agr >= t["panel_human_agreement_min"],
        f">={t['panel_human_agreement_min']}",
    )
    k = table.get("cohen_kappa_on_binary_overlap")
    check(
        "panel_human_kappa",
        k,
        k is not None and k >= t["panel_human_kappa_min"],
        f">={t['panel_human_kappa_min']}",
    )
    if human_kappa is not None:
        check(
            "human_human_kappa",
            human_kappa,
            human_kappa >= t["human_human_kappa_min"],
            f">={t['human_human_kappa_min']}",
        )
    n_items = table.get("items", 0)
    fk = (table.get("panel_known_but_human_unknown", 0) / n_items) if n_items else None
    check(
        "panel_false_known_rate",
        fk,
        fk is not None and fk <= t["panel_false_known_rate_max"],
        f"<={t['panel_false_known_rate_max']}",
    )
    if order_flip is not None:
        check(
            "order_flip_rate",
            order_flip,
            order_flip <= t["order_flip_rate_max"],
            f"<={t['order_flip_rate_max']}",
        )
    if valid_vote_rate is not None:
        check(
            "judge_valid_vote_rate",
            valid_vote_rate,
            valid_vote_rate >= t["judge_valid_vote_rate_min"],
            f">={t['judge_valid_vote_rate_min']}",
        )
    status = (
        "inconclusive_sample_too_small"
        if n < n_min
        else ("meets_protocol" if all(c["ok"] for c in checks.values()) else "fails_protocol")
    )
    return {"direction": direction, "status": status, "checks": checks}
