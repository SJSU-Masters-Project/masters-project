"""Daily drift signals of the screening pipeline, against control limits.

Each day's signals are stored in `drift_daily`: the share of resume spans that do not link, agent U's outcome mix,
agent T's acceptance rate and quote failures, and the shares of empty-text and non-English uploads. Once 28 days
exist, `fix_limits` stores the mean plus or minus three standard deviations of each signal over those days; from
then on a day outside its limits raises the drift alarm.
"""
import statistics
from datetime import UTC, datetime, timedelta

from screening import metrics

BASELINE_DAYS = 28


def _share(part, whole):
    return part / whole if whole else None


def signals(db, day):
    """The signals of one UTC day (a date)."""
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    when = {"$gte": start, "$lt": start + timedelta(days=1)}
    linked = unlinked = 0
    for e in db.extracted_skills.find({"created_at": when}, {"skills": 1, "unlinked_spans": 1}):
        linked += sum(1 for s in e.get("skills", []) if s.get("source") == "linked")
        unlinked += len(e.get("unlinked_spans", []))
    out = {"unlinked_share": _share(unlinked, linked + unlinked)}
    rows = list(db.term_resolutions.find({"created_at": when}, {"outcome": 1}))
    for outcome in ("esco_skill", "skill_outside_esco", "not_a_skill", "unresolvable"):
        out[f"u_{outcome}"] = _share(sum(r["outcome"] == outcome for r in rows), len(rows))
    recs = [r.get("record") or {} for r in db.inference_cache.find({"created_at": when}, {"record": 1})]
    out["t_accepted"] = _share(sum(r.get("status") == "inferred" for r in recs), len(recs))
    out["t_quote_failures"] = _share(sum(r.get("status") == "rejected_quote" for r in recs), len(recs))
    up = list(db.resumes.find({"created_at": when, "text_status": {"$in": ["done", "empty", "failed"]}},
                              {"text_status": 1, "language_flag": 1}))
    out["empty_text_share"] = _share(sum(r["text_status"] == "empty" for r in up), len(up))
    out["non_english_share"] = _share(sum(r.get("language_flag") == "not_english" for r in up), len(up))
    return out


def record_day(db, day):
    """Store the day's signals and raise the alarm for each one outside its limits. Returns the breaches."""
    sig = signals(db, day)
    db.drift_daily.update_one({"day": day.isoformat()}, {"$set": {"signals": sig}}, upsert=True)
    limits = db.drift_limits.find_one({"_id": "limits"})
    breaches = []
    if limits and limits.get("armed"):
        for name, value in sig.items():
            lo, hi = (limits["signals"].get(name) or (None, None))
            if value is not None and lo is not None and not lo <= value <= hi:
                breaches.append(name)
                metrics.emit("drift_breach", 1, signal=name)
    return breaches


def fix_limits(db, arm=True):
    """Control limits from the first 28 recorded days: mean plus or minus three standard deviations."""
    days = list(db.drift_daily.find().sort("day", 1).limit(BASELINE_DAYS))
    if len(days) < BASELINE_DAYS:
        raise ValueError(f"{len(days)} days recorded; limits need {BASELINE_DAYS}")
    limits = {}
    for name in days[0]["signals"]:
        values = [d["signals"][name] for d in days if d["signals"].get(name) is not None]
        if len(values) >= 2:
            m, sd = statistics.fmean(values), statistics.stdev(values)
            limits[name] = (m - 3 * sd, m + 3 * sd)
    db.drift_limits.replace_one({"_id": "limits"}, {"_id": "limits", "signals": limits, "armed": arm,
                                                    "from": days[0]["day"], "to": days[-1]["day"]}, upsert=True)
    return limits
