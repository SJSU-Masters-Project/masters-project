"""Check that every screened application in the local demo reproduces the recorded run's scores.

    SCREENING_ENV=local uv run python tools/check_demo_scores.py

Waits until the task queue is empty, then compares the four coverage scores of each application whose resume and
job are recognised in the recorded run with that run's scores.parquet (to 1e-9). Exits non-zero on any difference.
"""
import sys
import time

import pandas as pd

from screening.recorded import REPLAY
from screening.settings import database

KEYS = {"base": "score_B", "with_u": "score_BU", "with_t": "score_BT", "final": "score_BTU"}


def main():
    db = database()
    start = time.time()
    while db.tasks.count_documents({"status": {"$in": ["queued", "running"]}}):
        if time.time() - start > 600:
            sys.exit("the task queue did not drain in 10 minutes")
        time.sleep(2)
    study = pd.read_parquet(REPLAY / "scores.parquet").set_index(["profile_id", "job_id"])
    checked, wrong = 0, []
    for app in db.applications.find({"current_evaluation_id": {"$exists": True}}):
        ev = db.match_evaluations.find_one({"_id": app["current_evaluation_id"]})
        ext = db.extracted_skills.find_one({"entity_id": app["resume_id"]})
        req = db.job_requirements.find_one({"job_id": app["job_id"]}, sort=[("version", -1)])
        key = (ext.get("recorded_profile"), req.get("recorded_job"))
        if None in key or key not in study.index:
            continue
        checked += 1
        row = study.loc[key]
        diff = {k: (ev["scores"][k], float(row[c])) for k, c in KEYS.items() if abs(ev["scores"][k] - row[c]) > 1e-9}
        if diff:
            wrong.append((key, diff))
    for key, diff in wrong:
        print("DIFFERENT", key, diff)
    print(f"{checked - len(wrong)} of {checked} applications match the recorded run")
    sys.exit(1 if wrong or not checked else 0)


if __name__ == "__main__":
    main()
