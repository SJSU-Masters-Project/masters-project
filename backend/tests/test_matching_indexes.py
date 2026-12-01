import pytest
from bson import ObjectId
from pymongo.errors import DuplicateKeyError


def test_only_one_active_matching_run_per_candidate_and_model(db):
    candidate = ObjectId()
    db.score_runs.insert_one({"candidate_user_id": candidate, "model": "m", "status": "done"})
    db.score_runs.insert_one({"candidate_user_id": candidate, "model": "m", "status": "failed"})
    active = db.score_runs.insert_one(
        {"candidate_user_id": candidate, "model": "m", "status": "requested"}
    ).inserted_id
    with pytest.raises(DuplicateKeyError) as exc:
        db.score_runs.insert_one(
            {"candidate_user_id": candidate, "model": "m", "status": "running"}
        )
    assert exc.value.details["keyPattern"] == {"candidate_user_id": 1, "model": 1}
    db.score_runs.update_one({"_id": active}, {"$set": {"status": "done"}})
    db.score_runs.insert_one({"candidate_user_id": candidate, "model": "m", "status": "requested"})


@pytest.mark.parametrize("collection", ["match_scores", "explanations"])
def test_matching_result_identity_is_unique_within_a_run(db, collection):
    key = {"run_id": ObjectId(), "candidate_user_id": ObjectId(), "job_id": ObjectId()}
    db[collection].insert_one(dict(key, _id=ObjectId()))
    with pytest.raises(DuplicateKeyError) as exc:
        db[collection].insert_one(dict(key, _id=ObjectId()))
    assert exc.value.details["keyPattern"] == {"run_id": 1, "candidate_user_id": 1, "job_id": 1}
    db[collection].insert_one(dict(key, _id=ObjectId(), run_id=ObjectId()))
