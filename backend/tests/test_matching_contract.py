"""Stdlib contract tests also run under unittest without Django/Mongo bootstrap."""

import importlib
import unittest


class MatchingContractTests(unittest.TestCase):
    def setUp(self):
        try:
            self.c = importlib.import_module("api.matching_contract")
        except ModuleNotFoundError as exc:
            if exc.name == "api.matching_contract":
                self.fail("Shared matching contract is not implemented")
            raise
        self.profile = {
            "_id": "profile-1",
            "user_id": "candidate-1",
            "personal": {"fullName": "Identity A"},
            "career": {"headline": "Engineer", "skills": ["Python"]},
            "sections": [],
        }
        self.job = {
            "_id": "job-1",
            "title": "Engineer",
            "description": "Need Python.",
            "status": "open",
            "skills": [{"name": "Python", "required": True}],
        }

    def test_canonical_hash_and_profile_revision_track_scoring_content(self):
        self.assertEqual(self.c.fingerprint({"a": 1, "b": 2}), self.c.fingerprint({"b": 2, "a": 1}))
        before = self.c.build_candidate_source(self.profile)
        self.profile["personal"]["fullName"] = "Identity B"
        self.assertEqual(
            before["revision"], self.c.build_candidate_source(self.profile)["revision"]
        )
        self.profile["career"]["skills"].append("SQL")
        self.assertNotEqual(
            before["revision"], self.c.build_candidate_source(self.profile)["revision"]
        )

    def test_only_current_owned_ready_primary_resume_is_used(self):
        self.profile["career"]["resumeId"] = "resume-1"
        resume = {
            "_id": "resume-1",
            "user_id": "candidate-1",
            "text_status": "done",
            "text": "Built Python services.",
            "deleted_at": None,
        }
        source = self.c.build_candidate_source(self.profile, resume)
        self.assertTrue(source["text"].startswith(resume["text"]))
        self.assertEqual(source["sources"][0]["kind"], "resume")
        with self.assertRaises(self.c.SourceUnavailable):
            self.c.build_candidate_source(self.profile)
        resume["user_id"] = "someone-else"
        with self.assertRaises(self.c.SourceUnavailable):
            self.c.build_candidate_source(self.profile, resume)

    def test_job_pool_revision_is_order_independent_and_tracks_requirements(self):
        second = dict(self.job, _id="job-2", description="Need SQL.")
        before = self.c.job_pool_revision([self.job, second])
        self.assertEqual(before, self.c.job_pool_revision([second, self.job]))
        self.job["skills"][0]["required"] = False
        self.assertNotEqual(before, self.c.job_pool_revision([self.job, second]))

    def test_quotes_are_checked_with_unicode_offsets_and_source_hash(self):
        source = {
            "kind": "resume",
            "source_id": "r",
            "text": "🙂 Python",
            "text_sha256": self.c.text_hash("🙂 Python"),
        }
        item = {
            "requirement": "Python",
            "skill": "Python",
            "status": "matched",
            "source_kind": "resume",
            "source_id": "r",
            "text_sha256": source["text_sha256"],
            "quote": "Python",
            "start": 2,
            "end": 8,
        }
        self.assertTrue(self.c.validate_evidence(item, [source]))
        with self.assertRaises(ValueError):
            self.c.validate_evidence(dict(item, start=3), [source])
        with self.assertRaises(ValueError):
            self.c.validate_evidence(dict(item, text_sha256="wrong"), [source])


if __name__ == "__main__":
    unittest.main()
