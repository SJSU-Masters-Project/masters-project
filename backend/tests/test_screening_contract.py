"""Synthetic structural fixtures for the stdlib screening contract; no model claims."""

import copy
import unittest

from api.matching_contract import text_hash
from api.screening_contract import configuration_result, validate_screening_result


class ScreeningContractTests(unittest.TestCase):
    def setUp(self):
        candidate = "🙂 Python and SQL"
        job = "Python SQL"
        self.sources = [
            {
                "kind": "resume",
                "source_id": "r1",
                "text": candidate,
                "text_sha256": text_hash(candidate),
            },
            {"kind": "job", "source_id": "j1", "text": job, "text_sha256": text_hash(job)},
        ]

        def quote(source, term):
            start = source["text"].index(term)
            return {
                "source_kind": source["kind"],
                "source_id": source["source_id"],
                "text_sha256": source["text_sha256"],
                "quote": term,
                "start": start,
                "end": start + len(term),
            }

        self.result = {
            "schema_version": "screening.v1",
            "execution_mode": "live",
            "method": "weighted_requirement_coverage",
            "threshold": 0.25,
            "omega": 0.5,
            "configurations": {
                k: configuration_result(v)
                for k, v in {"B": 0.5, "BU": 1.0, "BT": 0.75, "BTU": 1.0}.items()
            },
            "stages": {
                k: {"status": "ready", "reason": None} for k in ("B", "U", "T_base", "T_both")
            },
            "requirements": [
                {
                    "uri": uri,
                    "label": term,
                    "weight": 1.0,
                    "source_mentions": [quote(self.sources[1], term)],
                }
                for uri, term in [("p", "Python"), ("s", "SQL")]
            ],
            "evidence": [
                {
                    "evidence_id": str(i),
                    "origin": origin,
                    "uri": uri,
                    "credit": credit,
                    "status": "accepted",
                    "source": quote(self.sources[0], term),
                }
                for i, (origin, uri, credit, term) in enumerate(
                    [("B", "p", 1.0, "Python"), ("U", "s", 1.0, "SQL"), ("T_base", "s", 0.5, "SQL")]
                )
            ],
            "contributions": [
                {
                    "requirement_uri": "p",
                    "requirement_weight": 1.0,
                    "credits": {"B": 1.0, "BU": 1.0, "BT": 1.0, "BTU": 1.0},
                },
                {
                    "requirement_uri": "s",
                    "requirement_weight": 1.0,
                    "credits": {"B": 0.0, "BU": 1.0, "BT": 0.5, "BTU": 1.0},
                },
            ],
            "provenance": {},
            "limitations": [],
        }

    def test_null_is_unscorable_not_zero_and_nan_is_rejected(self):
        self.assertEqual(
            configuration_result(None, status="unscorable"),
            {"status": "unscorable", "score": None, "advances": None},
        )
        self.assertFalse(configuration_result(0.0)["advances"])
        for value in (float("nan"), float("inf"), True, -0.1, 1.1):
            with self.assertRaises(ValueError):
                configuration_result(value)

    def test_real_contribution_equation_and_unicode_quotes_validate(self):
        self.assertTrue(validate_screening_result(self.result, self.sources))

    def test_summed_credit_or_wrong_score_is_rejected(self):
        self.result["contributions"][1]["credits"]["BTU"] = 1.5
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)
        self.setUp()
        self.result["configurations"]["B"] = configuration_result(0.7)
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)

    def test_rejected_inference_cannot_supply_credit(self):
        self.result["evidence"][2]["status"] = "rejected_quote"
        self.result["evidence"][2]["credit"] = 0.0
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)

    def test_tampered_quotes_and_advance_flags_are_rejected(self):
        altered = copy.deepcopy(self.result)
        altered["evidence"][0]["source"]["start"] = 0
        with self.assertRaises(ValueError):
            validate_screening_result(altered, self.sources)
        self.result["configurations"]["B"]["advances"] = False
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)

    def test_unavailable_stage_cannot_publish_affected_scores(self):
        self.result["stages"]["U"]["status"] = "unavailable"
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)

    def test_frozen_mode_is_rejected_by_live_reader(self):
        self.result["execution_mode"] = "frozen"
        with self.assertRaises(ValueError):
            validate_screening_result(self.result, self.sources)
        self.assertTrue(validate_screening_result(self.result, self.sources, allow_frozen=True))
