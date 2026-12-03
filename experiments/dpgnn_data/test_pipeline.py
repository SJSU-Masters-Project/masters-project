"""Synthetic fixtures only; no judgments or personal data."""

import unittest

import pipeline


class SplitTests(unittest.TestCase):
    def test_all_endpoint_combinations_use_most_restrictive_split(self):
        for a in pipeline.ORDER:
            for b in pipeline.ORDER:
                expected = max((a, b), key=pipeline.ORDER.get)
                self.assertEqual(pipeline.pair_partition(a, b), expected)
                self.assertEqual(pipeline.training_eligible(a, b), a == b == "train")
        with self.assertRaises(ValueError):
            pipeline.pair_partition("train", "unknown")

    def test_normalized_duplicates_and_anchors_remain_grouped(self):
        self.assertEqual(
            pipeline.duplicate_group("job", "  Python\n Engineer "),
            pipeline.duplicate_group("job", "python engineer"),
        )
        text = "a" * 160 + "original text"
        edited = "a" * 160 + "changed middle"
        self.assertEqual(
            pipeline.duplicate_group("profile", text),
            pipeline.duplicate_group("profile", edited),
        )
        self.assertEqual(
            pipeline.partition_group(
                "profile", pipeline.duplicate_group("profile", text)
            ),
            pipeline.partition_group(
                "profile", pipeline.duplicate_group("profile", edited)
            ),
        )
        self.assertNotEqual(
            pipeline.duplicate_group("job", text),
            pipeline.duplicate_group("profile", text),
        )

    def test_historical_group_cannot_enter_fresh_splits(self):
        conn = pipeline.init_db(":memory:")
        group = pipeline.duplicate_group("job", "same normalized job")
        for ident, hist in [("one", 1), ("two", 0)]:
            conn.execute(
                "INSERT INTO docs(side,entity_id,duplicate_group_id,category,historical) VALUES (?,?,?,?,?)",
                ("job", ident, group, "", hist),
            )
        conn.execute(
            "UPDATE docs SET historical=1 WHERE (side,duplicate_group_id) IN (SELECT side,duplicate_group_id FROM docs WHERE historical=1)"
        )
        self.assertEqual(
            [
                x[0]
                for x in conn.execute("SELECT historical FROM docs ORDER BY entity_id")
            ],
            [1, 1],
        )
        conn.close()

    def test_contentless_fts_search_ranks_and_filters_direction(self):
        conn = pipeline.init_db(":memory:")
        for side, ident, text in [
            ("job", "j1", "python programming engineering"),
            ("job", "j2", "python sales"),
            ("profile", "p1", "python engineering"),
        ]:
            row = conn.execute(
                "INSERT INTO docs(side,entity_id,duplicate_group_id,category,historical,split) VALUES (?,?,?,?,?,?)",
                (side, ident, ident, "", 0, "train"),
            ).lastrowid
            table = "jobs_fts" if side == "job" else "profiles_fts"
            conn.execute(f"INSERT INTO {table}(rowid,text) VALUES (?,?)", (row, text))
        first = pipeline.search(conn, "job", "python programming engineering", 10)
        self.assertEqual([x[0] for x in first], ["j1", "j2"])
        self.assertEqual(
            first, pipeline.search(conn, "job", "python programming engineering", 10)
        )
        self.assertEqual(
            [x[0] for x in pipeline.search(conn, "profile", "python engineering", 10)],
            ["p1"],
        )
        self.assertEqual(pipeline.search(conn, "profile", "123", 10), [])
        conn.close()

    def test_seed_and_query_policy_are_reproducible(self):
        group = pipeline.duplicate_group("profile", "a candidate resume")
        self.assertEqual(
            pipeline.partition_group("profile", group),
            pipeline.partition_group("profile", group),
        )
        self.assertEqual(
            pipeline.text_tokens("Python engineering Python 123"),
            pipeline.text_tokens("Python engineering Python 123"),
        )
        self.assertNotIn("123", pipeline.text_tokens("Python 123"))


class DenseRankingTests(unittest.TestCase):
    def test_exact_topk_tie_breaking_and_nonfinite_rejection(self):
        import numpy as np
        from dense_rank import rank_dense

        vectors = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        self.assertEqual(
            rank_dense(
                vectors, ["z", "a", "b", "c"], np.array([1, 0], dtype=np.float32), 2
            ),
            [("a", 1.0), ("z", 1.0)],
        )
        vectors[0, 0] = np.nan
        with self.assertRaises(ValueError):
            rank_dense(
                vectors, ["z", "a", "b", "c"], np.array([1, 0], dtype=np.float32), 2
            )


if __name__ == "__main__":
    unittest.main()
