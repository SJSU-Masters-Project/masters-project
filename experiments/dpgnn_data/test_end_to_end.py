"""Small synthetic Parquets test split guards and repeatable public exports."""

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

import pipeline
import pyarrow as pa
import pyarrow.parquet as pq


class FixturePipelineTests(unittest.TestCase):
    def test_build_and_repeatable_bidirectional_pool_excludes_historical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = root / "jobs.parquet"
            profiles = root / "profiles.parquet"
            jrows = [
                {
                    "id": f"j{i}",
                    "Position": "Engineer",
                    "Long Description": f"python engineering systems opportunity {i}",
                    "Primary Keyword": "tech",
                }
                for i in range(80)
            ]
            prows = [
                {
                    "id": f"p{i}",
                    "Position": "Engineer",
                    "CV": f"python engineering systems experience {i}",
                    "Looking For": "remote opportunity",
                    "Primary Keyword": "tech",
                }
                for i in range(80)
            ]
            # The duplicate of one historical document must also be historical.
            jrows[1]["Long Description"] = jrows[0]["Long Description"]
            pq.write_table(pa.Table.from_pylist(jrows), jobs)
            pq.write_table(pa.Table.from_pylist(prows), profiles)
            lock = root / "lock.json"
            lock.write_text(
                json.dumps(
                    {
                        "djinni": {
                            "jobs": {"sha256": pipeline.digest(jobs)},
                            "profiles": {"sha256": pipeline.digest(profiles)},
                        }
                    }
                )
            )
            labels = root / "pairs"
            labels.mkdir()
            (labels / "final_labels.csv").write_text(
                "pair_id,split,job_id,cv_id,label\nold,test,j0,p0,1\n"
            )
            out = root / "out"
            args = argparse.Namespace(
                jobs=jobs,
                profiles=profiles,
                lock=lock,
                labels_dir=labels,
                bundle=root / "absent",
                output=out,
                queries_per_split=2,
                top_k=3,
                pilot_size=30,
                dense_runs=None,
                dense_cache=None,
                allow_missing_history=True,
            )
            with self.assertRaises(FileNotFoundError):
                pipeline.history_from_inputs(labels, root / "absent")
            pipeline.build(args)
            with (out / "split_manifest.csv").open() as f:
                split = {
                    (r["side"], r["entity_id"]): r["split"] for r in csv.DictReader(f)
                }
            self.assertEqual(split["job", "j0"], "historical")
            self.assertEqual(split["job", "j1"], "historical")
            pipeline.run_retrieval(args)
            with (out / "judging_pool.csv").open() as f:
                rows = list(csv.DictReader(f))
            with (out / "sealed_test_pool.csv").open() as f:
                test_rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            for row in rows + test_rows:
                job, profile = row["job_id"], row["profile_id"]
                self.assertEqual(
                    row["split"],
                    pipeline.pair_partition(
                        split["job", job], split["profile", profile]
                    ),
                )
                self.assertNotEqual(row["split"], "historical")
                if row["split"] == "train":
                    self.assertTrue(
                        pipeline.training_eligible(
                            split["job", job], split["profile", profile]
                        )
                    )
            self.assertEqual(
                (out / "sealed_test_pool.csv").stat().st_mode & 0o777, 0o600
            )
            again = root / "again"
            again.mkdir()
            (again / "index.sqlite").symlink_to(out / "index.sqlite")
            (again / "split_manifest.csv").symlink_to(out / "split_manifest.csv")
            args.output = again
            pipeline.run_retrieval(args)
            for name in [
                "query_manifest.csv",
                "retrieval_runs.csv",
                "judging_pool.csv",
                "development_pilot.csv",
                "sealed_test_pool.csv",
                "shortlist_baselines.csv",
            ]:
                self.assertEqual(
                    (out / name).read_bytes(), (again / name).read_bytes(), name
                )

            # Synthetic vectors exercise two-method union and shared shortlist integrity.
            import sys
            from unittest.mock import patch

            import dense_rank
            import numpy as np

            cache = root / "synthetic_dense"
            cache.mkdir()
            identity = {
                "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                "source_sha256": {
                    "job": pipeline.digest(jobs),
                    "profile": pipeline.digest(profiles),
                },
            }
            meta = {
                "status": "complete",
                "identity": identity,
                "counts": {"job": 80, "profile": 80},
                "embedding_file_sha256": {},
                "id_file_sha256": {},
            }
            rng = np.random.default_rng(5)
            for side, records in [("job", jrows), ("profile", prows)]:
                vec = rng.normal(size=(80, 384)).astype(np.float32)
                vec /= np.linalg.norm(vec, axis=1, keepdims=True)
                np.save(cache / f"{side}_embeddings.npy", vec)
                pipeline.write_csv(
                    cache / f"{side}_ids.csv",
                    ["entity_id"],
                    [{"entity_id": item["id"]} for item in records],
                )
                meta["embedding_file_sha256"][side] = pipeline.digest(
                    cache / f"{side}_embeddings.npy"
                )
                meta["id_file_sha256"][side] = pipeline.digest(
                    cache / f"{side}_ids.csv"
                )
            (cache / "dense_metadata.json").write_text(json.dumps(meta))
            with patch.object(
                sys,
                "argv",
                [
                    "dense_rank",
                    "--dense",
                    str(cache),
                    "--queries",
                    str(out / "query_manifest.csv"),
                    "--split-manifest",
                    str(out / "split_manifest.csv"),
                    "--output",
                    str(cache),
                    "--top-k",
                    "3",
                ],
            ):
                dense_rank.main()
            with (out / "query_manifest.csv").open() as f:
                bad_queries = list(csv.DictReader(f))
            bad_queries[0]["split"] = "historical"
            bad_query_file = root / "bad_query.csv"
            pipeline.write_csv(
                bad_query_file, ["direction", "query_id", "split"], bad_queries
            )
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "dense_rank",
                        "--dense",
                        str(cache),
                        "--queries",
                        str(bad_query_file),
                        "--split-manifest",
                        str(out / "split_manifest.csv"),
                        "--output",
                        str(root / "should_not_write"),
                    ],
                ),
                self.assertRaises(ValueError),
            ):
                dense_rank.main()
            self.assertFalse((root / "should_not_write").exists())
            combined = root / "combined"
            combined.mkdir()
            (combined / "index.sqlite").symlink_to(out / "index.sqlite")
            (combined / "split_manifest.csv").symlink_to(out / "split_manifest.csv")
            args.output = combined
            args.dense_runs = cache / "dense_retrieval_runs.csv"
            args.dense_cache = cache
            pipeline.run_retrieval(args)
            with (combined / "retrieval_runs.csv").open() as f:
                methods = {r["method"] for r in csv.DictReader(f)}
            self.assertEqual(methods, {"bm25_fts5", "minilm_cosine_v1"})
            with (combined / "shortlist_baselines.csv").open() as f:
                methods = {r["method"] for r in csv.DictReader(f)}
            self.assertEqual(
                methods, {"bm25_fts5_same_shortlist", "minilm_cosine_v1_same_shortlist"}
            )
            with (combined / "judging_pool.csv").open() as f:
                combined_rows = list(csv.DictReader(f))
            self.assertTrue(
                any(
                    any(
                        src["method"] == "minilm_cosine_v1"
                        for src in json.loads(r["sources"])
                    )
                    for r in combined_rows
                )
            )
            for row in combined_rows:
                self.assertEqual(
                    row["split"],
                    pipeline.pair_partition(
                        split["job", row["job_id"]], split["profile", row["profile_id"]]
                    ),
                )

            # Exported vectors use Agent 3's IDs/embeddings NPZ contract, never labels.
            import export_embeddings

            features = root / "features"
            with patch.object(
                sys,
                "argv",
                [
                    "export_embeddings",
                    "--dense",
                    str(cache),
                    "--pairs",
                    str(combined / "development_pilot.csv"),
                    "--output",
                    str(features),
                ],
            ):
                export_embeddings.main()
            with np.load(features / "job_minilm.npz", allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"ids", "embeddings"})
                self.assertEqual(data["embeddings"].shape, (len(data["ids"]), 384))

            # Score an independently selected pilot in both directions; reject leaks.
            import score_shortlist

            baseline = root / "external_pilot_baseline.csv"
            call = [
                "score_shortlist",
                "--pairs",
                str(combined / "development_pilot.csv"),
                "--index-dir",
                str(out),
                "--jobs",
                str(jobs),
                "--profiles",
                str(profiles),
                "--output",
                str(baseline),
            ]
            with patch.object(sys, "argv", call):
                score_shortlist.main()
            with (combined / "development_pilot.csv").open() as f:
                pilot = list(csv.DictReader(f))
            with baseline.open() as f:
                baseline_rows = list(csv.DictReader(f))
            self.assertEqual(len(baseline_rows), 2 * len(pilot))
            self.assertEqual(
                {r["direction"] for r in baseline_rows},
                {"candidate_to_job", "employer_to_candidate"},
            )
            forbidden = root / "bad_pairs.csv"
            forbidden.write_text("job_id,profile_id,split\nj0,p0,train\n")
            call[2] = str(forbidden)
            call[-1] = str(root / "must_not_exist.csv")
            with patch.object(sys, "argv", call), self.assertRaises(ValueError):
                score_shortlist.main()
            self.assertFalse((root / "must_not_exist.csv").exists())

            paired = root / "external_pilot_both.csv"
            call[2] = str(combined / "development_pilot.csv")
            call[-1] = str(paired)
            call.extend(["--dense-cache", str(cache)])
            with patch.object(sys, "argv", call):
                score_shortlist.main()
            with paired.open() as f:
                both = list(csv.DictReader(f))
            self.assertEqual(len(both), 4 * len(pilot))
            self.assertEqual(
                {r["method"] for r in both},
                {"bm25_fts5_same_shortlist", "minilm_cosine_v1_same_shortlist"},
            )
