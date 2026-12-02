"""Frozen replay vs live inference must stay structurally separate (no frozen fallback).

The frozen bundle is read in a subprocess with the ML interpreter (pyarrow lives there). Only
IDs are exchanged, never texts, scores or quotes.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

BUNDLE = os.environ.get("SCREENING_RUN_BUNDLE")
FORBIDDEN_IN_LIVE_CODE = (
    "screening_bundle",
    "rescored3",
    "scores.parquet",
    "run-bundle",
    "FrozenBundle",
)
LIVE_CODE = (
    "services/screening_worker",
    "backend/api/views/screening.py",
    "backend/api/repositories/screening.py",
    "backend/api/serializers/screening.py",
)


@pytest.fixture(scope="module")
def frozen_ids(cfg):
    if not BUNDLE:
        pytest.skip("SCREENING_RUN_BUNDLE not set: frozen-ID disjointness not checked")
    code = (
        "import json,sys;from services.screening_bundle import FrozenBundle;"
        "b=FrozenBundle(sys.argv[1]);ids={'jobs':set(),'profiles':set()}\n"
        "for r in b.roles():\n"
        "    for p in b.run(r).pairs():\n"
        "        ids['jobs'].add(p.job_id);ids['profiles'].add(p.profile_id)\n"
        "print(json.dumps({k:sorted(v) for k,v in ids.items()}))"
    )
    qa_root = Path(__file__).resolve().parents[2]  # this branch holds services/screening_bundle
    pp = os.pathsep.join(
        [str(qa_root)]
        + [p for p in os.environ.get("QA_FROZEN_EXTRA_PYTHONPATH", "").split(os.pathsep) if p]
    )
    cp = subprocess.run(
        [cfg.worker_py, "-c", code, BUNDLE],
        env={**os.environ, "PYTHONPATH": pp, "PYTHONWARNINGS": "ignore"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert cp.returncode == 0, cp.stderr[-800:]
    out = json.loads(cp.stdout.strip().splitlines()[-1])
    return {k: set(v) for k, v in out.items()}


def test_live_demo_native_ids_are_disjoint_from_every_frozen_pair(world, frozen_ids):
    live_jobs = set(world["id_map"]["jobs"])
    live_cvs = set(world["id_map"]["cvs"])
    assert live_jobs and live_cvs
    assert not live_jobs & frozen_ids["jobs"], "a live job is also a frozen-bundle job"
    assert not live_cvs & frozen_ids["profiles"], "a live CV is also a frozen-bundle profile"


def test_no_screening_run_is_ever_frozen_mode(stack, world):
    modes = stack.db.screening_runs.distinct("execution_mode")
    assert set(modes) <= {"live"}, modes
    for row in stack.db.screening_runs.find(
        {"result": {"$ne": None}}, {"result.execution_mode": 1}
    ):
        assert row["result"]["execution_mode"] == "live"


def test_live_code_paths_never_reference_the_frozen_bundle(cfg):
    hits = []
    for rel in LIVE_CODE:
        root = cfg.repo / rel
        files = [root] if root.is_file() else list(root.rglob("*.py")) if root.exists() else []
        for f in files:
            if "tests" in f.parts:
                continue
            text = f.read_text(errors="replace")
            hits += [f"{f.relative_to(cfg.repo)}:{w}" for w in FORBIDDEN_IN_LIVE_CODE if w in text]
    assert not hits, f"live path references frozen replay: {hits}"
    missing = [r for r in LIVE_CODE if not (cfg.repo / r).exists()]
    assert not missing, f"checkout under test is missing live code (not integrated yet?): {missing}"
