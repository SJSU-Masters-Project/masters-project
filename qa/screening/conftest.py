"""Screening acceptance fixtures: real server, real worker, guarded dedicated database."""

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qs_lib as qs  # noqa: E402
from llm_proxy import CountingProxy  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


@pytest.fixture(scope="session")
def cfg():
    return qs.m.Config()


@pytest.fixture(scope="session")
def proxy():
    """Independent counting proxy in front of the REAL LLM endpoint (if one is configured)."""
    upstream = os.environ.get("SCREENING_LLM_BASE_URL")
    if not upstream or os.environ.get("QA_LLM_PROXY") == "0":
        yield None
        return
    p = CountingProxy(upstream).start()
    yield p
    p.stop()


@pytest.fixture(scope="session")
def worker_env(proxy):
    """Extra worker env: route LLM traffic through the counting proxy when one exists."""
    return {"SCREENING_LLM_BASE_URL": proxy.base_url} if proxy else {}


@pytest.fixture(scope="session")
def stack(cfg):
    run = f"{int(time.time())}"
    st = qs.ScreeningStack(cfg, f"{qs.DB_PREFIX}{run}_{os.getpid()}", OUT / f"session-{run}")
    st.start()
    qs.note(f"server http://127.0.0.1:{st.port} db={st.db_name} repo={cfg.repo}")
    yield st
    st.stop()
    if os.environ.get("QA_KEEP_DB") != "1":
        st.drop_db()


@pytest.fixture(scope="session")
def world(stack, cfg):
    return qs.seed_screening_world(stack, cfg, n_jobs=3, n_candidates=2)


@pytest.fixture(scope="session")
def A(world):
    return world["candidates"]["A"]


@pytest.fixture(scope="session")
def B(world):
    return world["candidates"]["B"]


@pytest.fixture(scope="session")
def jobs(world):
    return world["jobs"]
