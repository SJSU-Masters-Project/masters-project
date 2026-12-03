"""Test setup. All fixture texts below are SYNTHETIC (invented), never Djinni data."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # .../experiments

from dpgnn_labels.sources import DictStore  # noqa: E402
from dpgnn_labels.votes import PairContext  # noqa: E402

JOB_LONG = (
    "Requirements: Strong Python experience with Django. SQL database skills. "
    "5+ years of backend development. We offer remote work and a flexible schedule."
)
JOB_POSITION = "Senior Python Developer"
LOOKING_FOR = "Looking for a remote backend Python role in a product company. Not interested in outsourcing."
CV = (
    "Backend developer with 6 years of Python and Django experience. Built SQL reporting services "
    "and REST APIs.  Worked with  Docker and Linux. " + LOOKING_FOR
)


@pytest.fixture
def store():
    jobs = {
        "J1": {"Long Description": JOB_LONG, "Position": JOB_POSITION, "Exp Years": "5", "English Level": ""},
        "J2": {"Long Description": "Office based role in Berlin. Must work on site five days a week.",
               "Position": "Frontend Engineer"},
    }  # fmt: skip
    profiles = {
        "P1": {"CV": CV, "Looking For": LOOKING_FOR, "Experience Years": "6", "English Level": ""},
        "P2": {"CV": "Short text.", "Looking For": ""},  # no stated preference
    }
    return DictStore(jobs, profiles)


@pytest.fixture
def ctx(store):
    return PairContext.build(store, "J1", "P1")
