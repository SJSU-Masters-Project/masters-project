"""The endpoint-only qualification checks, with a stand-in gateway."""
import json

import pytest

from qualify import checks
from screening.mechanisms import T_SYSTEM, U_SYSTEM


def _calls(tmp_path, n=6):
    rows = []
    for i in range(n):
        rows.append({"hash": f"u{i}", "system": U_SYSTEM, "error": None,
                     "user": f'<term>t{i}</term>\n<context>c</context>\n<skill id="s0">a: b</skill>\n'
                             f'<passage id="p0" title="T">lead</passage>',
                     "reply": {"outcome": "esco_skill", "esco_id": "s0", "passage_id": "p0", "confidence": "high"}})
        rows.append({"hash": f"t{i}", "system": T_SYSTEM, "error": None,
                     "user": f'<resume>r{i}</resume>\n<held_skill id="e0" relation="sibling">x</held_skill>',
                     "reply": {"supported": i % 2 == 0, "evidence_id": "e0" if i % 2 == 0 else None, "quote": "r",
                               "confidence": "high"}})
    rows.append({**rows[0], "reply": {"outcome": "not_a_skill"}})  # answered two ways: left out
    path = tmp_path / "llm_calls.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path, {r["hash"]: r for r in rows[:-1]}


class Stub:
    """Answers each prompt with the logged reply, or flips agent T's decision when asked to."""

    def __init__(self, logged, flip_t=False):
        self.by_user, self.flip_t = {r["user"]: r["reply"] for r in logged.values()}, flip_t

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        reply = dict(self.by_user[user])
        if self.flip_t and system == T_SYSTEM:
            reply["supported"] = not reply["supported"]
            reply["evidence_id"] = "e0" if reply["supported"] else None
        return reply

    def _post(self, body):
        return {}


def test_load_calls_drops_prompts_answered_two_ways(tmp_path):
    path, _ = _calls(tmp_path)
    calls = checks.load_calls(path)
    assert "u0" not in calls and {c["agent"] for c in calls.values()} == {"u", "t"}


@pytest.mark.parametrize("flip, passed", [(False, True), (True, False)])
def test_replay_agreement_and_its_interval(tmp_path, monkeypatch, flip, passed):
    path, logged = _calls(tmp_path, n=12)
    monkeypatch.setattr(checks, "REPORTS", tmp_path)
    monkeypatch.setattr(checks, "gateway", lambda v: (Stub(logged, flip_t=flip), {}))
    report = json.loads(checks.replay(path, "v1", n=4, floor=0.3).read_text())
    assert report["result"]["u"]["agree"] == 4
    assert report["passed"] is passed
    assert report["result"]["t"]["agree"] == (0 if flip else 4)


def test_wilson_matches_the_study():
    lo, hi = checks.wilson(270, 300)
    assert round(lo, 4) == 0.8608 and round(hi, 4) == 0.9291  # wscr.stats.wilson(270, 300)
