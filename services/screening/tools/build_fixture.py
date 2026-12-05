"""Build the parity fixture from the screening study's TalentCLEF calibration run.

    uv run python tools/build_fixture.py <calibration run dir> [<out dir>]

Picks 5 jobs and 10 resumes for each (50 pairs), chosen to cover agent U's exact-label and agent paths and its
placement rejections, and agent T's inferred, rejected-quote, not-supported and no-licence outcomes, while avoiding
every prompt the study answered twice with different replies and every call that ended in an error. Writes, under
`fixtures/parity/`:

    jobs.parquet, job_spans.parquet           the postings and their stored spans
    resumes.parquet, profile_spans.parquet    the resumes (TalentCLEF, CC BY 4.0) and their stored spans
    resolutions.parquet, inferences.parquet   the study's agent U and agent T records for those resumes and pairs
    scores.parquet                            the study's four scores for each pair
    t_replies.jsonl                           agent T replies keyed by prompt hash, for every call those pairs made
    u_calls.jsonl                             agent U calls of those resumes: term, context, passages, reply, and
                                              the skill label and passage title the reply chose

Agent T prompts are rebuilt with the ported code to find their logged replies, so a prompt the port builds
differently from the study has no reply and the build stops. Running it twice gives byte-identical files.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from screening.esco_graph import EscoGraph
from screening.link import THRESHOLD
from screening.llm import LLMError, prompt_hash
from screening.mechanisms import Inferrer
from screening.pipeline import context_of, job_requirements, linked_rows, profile_evidence

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "parity"
N_JOBS, PER_JOB = 5, 10
U_PROMPT = re.compile(r"<term>(.*?)</term>\n<context>(.*?)</context>\n", re.S)
PASSAGE = re.compile(r'<passage id="p\d+" title="(.*?)">(.*?)</passage>', re.S)
SKILL = re.compile(r'<skill id="(s\d+)">(.*?): ', re.S)


def read_calls(path):
    """Every logged call, and the hashes that must be avoided: errors and prompts answered two different ways."""
    calls, replies = {}, defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            replies[c["hash"]].add(json.dumps(c["reply"], sort_keys=True))
            if c["error"] is not None:
                replies[c["hash"]].add("error")
            calls.setdefault(c["hash"], c)
    bad = {h for h, r in replies.items() if len(r) > 1 or "error" in r}
    return calls, bad


class Recorder:
    """A client that answers from the logged replies by prompt hash and remembers which hashes it was asked."""

    def __init__(self, calls):
        self.calls, self.asked = calls, []

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        h = prompt_hash(system, user)
        self.asked.append(h)
        c = self.calls.get(h)
        if c is None:
            raise KeyError(f"prompt {h} was not logged by the study: the port builds a different prompt")
        if c["error"] is not None:
            raise LLMError(c["error"])
        return c["reply"]


def t_tasks(jid, pid, reqs, base_ev, held_text, held_plus, resolved):
    for r in sorted(set(reqs.get(jid, {})) - set(base_ev.get(pid, {}))):
        yield jid, pid, r, "base", held_text.get(pid, {})
        if resolved.get(pid):
            yield jid, pid, r, "both", held_plus


def load_run(run):
    """The calibration run's records and two lookups: the logged agent U prompts of a resume's unlinked terms,
    and the agent T prompts of a pair as this code rebuilds them (None when one was never logged)."""
    from types import SimpleNamespace
    run = Path(run)
    cfg = json.loads((run / "manifest.json").read_text())["config"]
    inputs = run.parent / Path(cfg["resumes_file"]).parent.name
    jobs = pd.read_parquet(run / "jobs.parquet")
    job_spans = pd.read_parquet(run / "job_spans.parquet")
    prof_spans = pd.read_parquet(run / "profile_spans.parquet")
    res = pd.read_parquet(run / "resolutions.parquet")
    inf = pd.read_parquet(run / "inferences.parquet")
    scores = pd.read_parquet(run / "scores.parquet")
    resumes = pd.read_parquet(inputs / "resumes.parquet").set_index("id").text
    calls, bad = read_calls(run / "llm_calls.jsonl")

    u_by_key = {}
    for h, c in calls.items():
        m = U_PROMPT.match(c["user"])
        if m and c["system"].startswith("You classify a term"):
            u_by_key.setdefault((m.group(1), m.group(2)), []).append(h)

    reqs, _ = job_requirements(jobs.set_index("id").text.to_dict(), job_spans)
    base_ev = profile_evidence(prof_spans)
    held_text = {pid: {u: r.text for r, u in linked_rows(g, THRESHOLD) if u} for pid, g in prof_spans.groupby("doc_id")}
    resolved = res[res.outcome == "esco_skill"].groupby("profile_id").uri.apply(set).to_dict()
    unlinked = prof_spans[prof_spans.similarity <= THRESHOLD]

    def u_hashes(pid):
        text = resumes[pid]
        keys = {(r.text, context_of(text, r.start)[:600]) for r in unlinked[unlinked.doc_id == pid].itertuples()}
        return sorted(h for k in keys for h in u_by_key.get(k, []))

    def held_plus(pid):
        h = dict(held_text.get(pid, {}))
        for row in res[(res.profile_id == pid) & (res.outcome == "esco_skill")].itertuples():
            h.setdefault(row.uri, row.term)
        return h

    graph = EscoGraph()

    def pair_t_hashes(jid, pid):
        rec = Recorder(calls)
        inferrer = Inferrer(graph, rec)
        plus = held_plus(pid)
        for _, _, r, _, held in t_tasks(jid, pid, reqs, base_ev, held_text, plus, resolved):
            try:
                inferrer.infer(resumes[pid], r, held, None)
            except KeyError:
                return None
        return rec.asked

    return SimpleNamespace(jobs=jobs, job_spans=job_spans, prof_spans=prof_spans, res=res, inf=inf, scores=scores,
                           resumes=resumes, calls=calls, bad=bad, u_hashes=u_hashes, pair_t_hashes=pair_t_hashes)


def prompts_by_pair(run, n, seed):
    """{(job, profile): sorted prompt hashes} for n pairs drawn at random from the run."""
    import random
    r = load_run(run)
    pairs = random.Random(seed).sample(sorted(zip(r.scores.job_id, r.scores.profile_id)), n)
    return {(j, p): sorted(set(r.u_hashes(p)) | set(r.pair_t_hashes(j, p) or [])) for j, p in pairs}


def main(run, out=OUT):
    r = load_run(run)
    out = Path(out)
    jobs, job_spans, prof_spans, res, inf, scores = r.jobs, r.job_spans, r.prof_spans, r.res, r.inf, r.scores
    resumes, calls, bad, u_hashes, pair_t_hashes = r.resumes, r.calls, r.bad, r.u_hashes, r.pair_t_hashes

    # jobs: the five with the most accepted inferences, ties by id
    inferred = inf[inf.status == "inferred"].groupby("job_id").size()
    chosen_jobs = sorted(jobs.id, key=lambda j: (-int(inferred.get(j, 0)), j))[:N_JOBS]
    statuses = inf.groupby(["job_id", "profile_id"]).status.apply(set).to_dict()
    paths = res.groupby("profile_id").path.apply(set).to_dict()
    want_t = ["inferred", "rejected_quote", "not_supported", "no_licence"]
    want_u = ["alias", "agent", "placement_rejected", "no_passages", "no_citation"]
    pairs, t_hashes, u_cache = [], set(), {}
    for jid in chosen_jobs:
        pool = sorted(scores[scores.job_id == jid].profile_id)
        picked = []
        seen_t, seen_u = set(), set()
        while len(picked) < PER_JOB:
            def gain(pid, jid=jid, seen_t=seen_t, seen_u=seen_u):
                st, pa = statuses.get((jid, pid), set()), paths.get(pid, set())
                return (len((st & set(want_t)) - seen_t) + len((pa & set(want_u)) - seen_u),
                        len(inf[(inf.job_id == jid) & (inf.profile_id == pid) & (inf.status == "inferred")]), pid)
            ranked = sorted((p for p in pool if p not in picked), key=gain, reverse=True)
            for pid in ranked:
                if "model_error" in statuses.get((jid, pid), set()):
                    continue
                if pid not in u_cache:
                    u_cache[pid] = u_hashes(pid)
                if set(u_cache[pid]) & bad:
                    continue
                th = pair_t_hashes(jid, pid)
                if th is None or set(th) & bad:
                    continue
                picked.append(pid)
                seen_t |= statuses.get((jid, pid), set())
                seen_u |= paths.get(pid, set())
                t_hashes |= set(th)
                break
            else:
                raise SystemExit(f"job {jid}: fewer than {PER_JOB} usable resumes")
        pairs += [(jid, p) for p in picked]

    pair_df = pd.DataFrame(pairs, columns=["job_id", "profile_id"])
    pids = sorted(set(pair_df.profile_id))
    keep_pair = lambda d: d.merge(pair_df, on=["job_id", "profile_id"])  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)

    def save(df, name, sort):
        df.sort_values(sort).reset_index(drop=True).to_parquet(out / name, index=False)

    save(jobs[jobs.id.isin(chosen_jobs)], "jobs.parquet", ["id"])
    save(job_spans[job_spans.doc_id.isin(chosen_jobs)], "job_spans.parquet", ["doc_id", "start", "end", "kind"])
    save(pd.DataFrame({"id": pids, "text": [resumes[p] for p in pids]}), "resumes.parquet", ["id"])
    save(prof_spans[prof_spans.doc_id.isin(pids)], "profile_spans.parquet", ["doc_id", "start", "end", "kind"])
    save(res[res.profile_id.isin(pids)], "resolutions.parquet", ["profile_id", "start", "term"])
    save(keep_pair(inf), "inferences.parquet", ["job_id", "profile_id", "requirement", "run"])
    save(keep_pair(scores), "scores.parquet", ["job_id", "profile_id"])
    with open(out / "t_replies.jsonl", "w", encoding="utf-8") as f:
        for h in sorted(t_hashes):
            c = calls[h]
            f.write(json.dumps({"hash": h, "reply": c["reply"], "usage": c["usage"]}, sort_keys=True) + "\n")
    with open(out / "u_calls.jsonl", "w", encoding="utf-8") as f:
        for h in sorted({h for p in pids for h in u_cache[p]}):
            c = calls[h]
            term, context = U_PROMPT.match(c["user"]).groups()
            passages = [{"title": t, "lead": lead} for t, lead in PASSAGE.findall(c["user"])]
            skills = dict(SKILL.findall(c["user"]))
            reply = c["reply"] or {}
            chosen = {"skill": skills.get(reply.get("esco_id") or ""),
                      "passage": passages[int(reply["passage_id"][1:])]["title"]
                      if (reply.get("passage_id") or "").startswith("p") else None}
            f.write(json.dumps({"hash": h, "term": term, "context": context, "passages": passages,
                                "reply": c["reply"], "chosen": chosen, "usage": c["usage"]}, sort_keys=True) + "\n")
    print(f"{len(pair_df)} pairs, {len(pids)} resumes, {len(chosen_jobs)} jobs, {len(t_hashes)} agent T calls, "
          f"{sum(1 for _ in open(out / 'u_calls.jsonl'))} agent U calls -> {out}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
