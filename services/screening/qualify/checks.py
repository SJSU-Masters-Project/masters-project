"""Qualification checks that need only the model endpoint: run against the study's logged prompts from its
TalentCLEF calibration run (`llm_calls.jsonl`), through the gateway, with the version's LLM pins.

    python -m qualify.checks test0 <llm_calls.jsonl> <version> [--n 100]
        reasoning really off: zero reasoning tokens, no think text, prompt tokens equal to the local count under the
        Qwen3 template with thinking off, mean output tokens within 20% of the study's (32 for U, 37 for T)
    python -m qualify.checks replay <llm_calls.jsonl> <version> [--n 300]
        agreement with the study's decisions on n agent U and n agent T prompts (T drawn evenly from accepted and
        rejected replies), with Wilson 95% intervals; prompts answered two ways or with an error are left out
    python -m qualify.checks stability <calibration run dir> <version> [--pairs 200]
        every agent prompt of 200 calibration pairs (rebuilt with this code, as in the parity fixture) sent twice;
        a pair is stable when every decision repeats
    python -m qualify.checks profile <resumes.parquet> <version> [--n 100]
        share of profile-suggestion values found in the resume text, before the worker's check

Each writes a JSON report to qualify/reports/<version>-<check>.json with `passed`. The key is read from
OPENROUTER_API_KEY (or its SSM parameter); LLM_URL points the gateway at another endpoint. Nothing is tuned on
these items.
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from screening.llm import BudgetStop, Gateway, LLMError, Outage

REPORTS = Path(__file__).resolve().parent / "reports"
U_MARK, T_MARK = "You classify a term", "You decide whether a resume shows"
STUDY_OUTPUT_TOKENS = {"u": 32, "t": 37}
SEED = 20261202


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    centre, half = 2 * k + z * z, z * math.sqrt(z * z + 4 * k * (1 - k / n))
    return ((centre - half) / (2 * (n + z * z)), (centre + half) / (2 * (n + z * z)))


def load_calls(path):
    """{hash: call} of usable agent calls (one reply, no error), each tagged u or t."""
    replies, calls = defaultdict(set), {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            replies[c["hash"]].add(json.dumps(c["reply"], sort_keys=True) if c["error"] is None else "error")
            if c["system"].startswith(U_MARK):
                c["agent"] = "u"
            elif c["system"].startswith(T_MARK):
                c["agent"] = "t"
            else:
                continue
            calls.setdefault(c["hash"], c)
    return {h: c for h, c in calls.items() if len(replies[h]) == 1 and "error" not in replies[h]}


def decision(agent, reply):
    """What the reply decides: U the outcome and the chosen skill; T whether supported and on which held skill."""
    if reply is None:
        return None
    if agent == "u":
        return (reply.get("outcome"), reply.get("esco_id") if reply.get("outcome") == "esco_skill" else None)
    return (bool(reply.get("supported")), reply.get("evidence_id") if reply.get("supported") else None)


def gateway(version):
    from screening.settings import secret
    from screening.versions import load
    record = load(version)
    return Gateway(record["llm"], key=secret("OPENROUTER_API_KEY"), url=secret("LLM_URL")), record


def ask(gw, call):
    """(reply, usage, raw content) for one logged prompt; reply is None for an unusable answer."""
    import re

    from screening.mechanisms import t_schema, u_schema
    if call["agent"] == "u":
        skills = re.findall(r'<skill id="(s\d+)">', call["user"])
        passages = re.findall(r'<passage id="(p\d+)"', call["user"])
        schema, name, tokens = u_schema(skills, passages), "resolution", 120
    else:
        schema, name, tokens = t_schema(re.findall(r'<held_skill id="(e\d+)"', call["user"])), "inference", 200
    seen = {}
    original = gw._post

    def keep(body):
        out = original(body)
        seen["payload"] = out
        return out
    gw._post = keep
    try:
        reply = gw.json(call["system"], call["user"], schema, name=name, max_tokens=tokens)
    except LLMError:
        reply = None
    finally:
        gw._post = original
    payload = seen.get("payload") or {}
    content = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return reply, payload.get("usage") or {}, content


def write(version, check, report):
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{version}-{check}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))
    return path


def local_prompt_tokens(system, user, tokenizer):
    ids = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                        add_generation_prompt=True, enable_thinking=False, tokenize=True)
    return len(ids)


def test0(calls_path, version, n=100):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    calls = load_calls(calls_path)
    rng = random.Random(SEED)
    picked = [calls[h] for a in ("u", "t") for h in rng.sample(sorted(h for h, c in calls.items()
                                                                      if c["agent"] == a), n // 2)]
    gw, _ = gateway(version)
    items, out_tokens = [], defaultdict(list)
    for c in picked:
        reply, usage, content = ask(gw, c)
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        items.append({"hash": c["hash"], "agent": c["agent"], "reasoning_tokens": reasoning,
                      "think_text": "<think>" in content, "prompt_tokens": usage.get("prompt_tokens"),
                      "local_prompt_tokens": local_prompt_tokens(c["system"], c["user"], tokenizer),
                      "output_tokens": usage.get("completion_tokens")})
        out_tokens[c["agent"]].append(usage.get("completion_tokens") or 0)
    means = {a: sum(v) / len(v) for a, v in out_tokens.items()}
    checks = {
        "reasoning_tokens_all_zero": all(i["reasoning_tokens"] == 0 for i in items),
        "no_think_text": not any(i["think_text"] for i in items),
        "prompt_tokens_equal_local_count": all(i["prompt_tokens"] == i["local_prompt_tokens"] for i in items),
        **{f"mean_output_tokens_{a}_within_20pct": abs(means[a] - STUDY_OUTPUT_TOKENS[a])
           <= 0.2 * STUDY_OUTPUT_TOKENS[a] for a in means},
    }
    return write(version, "test0", {"check": "test0", "n": len(items), "mean_output_tokens": means,
                                    "checks": checks, "passed": all(checks.values()), "items": items})


def replay(calls_path, version, n=300, floor=0.80):
    calls = load_calls(calls_path)
    rng = random.Random(SEED)
    u = rng.sample(sorted(h for h, c in calls.items() if c["agent"] == "u"), n)
    t_yes = sorted(h for h, c in calls.items() if c["agent"] == "t" and (c["reply"] or {}).get("supported"))
    t_no = sorted(h for h, c in calls.items() if c["agent"] == "t" and not (c["reply"] or {}).get("supported"))
    t = rng.sample(t_yes, n // 2) + rng.sample(t_no, n - n // 2)
    gw, _ = gateway(version)
    result, items = {}, []
    for agent, hashes in (("u", u), ("t", t)):
        same = 0
        for h in hashes:
            c = calls[h]
            reply, _, _ = ask(gw, c)
            agree = decision(agent, reply) == decision(agent, c["reply"])
            same += agree
            items.append({"hash": h, "agent": agent, "agree": agree})
        lo, hi = wilson(same, len(hashes))
        result[agent] = {"n": len(hashes), "agree": same, "share": same / len(hashes), "wilson95": [lo, hi]}
    passed = all(r["wilson95"][0] >= floor for r in result.values())
    return write(version, "replay", {"check": "replay", "criterion": f"Wilson 95% lower bound >= {floor}",
                                     "result": result, "passed": passed, "items": items})


def pair_prompts(run_dir, pairs, seed=SEED):
    """{(job, profile): [prompt hashes]} for a random sample of the run's pairs: agent T prompts rebuilt with this
    code and the logged agent U prompts of the profile's unlinked terms (tools/build_fixture.py's method)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_fixture", Path(__file__).resolve().parents[1] / "tools"
                                                  / "build_fixture.py")
    bf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bf)
    return bf.prompts_by_pair(Path(run_dir), pairs, seed)


def stability(run_dir, version, pairs=200, keep=197):
    calls = load_calls(Path(run_dir) / "llm_calls.jsonl")
    by_pair = pair_prompts(run_dir, pairs)
    gw, _ = gateway(version)
    stable, items = 0, []
    for key, hashes in sorted(by_pair.items()):
        usable = [h for h in hashes if h in calls]
        first = [decision(calls[h]["agent"], ask(gw, calls[h])[0]) for h in usable]
        second = [decision(calls[h]["agent"], ask(gw, calls[h])[0]) for h in usable]
        stable += first == second
        items.append({"pair": list(key), "prompts": len(usable), "stable": first == second})
    return write(version, "stability", {"check": "stability", "pairs": len(by_pair), "stable": stable,
                                        "criterion": f"at least {keep} of {pairs} pairs repeat every decision",
                                        "passed": stable >= keep and len(by_pair) == pairs, "items": items})


def profile(resumes_path, version, n=100, mark=0.95):
    import pandas as pd

    from screening.handlers import P_SCHEMA, P_SYSTEM, checked_suggestion
    texts = pd.read_parquet(resumes_path).set_index("id").text
    rng = random.Random(SEED)
    ids = rng.sample(sorted(texts.index), min(n, len(texts)))
    gw, _ = gateway(version)
    kept = dropped = 0
    for rid in ids:
        try:
            reply = gw.json(P_SYSTEM, f"<resume>{texts[rid][:6000]}</resume>", P_SCHEMA, name="profile",
                            max_tokens=1000)
        except LLMError:
            dropped += 1
            continue
        _, k, d = checked_suggestion(reply, texts[rid])
        kept, dropped = kept + k, dropped + d
    share = kept / (kept + dropped) if kept + dropped else 0.0
    return write(version, "profile", {"check": "test7", "resumes": len(ids), "values_found": kept,
                                      "values_not_found": dropped, "share": share, "passed": share >= mark})


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd, args = argv[0], [a for a in argv[1:] if not a.startswith("--")]
    opt = {argv[i][2:]: int(argv[i + 1]) for i in range(1, len(argv) - 1) if argv[i].startswith("--")}
    args = [a for a in args if not a.isdigit()]
    try:
        if cmd == "test0":
            test0(*args, n=opt.get("n", 100))
        elif cmd == "replay":
            replay(*args, n=opt.get("n", 300))
        elif cmd == "stability":
            stability(*args, pairs=opt.get("pairs", 200))
        elif cmd == "profile":
            profile(*args, n=opt.get("n", 100))
        else:
            sys.exit(__doc__)
    except (Outage, BudgetStop) as e:
        sys.exit(f"stopped: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
