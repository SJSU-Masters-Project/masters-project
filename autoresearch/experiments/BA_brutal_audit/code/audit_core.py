"""BA brutal audit — core quantitative checks (A1.1, A1.2, A2.2/2.3, A4, A5, A6, A8, A9.1).

Usage:  python audit_core.py <colab_results_dir> <bundle_data_dir> <out_dir>
Reads saved per-pair predictions only; nothing is fitted on the Test split.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 295
RES, DATA, OUT = (Path(a) for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


labels = jl(DATA / "workbook2_all_labels.jsonl")
sim60 = jl(DATA / "workbook2_jobbert_sim60_all_pairs.jsonl")
jobs = {r["id"]: r for r in jl(DATA / "jobs_docs.jsonl")}
profs = {r["id"]: r for r in jl(DATA / "profs_docs.jsonl")}
nn = np.load(RES / "exp2_neural_10k_oof_and_test.npz")
sy = np.load(RES / "exp1_symbolic_features_dev_test.npz")
FEAT = [str(x) for x in sy["feat_names"]]

S = {}
for split, keep in (("dev", lambda r: r["split"] != "test"), ("test", lambda r: r["split"] == "test")):
    rows = [r for r in labels if keep(r)]
    S[split] = {
        "jid": np.array([r["job_id"] for r in rows]),
        "pid": np.array([r["profile_id"] for r in rows]),
        "y": np.array([int(r["employer_label"]) for r in rows]),
        "src": np.array([r["label_source"] for r in rows]),
        "phi": sy["X_dev_phi" if split == "dev" else "X_test_phi"],
    }
sim_by_pair = {(r.get("job_id"), r.get("profile_id")): r for r in sim60}

BASE = {
    "BGE_m3_ZeroShot": "bge_zs", "Frozen_MiniLM": "minilm", "ModernBERT_GoldOnly": "mb_gold",
    "BGE_m3_LoRA": "bge_lora", "ModernBERT_Distilled_2.5k": "mb_dist", "BGE_m3_Distilled_2.5k_LoRA": "bge_dist_lora",
    "ModernBERT_Distilled_10k": "mb_dist10k", "BGE_m3_Distilled_10k_LoRA": "bge_dist10k_lora",
}
for split in S:
    S[split]["sc"] = {k: nn[f"{split}_{v}"].astype(float) for k, v in BASE.items()}
    S[split]["sc"]["ATSW_v1_standalone"] = S[split]["phi"][:, FEAT.index("atsw_v1_score")].astype(float)


def groups(ids):
    g = defaultdict(list)
    for i, j in enumerate(ids):
        g[j].append(i)
    return g


for split in S:
    S[split]["g"] = groups(S[split]["jid"])
    S[split]["eval"] = [j for j, ix in S[split]["g"].items() if 0 < S[split]["y"][ix].sum() < len(ix)]


def zjob(x, jid):
    out = np.zeros_like(x, dtype=float)
    for ix in groups(jid).values():
        v = x[ix]
        sd = v.std()
        out[ix] = (v - v.mean()) / (sd if sd > 1e-8 else 1.0)
    return out


# ------------------------------------------------------------------ ranking metrics
def dcg(rel, k):
    rel = np.asarray(rel[:k], dtype=float)
    return float(np.sum(rel / np.log2(np.arange(2, len(rel) + 2))))


def job_metrics(r):
    r = np.asarray(r)
    R = int(r.sum())
    ideal = np.sort(r)[::-1]
    out = {f"ndcg@{k}": dcg(r, k) / dcg(ideal, k) for k in (3, 10)}
    out["p@1"] = float(r[0])
    out["mrr"] = 1.0 / (1 + int(np.argmax(r)))
    out["map"] = float(np.sum((np.cumsum(r) / np.arange(1, len(r) + 1)) * r) / R)
    out["rprec"] = float(r[:R].sum() / R)
    n_non, above, tot = len(r) - R, 0, 0.0
    for x in r:
        if x:
            tot += 1.0 - min(above, R) / min(R, n_non)
        else:
            above += 1
    out["bpref"] = tot / R
    return out


def per_job(split, score):
    d = S[split]
    res = {}
    for j in d["eval"]:
        ix = d["g"][j]
        order = sorted(ix, key=lambda i: (-score[i], d["pid"][i]))
        res[j] = job_metrics(d["y"][order])
        res[j]["auroc"] = roc_auc_score(d["y"][ix], score[ix])
    return res


def mean_metrics(pj):
    keys = next(iter(pj.values())).keys()
    return {k: float(np.mean([v[k] for v in pj.values()])) for k in keys}


def random_floor(split, n=4000):
    d = S[split]
    acc = defaultdict(list)
    for j in d["eval"]:
        y = d["y"][d["g"][j]]
        sums = defaultdict(float)
        for _ in range(n):
            for k, v in job_metrics(rng.permutation(y)).items():
                sums[k] += v
        for k, v in sums.items():
            acc[k].append(v / n)
        acc["auroc"].append(0.5)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def paired_test(a, b, B=10000):
    keys = sorted(set(a) & set(b))
    diff = np.array([a[k] - b[k] for k in keys])
    obs = abs(diff.mean())
    r = np.random.default_rng(SEED)
    signs = r.integers(0, 2, size=(B, len(diff))) * 2 - 1
    p = (np.sum(np.abs((signs * diff).mean(1)) >= obs - 1e-12) + 1) / (B + 1)
    return {"mean_diff": float(diff.mean()), "p": float(p), "n": len(diff),
            "help": int((diff > 1e-9).sum()), "hurt": int((diff < -1e-9).sum()), "tie": int((np.abs(diff) <= 1e-9).sum())}


def boot_ci(pj, key="ndcg@10", B=5000):
    v = np.array([x[key] for x in pj.values()])
    r = np.random.default_rng(SEED)
    bs = v[r.integers(0, len(v), size=(B, len(v)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ------------------------------------------------------------------ fusion reproduction (locked configs)
def kfold_jobs(jid, k=5, seed=SEED):
    u = sorted(set(jid))
    np.random.default_rng(seed).shuffle(u)
    f = {j: i % k for i, j in enumerate(u)}
    return np.array([f[j] for j in jid])


def fusion_feats(split, names):
    d = S[split]
    cols = []
    for n in names:
        x = d["sc"][n]
        cols += [x, zjob(x, d["jid"])]
    return np.column_stack(cols)


FUSIONS = {
    "SingleCE_ATSW_LogReg": (["ModernBERT_Distilled_10k", "ATSW_v1_standalone"], 0.05),
    "Neural_2CE_Only_LogReg": (["ModernBERT_Distilled_10k", "BGE_m3_Distilled_10k_LoRA"], 0.01),
    "NeuroSymbolic_2CE_ATSW": (["ModernBERT_Distilled_10k", "BGE_m3_Distilled_10k_LoRA", "ATSW_v1_standalone"], 0.01),
}
fold = kfold_jobs(S["dev"]["jid"])
for name, (cols, C) in FUSIONS.items():
    Xd, Xt = fusion_feats("dev", cols), fusion_feats("test", cols)
    oof = np.zeros(len(Xd))
    for f in range(5):
        tr, te = fold != f, fold == f
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(Xd[tr], S["dev"]["y"][tr])
        oof[te] = m.predict_proba(Xd[te])[:, 1]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(Xd, S["dev"]["y"])
    S["dev"]["sc"][name] = oof
    S["test"]["sc"][name] = m.predict_proba(Xt)[:, 1]

reported = json.load(open(RES / "exp3b_sealed_test_report.json"))["metrics"]

R = {"pool": {}, "floor": {}, "systems": {}, "repro_gate": {}}
for split in S:
    d = S[split]
    sizes = [len(ix) for ix in d["g"].values()]
    ev_sizes = [len(d["g"][j]) for j in d["eval"]]
    R["pool"][split] = {
        "jobs": len(d["g"]), "evaluable": len(d["eval"]), "pairs": len(d["y"]), "positives": int(d["y"].sum()),
        "pool_mean_evaluable": float(np.mean(ev_sizes)), "pool_max": int(max(sizes)), "pool_min": int(min(sizes)),
        "evaluable_jobs_with_pool_gt_10": int(sum(s > 10 for s in ev_sizes)),
        "pos_rate_evaluable": float(np.mean([d["y"][d["g"][j]].mean() for j in d["eval"]])),
        "label_source": {k: int(v) for k, v in zip(*np.unique(d["src"], return_counts=True))},
    }
    R["floor"][split] = random_floor(split)
    R["systems"][split] = {}
    d["pj"] = {}
    for name, sc in d["sc"].items():
        pj = per_job(split, sc)
        mm = mean_metrics(pj)
        mm["ndcg@10_ci95"] = boot_ci(pj)
        fl = R["floor"][split]
        for k in ("ndcg@10", "p@1", "map", "mrr"):
            mm[f"norm_gain_{k}"] = (mm[k] - fl[k]) / (1 - fl[k])
        mm["pr_auc_pooled"] = float(average_precision_score(d["y"], sc))
        mm["auroc_pooled"] = float(roc_auc_score(d["y"], sc))
        R["systems"][split][name] = mm
        d["pj"][name] = pj
for name, mm in R["systems"]["test"].items():
    if name in reported:
        R["repro_gate"][name] = {"reported": reported[name]["ndcg_at_10"], "recomputed": round(mm["ndcg@10"], 4),
                                 "abs_diff": round(abs(reported[name]["ndcg_at_10"] - mm["ndcg@10"]), 4)}

# ------------------------------------------------------------------ A4 per-job deltas, leakage, winner's curse
nd = lambda pj, n: {k: v["ndcg@10"] for k, v in pj[n].items()}
R["A4"] = {}
for split in S:
    pj = S[split]["pj"]
    R["A4"][split] = {
        "SingleCE_ATSW_vs_MB10k": paired_test(nd(pj, "SingleCE_ATSW_LogReg"), nd(pj, "ModernBERT_Distilled_10k")),
        "NS2CE_vs_Neural2CE": paired_test(nd(pj, "NeuroSymbolic_2CE_ATSW"), nd(pj, "Neural_2CE_Only_LogReg")),
        "NS2CE_vs_MB10k": paired_test(nd(pj, "NeuroSymbolic_2CE_ATSW"), nd(pj, "ModernBERT_Distilled_10k")),
        "SingleCE_vs_NS2CE": paired_test(nd(pj, "SingleCE_ATSW_LogReg"), nd(pj, "NeuroSymbolic_2CE_ATSW")),
    }
    a, b = nd(pj, "NeuroSymbolic_2CE_ATSW"), nd(pj, "Neural_2CE_Only_LogReg")
    deltas = {k: a[k] - b[k] for k in b}
    srt = sorted(deltas.values(), reverse=True)
    pos_sum = sum(x for x in srt if x > 0)
    R["A4"][split]["ATSW_lift_concentration"] = {
        "total_gain": float(sum(srt)), "top5_share_of_positive_gain": float(sum(srt[:5]) / pos_sum) if pos_sum else None,
        "mean_delta_without_top3": float(np.mean(srt[3:])), "mean_delta": float(np.mean(srt))}
    a1, b1 = nd(pj, "SingleCE_ATSW_LogReg"), nd(pj, "ModernBERT_Distilled_10k")
    d1 = {k: a1[k] - b1[k] for k in b1}
    R["A4"][split]["worst5_SingleCE_vs_MB10k"] = [
        {"job_id": k, "delta": round(v, 4), "position": jobs[k]["Position"], "pool": len(S[split]["g"][k]),
         "positives": int(S[split]["y"][S[split]["g"][k]].sum())} for k, v in sorted(d1.items(), key=lambda kv: kv[1])[:5]]
    json.dump({"ns2ce_minus_neural2ce": deltas, "singlece_minus_mb10k": d1}, open(OUT / f"per_job_deltas_{split}.json", "w"))

dev_profiles = set(S["dev"]["pid"].tolist())
dev_pos_profiles = set(S["dev"]["pid"][S["dev"]["y"] == 1].tolist())
t = S["test"]
seen = np.array([p in dev_profiles for p in t["pid"]])
seen_pos = np.array([p in dev_pos_profiles for p in t["pid"]])
leak = {"test_pairs_with_dev_seen_cv": int(seen.sum()), "of": len(seen),
        "pos_rate_seen": float(t["y"][seen].mean()), "pos_rate_unseen": float(t["y"][~seen].mean()),
        "pos_rate_if_cv_was_dev_positive": float(t["y"][seen_pos].mean()) if seen_pos.any() else None,
        "n_cv_was_dev_positive": int(seen_pos.sum()),
        "auroc_dev_positive_flag_on_seen_pairs": float(roc_auc_score(t["y"][seen], seen_pos[seen].astype(float)))}
for name in ("ModernBERT_GoldOnly", "ModernBERT_Distilled_10k", "BGE_m3_Distilled_10k_LoRA", "BGE_m3_ZeroShot", "Frozen_MiniLM", "ATSW_v1_standalone"):
    sc = t["sc"][name]
    leak[name] = {"auroc_seen": float(roc_auc_score(t["y"][seen], sc[seen])), "auroc_unseen": float(roc_auc_score(t["y"][~seen], sc[~seen]))}
R["A4"]["profile_leakage"] = leak

names = [n for n in R["systems"]["dev"]]
dv = np.array([R["systems"]["dev"][n]["ndcg@10"] for n in names])
tv = np.array([R["systems"]["test"][n]["ndcg@10"] for n in names])
R["A4"]["dev_test_rank_spearman"] = float(spearmanr(dv, tv)[0])
R["A4"]["dev_minus_test"] = {n: round(float(a - b), 4) for n, a, b in zip(names, dv, tv)}
R["A4"]["floor_shift_dev_minus_test"] = R["floor"]["dev"]["ndcg@10"] - R["floor"]["test"]["ndcg@10"]


# ------------------------------------------------------------------ A5 calibration
def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def murphy(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    ob = y.mean()
    rel = sum((b == i).mean() * (p[b == i].mean() - y[b == i].mean()) ** 2 for i in range(nb) if (b == i).any())
    res = sum((b == i).mean() * (y[b == i].mean() - ob) ** 2 for i in range(nb) if (b == i).any())
    return {"brier": float(np.mean((p - y) ** 2)), "unc": float(ob * (1 - ob)), "res": float(res), "rel": float(rel), "ece": ece(y, p, nb)}


def fit_temp(s, y):
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.05), np.log(50), 400)):
        p = np.clip(1 / (1 + np.exp(-s / T)), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best:
            best, bt = nll, T
    return bt


def calibrators(s_tr, y_tr):
    pl = LogisticRegression(C=1e4, max_iter=2000).fit(s_tr[:, None], y_tr)
    T = fit_temp(s_tr, y_tr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(s_tr, y_tr)
    return {"platt": lambda s: pl.predict_proba(s[:, None])[:, 1],
            "temperature": lambda s: 1 / (1 + np.exp(-s / T)),
            "isotonic": lambda s: iso.predict(s)}


R["A5"] = {}
cal = {}
for base in ("ModernBERT_Distilled_10k", "BGE_m3_Distilled_10k_LoRA"):
    sd, st = S["dev"]["sc"][base], S["test"]["sc"][base]
    yd, yt = S["dev"]["y"], S["test"]["y"]
    R["A5"][base] = {"raw_sigmoid": {"dev": murphy(yd, 1 / (1 + np.exp(-sd))), "test": murphy(yt, 1 / (1 + np.exp(-st)))}}
    cal[base + "__raw_sigmoid"] = 1 / (1 + np.exp(-st))
    oof = {k: np.zeros(len(sd)) for k in ("platt", "temperature", "isotonic")}
    for f in range(5):
        tr, te = fold != f, fold == f
        cs = calibrators(sd[tr], yd[tr])
        for k in oof:
            oof[k][te] = cs[k](sd[te])
    cs = calibrators(sd, yd)
    for k in oof:
        pt = cs[k](st)
        R["A5"][base][k] = {"dev": murphy(yd, oof[k]), "test": murphy(yt, pt)}
        cal[f"{base}__{k}"] = pt
for name in FUSIONS:
    R["A5"][name] = {"as_is": {"dev": murphy(S["dev"]["y"], S["dev"]["sc"][name]), "test": murphy(S["test"]["y"], S["test"]["sc"][name])}}
    cal[name] = S["test"]["sc"][name]
np.savez(OUT / "calibration_test_probs.npz", y=S["test"]["y"], **cal)


# ------------------------------------------------------------------ A6 deferred acceptance + reverse direction
def deferred_acceptance(split, score):
    d = S[split]
    cand = {j: sorted(ix, key=lambda i: -score[i]) for j, ix in d["g"].items()}
    nxt = {j: 0 for j in cand}
    holds = {}
    free = list(cand)
    while free:
        j = free.pop()
        if nxt[j] >= len(cand[j]):
            continue
        i = cand[j][nxt[j]]
        nxt[j] += 1
        p = d["pid"][i]
        if p not in holds:
            holds[p] = i
        elif score[i] > score[holds[p]]:
            free.append(d["jid"][holds[p]])
            holds[p] = i
        else:
            free.append(j)
    matched = list(holds.values())
    mj = {d["jid"][i]: i for i in matched}
    mp = {d["pid"][i]: i for i in matched}
    blocking = 0
    for i in np.where(d["y"] == 1)[0]:
        j, p = d["jid"][i], d["pid"][i]
        if mj.get(j) == i:
            continue
        if (mj.get(j) is None or d["y"][mj[j]] == 0) and (mp.get(p) is None or d["y"][mp[p]] == 0):
            blocking += 1
    jobs_pos = [j for j in cand if d["y"][cand[j]].sum() > 0]
    return {"fill_rate": len(matched) / len(cand), "matched_precision": float(d["y"][matched].mean()),
            "pos_jobs_matched_to_positive": sum(1 for j in jobs_pos if j in mj and d["y"][mj[j]] == 1) / len(jobs_pos),
            "gold_blocking_pairs": blocking}


R["A6"] = {}
for split in S:
    sc_all = dict(S[split]["sc"])
    sc_all["ORACLE_gold"] = S[split]["y"] + 1e-6 * rng.random(len(S[split]["y"]))
    sc_all["RANDOM"] = rng.random(len(S[split]["y"]))
    R["A6"][split] = {n: deferred_acceptance(split, sc) for n, sc in sc_all.items()}
rev = {}
for split in S:
    d = S[split]
    ev = [ix for ix in groups(d["pid"]).values() if 0 < d["y"][ix].sum() < len(ix)]
    rev[split] = {"profiles_with_mixed_labels": len(ev), "random_p@1": float(np.mean([d["y"][ix].mean() for ix in ev])) if ev else None}
    for name in ("ModernBERT_Distilled_10k", "ATSW_v1_standalone", "NeuroSymbolic_2CE_ATSW", "Frozen_MiniLM", "BGE_m3_ZeroShot"):
        sc = d["sc"][name]
        rev[split][name + "_p@1"] = float(np.mean([d["y"][max(ix, key=lambda i: sc[i])] for ix in ev])) if ev else None
R["A6"]["reverse_direction"] = rev


# ------------------------------------------------------------------ A8 shortcut correlations (within-job Spearman)
def wj_spearman(split, x, s):
    d = S[split]
    vals, w = [], []
    for j in d["eval"]:
        ix = d["g"][j]
        if np.std(x[ix]) < 1e-9 or np.std(s[ix]) < 1e-9:
            continue
        vals.append(spearmanr(x[ix], s[ix])[0])
        w.append(len(ix))
    return float(np.average(vals, weights=w)) if vals else None


def surface(split):
    d = S[split]
    cvlen = np.array([len(profs[p]["CV"] or "") for p in d["pid"]], dtype=float)
    role = np.array([len(set((jobs[j]["Position"] or "").lower().split()) & set((profs[p]["Position"] or "").lower().split())) /
                     max(1, len(set((jobs[j]["Position"] or "").lower().split()) | set((profs[p]["Position"] or "").lower().split())))
                     for j, p in zip(d["jid"], d["pid"])])
    kw = np.array([float((jobs[j]["Primary Keyword"] or "").lower() == (profs[p]["Primary Keyword"] or "").lower())
                   for j, p in zip(d["jid"], d["pid"])])
    nsk = np.array([len(sim_by_pair.get((j, p), {}).get("candidate_skills", [])) for j, p in zip(d["jid"], d["pid"])], dtype=float)
    return cvlen, role, kw, nsk


R["A8"] = {}
SURF = {}
for split in S:
    d = S[split]
    cvlen, role, kw, nsk = surface(split)
    SURF[split] = (cvlen, role, kw, nsk)
    covars = {"cv_length": cvlen, "cand_linked_skills": nsk, "role_title_jaccard": role, "primary_keyword_equal": kw}
    for f in ("kw_match_flag", "delta_exp", "delta_eng"):
        covars[f] = d["phi"][:, FEAT.index(f)].astype(float)
    scores = dict(d["sc"])
    scores["GOLD_LABEL"] = d["y"].astype(float)
    R["A8"][split] = {c: {n: wj_spearman(split, x, s) for n, s in scores.items()} for c, x in covars.items()}
    R["A8"][split + "_sim60_coverage"] = {"pairs_with_candidate_skills": int((nsk > 0).sum()), "of": len(nsk)}

# ------------------------------------------------------------------ A2 label vs surface cues; surface-only ranker
R["A2"] = {}
for split in S:
    d = S[split]
    cvlen, role, kw, nsk = SURF[split]
    R["A2"][split] = {
        "auroc_primary_keyword_equal": float(roc_auc_score(d["y"], kw)),
        "auroc_role_title_jaccard": float(roc_auc_score(d["y"], role)),
        "auroc_cv_length": float(roc_auc_score(d["y"], cvlen)),
        "pos_rate_kw_equal": float(d["y"][kw == 1].mean()), "pos_rate_kw_differs": float(d["y"][kw == 0].mean()),
        "share_kw_equal": float(kw.mean()),
        "surface_only_ranker(role_jaccard+kw_equal)": mean_metrics(per_job(split, role + kw + 1e-6 * cvlen)),
    }


def within_rank(split, s):
    d = S[split]
    r = np.zeros(len(s))
    for ix in d["g"].values():
        r[ix] = np.argsort(np.argsort(-s[ix])) / max(1, len(ix) - 1)
    return r


d = S["dev"]
cvlen, role, kw, nsk = SURF["dev"]
rm, ra = within_rank("dev", d["sc"]["ModernBERT_Distilled_10k"]), within_rank("dev", d["sc"]["ATSW_v1_standalone"])
idx = np.where(np.isin(d["jid"], d["eval"]))[0]
idx = idx[np.argsort(-np.abs(rm[idx] - ra[idx]), kind="stable")][:40]
dis = []
for i in idx:
    j, p = d["jid"][i], d["pid"][i]
    dis.append({"i": int(i), "job_id": j, "profile_id": p, "label": int(d["y"][i]), "label_source": str(d["src"][i]),
                "mb10k_rank_frac": round(float(rm[i]), 2), "atsw_rank_frac": round(float(ra[i]), 2),
                "mb_prefers": bool(rm[i] < ra[i]), "kw_equal": bool(kw[i]), "role_jaccard": round(float(role[i]), 2),
                "cv_len": int(cvlen[i]), "n_cand_skills": int(nsk[i]), "job_pos": jobs[j]["Position"], "job_kw": jobs[j]["Primary Keyword"],
                "cv_pos": profs[p]["Position"], "cv_kw": profs[p]["Primary Keyword"], "job_exp": jobs[j]["Exp Years"],
                "cv_exp": profs[p]["Experience Years"]})
json.dump(dis, open(OUT / "disagreement_40.json", "w"), indent=1)
right = lambda r: (r["label"] == 1) == r["mb_prefers"]
R["A2"]["disagreement_40"] = {
    "mb10k_right": sum(right(r) for r in dis), "atsw_right": sum(not right(r) for r in dis),
    "mb_right_and_kw_equal": sum(right(r) and r["kw_equal"] for r in dis),
    "atsw_right_and_kw_equal": sum((not right(r)) and r["kw_equal"] for r in dis),
    "mb_right_and_atsw_has_zero_cand_skills": sum(right(r) and r["n_cand_skills"] == 0 for r in dis),
    "majority_vote_labels": sum(r["label_source"] == "workbook2_majority" for r in dis)}

# ------------------------------------------------------------------ A9.1 CheckEval teacher
rum = jl(RES / "rum_checkeval_distilled_10k.jsonl")
Q = np.array([r["criteria_logodds"] for r in rum], dtype=float)
m = np.array([r["teacher_margin"] for r in rum], dtype=float)
L = np.array([len(r["cv_text"]) for r in rum], dtype=float)
R["A9"] = {"checkeval": {
    "n": len(rum), "q_mean": Q.mean(0).round(3).tolist(), "q_std": Q.std(0).round(3).tolist(),
    "q_frac_yes": (Q > 0).mean(0).round(3).tolist(), "q_corr": np.corrcoef(Q.T).round(3).tolist(),
    "margin_mean": float(m.mean()), "margin_std": float(m.std()), "margin_frac_pos": float((m > 0).mean()),
    "corr_margin_vs_q": [float(np.corrcoef(m, Q[:, k])[0, 1]) for k in range(4)],
    "corr_margin_vs_mean_q": float(np.corrcoef(m, Q.mean(1))[0, 1]),
    "corr_margin_vs_min_q": float(np.corrcoef(m, Q.min(1))[0, 1]),
    "spearman_q_vs_cv_length": [float(spearmanr(Q[:, k], L)[0]) for k in range(4)],
    "spearman_margin_vs_cv_length": float(spearmanr(m, L)[0]),
    "unique_jobs": len({r["job_text"] for r in rum}), "unique_cvs": len({r["cv_text"] for r in rum})}}
np.savez(OUT / "checkeval_arrays.npz", Q=Q, m=m, L=L)
json.dump(R, open(OUT / "audit_core_results.json", "w"), indent=1, default=float)
print(json.dumps({"repro_gate": R["repro_gate"], "pool": R["pool"], "floor": R["floor"]}, indent=1))
