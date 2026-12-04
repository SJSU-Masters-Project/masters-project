"""BA audit — figures + self-contained audit_dashboard.html.

Usage: python make_figures.py <results_dir> <to_human_dir>
"""
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES, TH = Path(sys.argv[1]), Path(sys.argv[2])
FIG = TH / "audit_figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(RES / "audit_core_results.json"))
FL = json.load(open(RES / "fullpool_latency_results.json"))
GB = json.load(open(RES / "graph_baseline_results.json"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
INK, ACC, MUTE, BAD = "#1f2937", "#2563eb", "#9ca3af", "#dc2626"
SHORT = {"BGE_m3_ZeroShot": "BGE-m3 ZS", "Frozen_MiniLM": "MiniLM", "ModernBERT_GoldOnly": "MB gold", "BGE_m3_LoRA": "BGE LoRA",
         "ModernBERT_Distilled_2.5k": "MB 2.5k", "BGE_m3_Distilled_2.5k_LoRA": "BGE 2.5k", "ModernBERT_Distilled_10k": "MB 10k",
         "BGE_m3_Distilled_10k_LoRA": "BGE 10k", "ATSW_v1_standalone": "ATSW v1", "SingleCE_ATSW_LogReg": "MB10k+ATSW",
         "Neural_2CE_Only_LogReg": "2CE", "NeuroSymbolic_2CE_ATSW": "2CE+ATSW"}
figs = {}


def save(name, fig, caption):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    figs[name] = (base64.b64encode(buf.getvalue()).decode(), caption)
    plt.close(fig)


# 1. random floor vs systems
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, sp in zip(axes, ("dev", "test")):
    names = sorted(R["systems"][sp], key=lambda n: R["systems"][sp][n]["ndcg@10"])
    v = [R["systems"][sp][n]["ndcg@10"] for n in names]
    lo = [R["systems"][sp][n]["ndcg@10"] - R["systems"][sp][n]["ndcg@10_ci95"][0] for n in names]
    hi = [R["systems"][sp][n]["ndcg@10_ci95"][1] - R["systems"][sp][n]["ndcg@10"] for n in names]
    fl = R["floor"][sp]["ndcg@10"]
    ax.barh(range(len(names)), [x - fl for x in v], left=fl, color=[ACC if "ATSW" in n and n != "ATSW_v1_standalone" else MUTE for n in names],
            xerr=[lo, hi], error_kw={"lw": 0.8, "color": INK})
    ax.axvline(fl, color=BAD, lw=1.2, ls="--")
    ax.text(fl, len(names) - 0.4, f" random floor {fl:.3f}", color=BAD, fontsize=8)
    ax.set_yticks(range(len(names)), [SHORT[n] for n in names])
    ax.set_xlim(fl - 0.05, 1.0)
    ax.set_title(f"{sp.title()}: nDCG@10 ± 95% CI ({R['pool'][sp]['evaluable']} jobs, pool ≈ {R['pool'][sp]['pool_mean_evaluable']:.1f})", fontsize=9)
save("f1_floor", fig, "Bars start at the Monte-Carlo random-ranking floor. Dev pools never exceed 6 candidates, so a random ranker already scores 0.667 nDCG@10.")

# 2. per-job waterfall
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, sp in zip(axes, ("dev", "test")):
    d = json.load(open(RES / f"per_job_deltas_{sp}.json"))["ns2ce_minus_neural2ce"]
    v = np.array(sorted(d.values(), reverse=True))
    ax.bar(range(len(v)), v, color=[ACC if x > 1e-9 else BAD if x < -1e-9 else MUTE for x in v], width=1.0)
    ax.axhline(0, color=INK, lw=0.6)
    t = R["A4"][sp]["NS2CE_vs_Neural2CE"]
    ax.set_title(f"{sp.title()}: ΔnDCG@10 per job, 2CE+ATSW − 2CE  (help {t['help']} / hurt {t['hurt']} / tie {t['tie']}, p={t['p']:.3f})", fontsize=8)
    ax.set_xlabel("jobs, sorted")
save("f2_waterfall", fig, "ATSW changes the ranking in 19 of 164 Dev jobs and 19 of 33 Test jobs; on Test it helps 9 and hurts 10. Drop the 3 best Test jobs and the mean lift turns negative (−0.016).")

# 3. reliability + Murphy
cal = np.load(RES / "calibration_test_probs.npz")
y = cal["y"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
ax.plot([0, 1], [0, 1], color=MUTE, lw=0.8, ls=":")
for key, lab, col in (("ModernBERT_Distilled_10k__raw_sigmoid", "MB10k raw σ", BAD), ("ModernBERT_Distilled_10k__platt", "MB10k + Platt (no ATSW)", ACC),
                      ("SingleCE_ATSW_LogReg", "MB10k+ATSW", "#059669"), ("NeuroSymbolic_2CE_ATSW", "2CE+ATSW", "#7c3aed")):
    p = cal[key]
    b = np.minimum((p * 10).astype(int), 9)
    xs = [p[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
    ys = [y[b == i].mean() for i in range(10) if (b == i).sum() >= 5]
    ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=lab, color=col)
ax.set_xlabel("predicted probability")
ax.set_ylabel("observed positive rate")
ax.set_title("Test reliability (calibrators fit on Dev only)")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
A5 = R["A5"]
rows = [("MB10k raw σ", A5["ModernBERT_Distilled_10k"]["raw_sigmoid"]["test"]), ("MB10k Platt", A5["ModernBERT_Distilled_10k"]["platt"]["test"]),
        ("MB10k isotonic", A5["ModernBERT_Distilled_10k"]["isotonic"]["test"]), ("MB10k temp.", A5["ModernBERT_Distilled_10k"]["temperature"]["test"]),
        ("MB10k+ATSW", A5["SingleCE_ATSW_LogReg"]["as_is"]["test"]), ("2CE", A5["Neural_2CE_Only_LogReg"]["as_is"]["test"]),
        ("2CE+ATSW", A5["NeuroSymbolic_2CE_ATSW"]["as_is"]["test"])]
xx = np.arange(len(rows))
ax.bar(xx - 0.2, [r[1]["rel"] for r in rows], 0.4, color=BAD, label="reliability (lower is better)")
ax.bar(xx + 0.2, [r[1]["res"] for r in rows], 0.4, color=ACC, label="resolution (higher is better)")
for i, r in enumerate(rows):
    ax.text(i, max(r[1]["rel"], r[1]["res"]) + 0.003, f"B={r[1]['brier']:.3f}\nECE={r[1]['ece']:.3f}", ha="center", fontsize=6)
ax.set_xticks(xx, [r[0] for r in rows], rotation=30, ha="right")
ax.set_title("Murphy decomposition on Test (UNC = 0.211 for all)", fontsize=9)
ax.set_ylim(0, 0.105)
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
save("f3_calibration", fig, "Platt scaling fit on Dev gives ModernBERT_10k alone a lower Test Brier (0.138) and ECE (0.062) than either ATSW fusion. ATSW's calibration gain is a rescaling effect.")

# 4. shortcut heatmap
cov = ["cv_length", "cand_linked_skills", "role_title_jaccard", "primary_keyword_equal", "delta_exp", "delta_eng"]
sysn = ["GOLD_LABEL", "BGE_m3_ZeroShot", "Frozen_MiniLM", "ModernBERT_Distilled_10k", "BGE_m3_Distilled_10k_LoRA", "ATSW_v1_standalone", "SingleCE_ATSW_LogReg", "NeuroSymbolic_2CE_ATSW"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, sp in zip(axes, ("dev", "test")):
    M = np.array([[R["A8"][sp][c][s] or 0 for c in cov] for s in sysn])
    ax.imshow(M, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(cov)), cov, rotation=30, ha="right")
    ax.set_yticks(range(len(sysn)), ["GOLD" if s == "GOLD_LABEL" else SHORT[s] for s in sysn])
    ax.set_title(f"{sp.title()}: within-job Spearman with surface cues")
save("f4_shortcuts", fig, "The GOLD row shows how much the label itself tracks each cue; anything well above it is over-reliance. ATSW tracks linked-skill count (0.55 vs gold 0.24) and CV length (0.31 vs 0.18); zero-shot BGE tracks job-title overlap (0.62 vs 0.29).")

# 5. latency Pareto
L = FL["A7_latency"]
ms = lambda name, k: L[name][f"L1536_K{k}"]["p50_ms"]
pts = []
for k in (20, 50, 100):
    mb, bge = ms("ModernBERT-base_CE", k), ms("BGE-reranker-v2-m3_CE", k)
    pts += [(f"MB10k K={k}", mb, R["systems"]["test"]["ModernBERT_Distilled_10k"]["ndcg@10"]),
            (f"MB10k+ATSW K={k}", mb, R["systems"]["test"]["SingleCE_ATSW_LogReg"]["ndcg@10"]),
            (f"2CE+ATSW K={k}", mb + bge, R["systems"]["test"]["NeuroSymbolic_2CE_ATSW"]["ndcg@10"])]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for lab, x, yv in pts:
    c = ACC if lab.startswith("MB10k+ATSW") else BAD if lab.startswith("2CE") else MUTE
    ax.scatter(x, yv, color=c, s=18)
    sysname, k = lab.rsplit(" K=", 1)
    ax.annotate(f"K={k}", (x, yv), fontsize=6, xytext=(0, -9), textcoords="offset points", ha="center")
    if k == "20":
        ax.annotate(sysname, (x, yv), fontsize=7, xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color=c)
mini = L["MiniLM_biencoder_query_plus_fullpool_dot"]["p50_ms"]
ax.scatter(mini, R["systems"]["test"]["Frozen_MiniLM"]["ndcg@10"], color=INK, s=18)
ax.annotate("MiniLM bi-enc (full pool)", (mini, R["systems"]["test"]["Frozen_MiniLM"]["ndcg@10"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.axvline(50, color=BAD, ls="--", lw=0.8)
ax.text(52, 0.79, "50 ms budget", color=BAD, fontsize=7)
ax.set_xscale("log")
ax.set_xlabel(f"p50 latency per query, ms ({L['device'].upper()}, fp16, 1,536 tok as trained, batch 16)")
ax.set_ylabel("Test nDCG@10 (pool ≈ 12)")
ax.set_title("Latency vs quality", fontsize=9)
save("f5_pareto", fig, "Quality is measured on ≈12-candidate pools and latency on K candidates. MB10k+ATSW dominates 2CE+ATSW (higher Test nDCG for a fraction of the compute); every cross-encoder setting is far over a 50 ms budget on this laptop GPU.")

# 6. DA
fig, ax = plt.subplots(figsize=(6, 3.4))
for sp, mk in (("dev", "o"), ("test", "s")):
    for n in R["systems"][sp]:
        ax.scatter(R["systems"][sp][n]["ndcg@10"], R["A6"][sp][n]["matched_precision"], marker=mk, s=16,
                   color=ACC if "ATSW" in n and n != "ATSW_v1_standalone" else MUTE)
    ax.axhline(R["A6"][sp]["ORACLE_gold"]["matched_precision"], color=INK, lw=0.6, ls=":")
    ax.axhline(R["A6"][sp]["RANDOM"]["matched_precision"], color=BAD, lw=0.6, ls=":")
ax.set_xlabel("nDCG@10")
ax.set_ylabel("precision of DA-matched pairs")
ax.set_title("Deferred Acceptance (job-proposing, capacity 1): ○ Dev, □ Test", fontsize=9)
save("f6_da", fig, "Ranking quality carries into allocation quality almost linearly; DA does not saturate. Dotted lines: gold oracle (black) and random (red).")

# 7. CheckEval
ce = np.load(RES / "checkeval_arrays.npz")
Q = ce["Q"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
ax = axes[0]
for k, lab in enumerate(["Q1 core", "Q2 transferable", "Q3 experience", "Q4 domain"]):
    ax.hist(Q[:, k], bins=60, histtype="step", lw=1.2, label=lab)
ax.set_xlabel("Yes−No log-odds")
ax.legend(fontsize=7, frameon=False)
ax.set_title("CheckEval criterion log-odds (10k RUM pairs)")
ax = axes[1]
C = np.array(R["A9"]["checkeval"]["q_corr"])
ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
ax.set_yticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
ax.set_title("Inter-criterion Pearson r")
save("f7_checkeval", fig, "The teacher margin is the mean of the four log-odds (r = 1.000) and the criteria correlate 0.73–0.92, so the 'checklist' behaves like one score. Q2 answers 'yes' 72% of the time.")

# ---------------------------------------------------------------- f8 TalentCLEF human labels (TC experiment, optional)
TCP = RES.parent.parent / "TC_talentclef_human_labels" / "results" / "talentclef_dev_en_results.json"
TC = json.load(open(TCP)) if TCP.exists() else None
TC_NAMES = {"RRF_BM25_MiniLM": "RRF(BM25, MiniLM)", "MiniLM": "MiniLM", "RRF_MiniLM_ATSW": "RRF(MiniLM, ATSW)", "BM25": "BM25",
            "ATSW_v1": "ATSW v1", "ESCO_exact": "ESCO exact overlap", "PPR_graph": "PPR graph cosine"}
if TC:
    order = sorted(TC_NAMES, key=lambda k: TC["systems"][k]["MAP"]["mean"])
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, k in enumerate(order):
        m = TC["systems"][k]["MAP"]
        sym = "ATSW" in k or k in ("ESCO_exact", "PPR_graph")
        ax.barh(i, m["mean"], color=BAD if sym else ACC, alpha=0.85, height=0.6)
        ax.plot(m["ci95"], [i, i], color=INK, lw=1)
        ax.text(m["ci95"][1] + 0.01, i, f"{m['mean']:.3f}", va="center", fontsize=8)
    ax.axvline(TC["random_floor"]["MAP"], color=MUTE, ls="--", lw=1)
    ax.text(TC["random_floor"]["MAP"] + 0.01, -0.9, "random", color=MUTE, fontsize=8)
    ax.set_yticks(range(len(order)), [TC_NAMES[k] for k in order])
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-1.2, len(order) - 0.4)
    ax.set_xlabel("MAP (95% query-bootstrap CI), 10 jobs × 472 résumés")
    ax.set_title("TalentCLEF 2026 Task A dev/en, expert labels: red = uses ESCO skill links")
    save("f8_talentclef", fig, "Human-label check. ATSW v1 loses to MiniLM on all 10 jobs (p = 0.002), and fusing it into MiniLM lowers MAP on 9 of 10 (p = 0.004); fusing BM25 instead does not. CEs could not be run (weights not saved).")


# ---------------------------------------------------------------- dashboard
fp = FL["A1_3_fullpool"]
rows_fp = "".join(f"<tr><td>{m}</td>" + "".join(f"<td>{fp[m][s][k]:.3f}</td>" for s in ("dev", "test") for k in ("recall@10", "recall@50", "recall@100", "ndcg@10_unjudged_as_nonrel")) + "</tr>" for m in ("MiniLM", "BM25", "Random"))
html = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Brutal Audit Dashboard — Neuro-Symbolic Person-Job Matching</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:{INK};line-height:1.45}}
h1{{font-size:1.5rem;margin-bottom:.2rem}} h2{{font-size:1.1rem;margin-top:2rem;border-bottom:1px solid #e5e7eb;padding-bottom:.2rem}}
table{{border-collapse:collapse;font-size:.82rem;margin:.6rem 0}} td,th{{border:1px solid #e5e7eb;padding:.25rem .5rem;text-align:right}} th{{background:#f9fafb}} td:first-child,th:first-child{{text-align:left}}
figure{{margin:1rem 0}} figcaption{{font-size:.82rem;color:#4b5563}} img{{max-width:100%}} .k{{display:grid;grid-template-columns:repeat(4,1fr);gap:.6rem}} .k div{{border:1px solid #e5e7eb;border-radius:6px;padding:.6rem;font-size:.85rem}} .k b{{font-size:1.25rem;display:block}}</style></head><body>
<h1>Brutal audit: neuro-symbolic person-job matching</h1><p>Adversarial audit of ATSW + TaxoBell + 10k CheckEval distillation + ModernBERT/BGE-m3 fusion. Reproduction gate passed: all 13 sealed-test nDCG@10 values recomputed exactly from saved predictions. The Test split is used forensically only.</p>
<div class="k"><div><b>0.667 / 0.590</b>random nDCG@10 floor, Dev / Test</div><div><b>9 vs 10</b>Test jobs where ATSW helps vs hurts (2CE+ATSW vs 2CE)</div><div><b>0.138</b>Test Brier of MB10k + Platt, no ATSW (2CE+ATSW: 0.144)</div><div><b>29%</b>sim60 skill links judged wrong (92 judged; 95% CI 21–39%)</div></div>"""]
for name in ("f1_floor", "f2_waterfall", "f3_calibration", "f4_shortcuts", "f5_pareto", "f6_da", "f7_checkeval"):
    b64, cap = figs[name]
    html.append(f'<figure><img alt="{name}" src="data:image/png;base64,{b64}"><figcaption>{cap}</figcaption></figure>')
    if name == "f1_floor":
        html.append(f"<h2>Full-pool Stage-1 retrieval ({fp['pool_size']:,} profiles, unjudged = non-relevant)</h2><table><tr><th>retriever</th><th>Dev R@10</th><th>Dev R@50</th><th>Dev R@100</th><th>Dev nDCG@10</th><th>Test R@10</th><th>Test R@50</th><th>Test R@100</th><th>Test nDCG@10</th></tr>{rows_fp}</table><p>The trained cross-encoder weights were not saved locally, so Stage-2 reranking over the full pool cannot be measured yet.</p>")
if TC:
    b64, cap = figs["f8_talentclef"]
    rows_tc = "".join(f"<tr><td>{k.replace('_vs_', ' vs ')}</td><td>{v['delta_MAP']:+.3f}</td><td>{v['help']} / {v['hurt']}</td><td>{v['p_signflip_exact']:.3f}</td></tr>" for k, v in TC["paired_tests_MAP"].items())
    html.append(f"<h2>Human labels: TalentCLEF 2026 Task A dev/en</h2><p>Run after the audit (protocol committed first). Every Workbook-2 label is an LLM vote; TalentCLEF pairs were judged by expert annotators. Each of 10 jobs ranks the full pool of 472 synthetic résumés (random MAP {TC['random_floor']['MAP']:.3f}).</p>")
    html.append(f'<figure><img alt="f8_talentclef" src="data:image/png;base64,{b64}"><figcaption>{cap}</figcaption></figure>')
    html.append(f"<table><tr><th>paired comparison (per-job MAP)</th><th>ΔMAP</th><th>help / hurt</th><th>exact sign-flip p</th></tr>{rows_tc}</table>")
html.append(f"<h2>Graph baseline (A3.2)</h2><p>Training-free personalized PageRank over the ESCO skill graph: standalone Dev {GB['dev']['PPR_ESCO_standalone']:.3f} / Test {GB['test']['PPR_ESCO_standalone']:.3f} (ATSW v1: 0.809 / 0.751). Fused with MB10k: Dev {GB['dev']['MB10k+PPR_LogReg']:.4f} (p={GB['dev']['fused_vs_MB10k']['p']:.3f} vs MB10k), Test {GB['test']['MB10k+PPR_LogReg']:.4f}.</p>")
html.append("<p style='font-size:.8rem;color:#6b7280'>Generated by experiments/BA_brutal_audit/code/make_figures.py. Narrative: BRUTAL_AUDIT_REPORT.md.</p></body></html>")
(TH / "audit_dashboard.html").write_text("\n".join(html), encoding="utf-8")
print("wrote", len(figs), "figures")
