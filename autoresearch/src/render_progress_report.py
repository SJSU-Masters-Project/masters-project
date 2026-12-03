"""Render an interactive standalone HTML progress presentation with inline SVG trajectory chart."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_svg_trajectory(runs: list[dict]) -> str:
    w, h = 860, 320
    pad_l, pad_r, pad_t, pad_b = 70, 30, 35, 75
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    vals = [r["metric_value"] for r in runs]
    ymin = max(0.70, min(vals) - 0.02)
    ymax = min(0.95, max(vals) + 0.02)
    n = len(runs)

    def x_pos(i: int) -> float:
        return pad_l + (plot_w * i / max(1, n - 1))

    def y_pos(v: float) -> float:
        return pad_t + plot_h * (1.0 - (v - ymin) / max(1e-6, ymax - ymin))

    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#0f172a;border-radius:12px;font-family:system-ui,-apple-system,sans-serif">'
    ]
    # Grid lines
    for step in range(5):
        gv = ymin + (ymax - ymin) * step / 4.0
        gy = y_pos(gv)
        lines.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w-pad_r}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{gy+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{gv:.3f}</text>')

    # Trajectory polyline
    pts = " ".join(f"{x_pos(i):.1f},{y_pos(r['metric_value']):.1f}" for i, r in enumerate(runs))
    lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="3" points="{pts}"/>')

    # Points & labels
    for i, r in enumerate(runs):
        cx, cy = x_pos(i), y_pos(r["metric_value"])
        color = "#22c55e" if r["metric_value"] == max(vals) else ("#f87171" if r["hypothesis"] == "baseline_flat05" else "#38bdf8")
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}" stroke="#0f172a" stroke-width="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{cy-12:.1f}" fill="#f8fafc" font-size="11" font-weight="600" text-anchor="middle">{r["metric_value"]:.4f}</text>')
        lbl = r["hypothesis"].replace("baseline_", "").replace("_", " ")
        lines.append(
            f'<text x="{cx:.1f}" y="{h-pad_b+18}" fill="#cbd5e1" font-size="10" text-anchor="end" '
            f'transform="rotate(-22 {cx:.1f} {h-pad_b+18})">{lbl}</text>'
        )

    lines.append(f'<text x="{w/2}" y="20" fill="#e2e8f0" font-size="14" font-weight="700" text-anchor="middle">Autoresearch Dev Optimization Trajectory (nDCG@10 on 162 Djinni Jobs, 5x5 Nested CV)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    runs = [json.loads(l) for l in (ROOT / "data/trajectory.jsonl").open(encoding="utf-8") if l.strip()]
    h1 = json.loads((ROOT / "experiments/h1-taxobell-atsw8d/results/h1_results.json").read_text())
    h1a2_p = ROOT / "experiments/h1-taxobell-atsw8d/results/h1a2_hardneg_results.json"
    h1a2 = json.loads(h1a2_p.read_text()) if h1a2_p.exists() else None
    h3 = json.loads((ROOT / "experiments/h3-local-fusion/results/h3_local_results.json").read_text())

    svg = build_svg_trajectory(runs)
    h3_rows = []
    for name, r in h3["results"].items():
        p_s = f"{r['p_value_vs_minilm']:.4f}" if r["p_value_vs_minilm"] is not None else "ref"
        ph_s = f"{r['p_value_holm']:.4f}" if r["p_value_holm"] is not None else "—"
        h3_rows.append(
            f"<tr><td>{name}</td><td><b>{r['ndcg_at_10']:.4f}</b></td><td>{r['delta_vs_minilm']:+.4f}</td>"
            f"<td>{r['pr_auc']:.4f}</td><td>{r['brier']:.4f}</td><td>{r['ece']:.4f}</td><td>{p_s}</td><td>{ph_s}</td></tr>"
        )

    h1a_tb = h1a2["taxobell_kl"] if h1a2 else h1["h1a"]["taxobell_kl"]
    h1a_cos = h1a2["euclidean_minilm_cosine"] if h1a2 else h1["h1a"]["euclidean_minilm_cosine"]
    h1a_tag = "H1a.2 Hard-Negative KL-InfoNCE TaxoBell" if h1a2 else "H1a Random-Negative TaxoBell"

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Autoresearch Progress Report #1 — Neuro-Symbolic ATSW</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1.25rem;color:#0f172a;line-height:1.55;background:#f8fafc}}
h1,h2{{color:#0f172a}} .card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:1.25rem;margin:1.25rem 0;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
table{{width:100%;border-collapse:collapse;font-size:.92rem}} th,td{{padding:.55rem .65rem;border-bottom:1px solid #e2e8f0;text-align:right}}
th:first-child,td:first-child{{text-align:left}} th{{background:#f1f5f9;font-weight:600}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1rem 0}}
.kpi div{{background:#0f172a;color:#f8fafc;padding:1rem;border-radius:10px}} .kpi span{{display:block;font-size:1.55rem;font-weight:700;color:#38bdf8}}
.tag{{display:inline-block;padding:.15rem .5rem;border-radius:999px;font-size:.8rem;background:#dcfce7;color:#166534;font-weight:600}}
</style></head><body>
<h1>Autoresearch Progress Report #1</h1>
<p><span class="tag">DEV ONLY — 479 SEALED TEST PAIRS UNTOUCHED</span> &nbsp; Djinni + ESCO v1.2.1 (162 Evaluable Dev Jobs, 5×5 Job-Grouped Nested CV)</p>

<div class="kpi">
  <div>Best Dev nDCG@10<span>0.8705</span>+0.0318 vs MiniLM (p=0.021)</div>
  <div>Pure Skills + MiniLM<span>0.8659</span>+0.0273 vs MiniLM (p=0.017)</div>
  <div>Best Dev PR-AUC<span>0.5987</span>+0.0570 vs MiniLM</div>
  <div>TaxoBell Hit@10<span>{h1a_tb['hit_at_10']*100:.1f}%</span>vs {h1a_cos['hit_at_10']*100:.1f}% MiniLM cosine</div>
</div>

<div class="card">
  <h2>1. Optimization Trajectory (nDCG@10 across Inner Loops)</h2>
  {svg}
</div>

<div class="card">
  <h2>2. {h1a_tag} — Held-Out 10% ESCO IT Leaf Placement (N=155 Unseen Leaves)</h2>
  <table>
    <thead><tr><th>Model</th><th>MRR</th><th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>Mean Rank ↓</th></tr></thead>
    <tbody>
      <tr><td><b>TaxoBell Gaussian Boxes (d=64)</b></td><td><b>{h1a_tb['mrr']:.4f}</b></td><td>{h1a_tb['hit_at_1']:.4f}</td><td><b>{h1a_tb['hit_at_5']:.4f}</b></td><td><b>{h1a_tb['hit_at_10']:.4f}</b></td><td><b>{h1a_tb['mean_rank']:.1f}</b></td></tr>
      <tr><td>Euclidean MiniLM Cosine</td><td>{h1a_cos['mrr']:.4f}</td><td>{h1a_cos['hit_at_1']:.4f}</td><td>{h1a_cos['hit_at_5']:.4f}</td><td>{h1a_cos['hit_at_10']:.4f}</td><td>{h1a_cos['mean_rank']:.1f}</td></tr>
    </tbody>
  </table>
</div>

<div class="card">
  <h2>3. H3-local: 5×5 Nested Job-Grouped CV Neuro-Symbolic Fusion (162 Dev Jobs)</h2>
  <table>
    <thead><tr><th>Method</th><th>nDCG@10</th><th>Δ vs MiniLM</th><th>PR-AUC</th><th>Brier ↓</th><th>ECE ↓</th><th>p_rand</th><th>p_holm</th></tr></thead>
    <tbody>{''.join(h3_rows)}</tbody>
  </table>
  <p style="font-size:.9rem;color:#475569;margin-top:.75rem"><b>Key Mechanistic Insight:</b> Linear convex fusion (F1, +0.0092) dilutes confident text matches, whereas Shallow Monotonic GBDT (F2, max_depth=3) conditionally activates orthogonal ATSW skill features on ambiguous mid-score pairs, lifting MiniLM from 0.8387 → <b>0.8659</b> (+0.0273, p=0.0168) using pure skills alone, and → <b>0.8705</b> (PR-AUC 0.5987, Brier 0.1319) with BM25 + structured eligibility deltas.</p>
</div>

<div class="card">
  <h2>4. Next Step — Ready to Launch on Colab Pro L4</h2>
  <p>Upload <code>colab_l4_neuro_symbolic_bundle.zip</code> (14.9 MiB) into <code>Colab_L4_NeuroSymbolic_Blueprint.ipynb</code> to run Exp 1C (BERT-LS Cloze), Exp 2 (ModernBERT-base 8K DAPT + 4-bit CheckEval 1-token MarginMSE distillation + BGE-reranker-v2-m3 LoRA), and Exp 3 (5×5 nested CV + ONE pre-registered sealed-test run on the 479 held-out pairs).</p>
</div>
</body></html>"""
    out_p = ROOT / "to_human/progress_report_01.html"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
