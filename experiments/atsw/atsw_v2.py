"""ATSW v2: Pure symbolic ESCO Occupation-Coherence Pruning + IC Bidirectional F-beta + Role Gate.

Addresses the three concrete failure modes identified in the brutal audit of ATSW v1:
1. Recall-only skill-count shortcut (Spearman 0.55 on Djinni / 0.21 on TalentCLEF) ->
   replaced by IC-weighted bidirectional F-beta alignment (Job Recall x Candidate Focus).
2. Out-of-domain JobBERT sim60 linker errors (e.g., "Assembler" -> assemble machines) ->
   suppressed via leave-one-out ESCO occupation-coherence weighting (pure ESCO graph, 0 neural).
3. Role-agnostic matching (QA/BA/designers ranked above backend devs) ->
   gated via cosine similarity in the 3,039-D ESCO Occupation space.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class ATSWv2Config:
    beta: float = 1.0
    gamma: float = 0.35
    coh_power: float = 0.5
    min_ic: float = 0.2
    optional_occ_weight: float = 0.4


class EscoOccupationProjector:
    """Projects ESCO skill sets into IDF-weighted 3,039-D ESCO Occupation space."""

    def __init__(
        self,
        skill_to_row: dict[str, int],
        mat: sp.csr_matrix,
        ic_by_uri: dict[str, float],
        min_ic: float = 0.2,
    ) -> None:
        self.skill_to_row = skill_to_row
        self.mat = mat  # shape [n_skills, n_occupations], row-weighted by IC, col-normalized
        self.row_norms = np.asarray(np.sqrt(mat.multiply(mat).sum(axis=1))).ravel()
        self.ic_by_uri = ic_by_uri
        self.min_ic = min_ic

    @classmethod
    def from_esco_dir(
        cls,
        esco_dir: Path | str,
        ic_by_uri: dict[str, float],
        *,
        min_ic: float = 0.2,
        optional_weight: float = 0.4,
    ) -> EscoOccupationProjector:
        esco_path = Path(esco_dir)
        occ_rows = [
            json.loads(line)
            for line in (esco_path / "occupations.jsonl").open(encoding="utf-8")
            if line.strip()
        ]
        skill_to_row: dict[str, int] = {}
        r_idx: list[int] = []
        c_idx: list[int] = []
        vals: list[float] = []

        for oi, occ in enumerate(occ_rows):
            for key, w in (("essential_skills", 1.0), ("optional_skills", optional_weight)):
                for u in occ.get(key) or []:
                    if u not in skill_to_row:
                        skill_to_row[u] = len(skill_to_row)
                    ic = max(min_ic, float(ic_by_uri.get(u, 0.7)))
                    r_idx.append(skill_to_row[u])
                    c_idx.append(oi)
                    vals.append(w * ic)

        n_skills = len(skill_to_row)
        n_occs = len(occ_rows)
        mat = sp.csr_matrix((vals, (r_idx, c_idx)), shape=(n_skills, n_occs), dtype=np.float64)
        # Normalize each occupation column by sqrt(col_l2) so broad occupations don't dominate
        col_norm = np.asarray(np.sqrt(mat.multiply(mat).sum(axis=0))).ravel()
        inv_col = np.where(col_norm > 1e-12, 1.0 / col_norm, 0.0)
        mat = (mat @ sp.diags(inv_col)).tocsr()
        return cls(skill_to_row, mat, ic_by_uri, min_ic=min_ic)

    def doc_profile_and_coherence(
        self, uris: Iterable[str]
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Return unit occupation vector o(D) and leave-one-out coherence coh(s, D) in [0, 1]."""
        uniq = list(dict.fromkeys(uris))
        mapped = [(u, self.skill_to_row[u]) for u in uniq if u in self.skill_to_row]
        n_occs = self.mat.shape[1]
        if not mapped:
            return np.zeros(n_occs, dtype=np.float64), {u: 1.0 for u in uniq}

        rows = [ri for _, ri in mapped]
        sub = self.mat[rows]  # [m, n_occs]
        total_vec = np.asarray(sub.sum(axis=0)).ravel()
        tot_norm = float(np.linalg.norm(total_vec))
        unit_profile = total_vec / tot_norm if tot_norm > 1e-12 else np.zeros_like(total_vec)

        if len(mapped) == 1:
            return unit_profile, {u: 1.0 for u in uniq}

        # Leave-one-out cosine: cos(m_i, total - m_i)
        # dot(m_i, total - m_i) = dot(m_i, total) - ||m_i||^2
        # ||total - m_i||^2 = ||total||^2 - 2*dot(m_i, total) + ||m_i||^2
        dots = sub @ total_vec  # shape [m]
        rn = self.row_norms[rows]
        rn2 = rn * rn
        tot2 = tot_norm * tot_norm

        coh: dict[str, float] = {u: 0.5 for u in uniq}
        for idx_i, (u, _) in enumerate(mapped):
            if rn[idx_i] <= 1e-12:
                coh[u] = 0.0
                continue
            num = float(dots[idx_i] - rn2[idx_i])
            loo2 = max(0.0, tot2 - 2.0 * float(dots[idx_i]) + float(rn2[idx_i]))
            if loo2 <= 1e-12:
                coh[u] = 0.0
            else:
                coh[u] = max(0.0, min(1.0, num / (float(rn[idx_i]) * math.sqrt(loo2))))
        return unit_profile, coh


def score_atsw_v2_pair(
    cand_uris: list[str],
    job_uris: list[str],
    weight_fn: Callable[[str, str], float],
    projector: EscoOccupationProjector,
    ic_by_uri: dict[str, float],
    cfg: ATSWv2Config,
    *,
    cand_cache: tuple[np.ndarray, dict[str, float]] | None = None,
    job_cache: tuple[np.ndarray, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Compute ATSW v2 score and interpretable sub-components for a single (C, J) pair."""
    if not cand_uris or not job_uris:
        return {"score": 0.0, "f_beta": 0.0, "recall_ic": 0.0, "prec_ic": 0.0, "occ_cos": 0.0}

    o_c, coh_c = cand_cache if cand_cache is not None else projector.doc_profile_and_coherence(
        cand_uris
    )
    o_j, coh_j = job_cache if job_cache is not None else projector.doc_profile_and_coherence(
        job_uris
    )

    occ_cos = float(np.dot(o_c, o_j))
    p = cfg.coh_power

    # Weight each skill by IC_hyb * (0.05 + coh)^p (small floor avoids total zeroing on sparse CVs)
    w_j = [
        max(cfg.min_ic, float(ic_by_uri.get(u, 0.7))) * ((0.05 + coh_j.get(u, 0.5)) ** p)
        for u in job_uris
    ]
    w_c = [
        max(cfg.min_ic, float(ic_by_uri.get(u, 0.7))) * ((0.05 + coh_c.get(u, 0.5)) ** p)
        for u in cand_uris
    ]

    # Pairwise directed transfer matrix W[i, j] = w(c_i -> r_j)
    # Optional coherence attenuation on candidate side during recall prevents garbage links matching
    c_att = [((0.05 + coh_c.get(u, 0.5)) ** (0.5 * p)) if p > 0 else 1.0 for u in cand_uris]

    max_for_job = [0.0] * len(job_uris)
    max_for_cand = [0.0] * len(cand_uris)

    for ci, cu in enumerate(cand_uris):
        best_c = 0.0
        att = c_att[ci]
        for ji, ju in enumerate(job_uris):
            w = weight_fn(cu, ju)
            if w > best_c:
                best_c = w
            w_eff = w * att
            if w_eff > max_for_job[ji]:
                max_for_job[ji] = w_eff
        max_for_cand[ci] = best_c

    wj_sum = sum(w_j)
    wc_sum = sum(w_c)
    rec = (
        sum(wj * m for wj, m in zip(w_j, max_for_job, strict=True)) / wj_sum
        if wj_sum > 1e-12
        else 0.0
    )
    prec = (
        sum(wc * m for wc, m in zip(w_c, max_for_cand, strict=True)) / wc_sum
        if wc_sum > 1e-12
        else 0.0
    )

    b2 = cfg.beta * cfg.beta
    denom = b2 * prec + rec
    f_beta = ((1.0 + b2) * prec * rec / denom) if denom > 1e-12 else 0.0
    score = (1.0 - cfg.gamma) * f_beta + cfg.gamma * occ_cos
    return {
        "score": float(score),
        "f_beta": float(f_beta),
        "recall_ic": float(rec),
        "prec_ic": float(prec),
        "occ_cos": float(occ_cos),
    }
