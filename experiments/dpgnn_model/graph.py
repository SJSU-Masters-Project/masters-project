"""Dual-Perspective Interaction Graph builder (Yang et al., RecSys 2022, §3.2.1 & §3.2.3).

Four distinct node roles over the training entity vocabulary:
  - Candidate active  (c^a): [0, n_candidates)
  - Candidate passive (c^p): [n_candidates, 2 * n_candidates)
  - Job active        (j^a): [2 * n_candidates, 2 * n_candidates + n_jobs)
  - Job passive       (j^p): [2 * n_candidates + n_jobs, 2 * n_candidates + 2 * n_jobs)

Primary edge typing (strictly from training-only fully judged pairs):
  - Mutual match (cand=1, emp=1):         (c^a <-> j^p) AND (j^a <-> c^p) in M
  - Confirmed candidate-only (cand=1, 0): (c^a <-> j^p) in A (one-sided)
  - Confirmed employer-only  (cand=0, 1): (j^a <-> c^p) in A (one-sided)
  - Unknown-side pairs (either None):     EXCLUDED from primary graph edge typing
  - Same-entity associations:             (c^a <-> c^p) and (j^a <-> j^p) in S
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from experiments.dpgnn_model.contracts import (
    DirectionalLabel,
    SplitLeakageError,
    SplitManifest,
)


@dataclass
class DualPerspectiveGraph:
    """Training-only dual-perspective graph with normalized sparse propagation operators."""

    candidate_ids: list[str]
    job_ids: list[str]
    candidate_to_idx: dict[str, int]
    job_to_idx: dict[str, int]

    # Normalized sparse COO propagation matrices (shape [num_nodes, num_nodes])
    norm_mutual: torch.Tensor
    norm_onesided: torch.Tensor
    norm_same_entity: torch.Tensor

    # Explicit edge tuples (job_id, profile_id) for audit and leakage verification
    mutual_pairs: list[tuple[str, str]]
    cand_only_pairs: list[tuple[str, str]]
    emp_only_pairs: list[tuple[str, str]]
    excluded_unknown_pairs: list[tuple[str, str]]

    # Per-entity interaction degrees (mutual + confirmed one-sided; excludes same-entity self link)
    candidate_interaction_degree: dict[str, int]
    job_interaction_degree: dict[str, int]

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_ids)

    @property
    def num_jobs(self) -> int:
        return len(self.job_ids)

    @property
    def num_nodes(self) -> int:
        return 2 * self.num_candidates + 2 * self.num_jobs

    def cand_active_idx(self, profile_id: str) -> int:
        return self.candidate_to_idx[profile_id]

    def cand_passive_idx(self, profile_id: str) -> int:
        return self.num_candidates + self.candidate_to_idx[profile_id]

    def job_active_idx(self, job_id: str) -> int:
        return 2 * self.num_candidates + self.job_to_idx[job_id]

    def job_passive_idx(self, job_id: str) -> int:
        return 2 * self.num_candidates + self.num_jobs + self.job_to_idx[job_id]

    def all_interaction_pairs(self) -> list[tuple[str, str]]:
        return [*self.mutual_pairs, *self.cand_only_pairs, *self.emp_only_pairs]

    def entity_degree(self, side: str, entity_id: str) -> int:
        """Return training interaction degree (0 for graph isolates and unseen entities)."""
        if side == "profile":
            return self.candidate_interaction_degree.get(str(entity_id), 0)
        if side == "job":
            return self.job_interaction_degree.get(str(entity_id), 0)
        raise ValueError(f"Invalid side: {side!r}")

    def summary(self) -> dict:
        c_iso = sum(1 for d in self.candidate_interaction_degree.values() if d == 0)
        j_iso = sum(1 for d in self.job_interaction_degree.values() if d == 0)
        return {
            "num_candidates": self.num_candidates,
            "num_jobs": self.num_jobs,
            "num_nodes": self.num_nodes,
            "mutual_pairs": len(self.mutual_pairs),
            "cand_only_pairs": len(self.cand_only_pairs),
            "emp_only_pairs": len(self.emp_only_pairs),
            "excluded_unknown_pairs": len(self.excluded_unknown_pairs),
            "candidate_isolates": c_iso,
            "job_isolates": j_iso,
        }


def _normalized_sparse_adj(
    edges: list[tuple[int, int]],
    total_deg: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Build symmetrically normalized sparse COO matrix D^{-1/2} A D^{-1/2}."""
    if not edges:
        empty_idx = torch.zeros((2, 0), dtype=torch.long)
        empty_val = torch.zeros((0,), dtype=torch.float32)
        return torch.sparse_coo_tensor(empty_idx, empty_val, (num_nodes, num_nodes)).coalesce()

    rows = [u for u, _ in edges]
    cols = [v for _, v in edges]
    idx = torch.tensor([rows, cols], dtype=torch.long)
    inv_sqrt = torch.where(total_deg > 0, total_deg.pow(-0.5), torch.zeros_like(total_deg))
    vals = inv_sqrt[idx[0]] * inv_sqrt[idx[1]]
    return torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()


def build_dual_perspective_graph(
    candidate_ids: Iterable[str],
    job_ids: Iterable[str],
    train_labels: Iterable[DirectionalLabel],
    *,
    split_manifest: SplitManifest | None = None,
    include_same_entity_edges: bool = True,
) -> DualPerspectiveGraph:
    """Construct the training-only Dual-Perspective Interaction Graph.

    Strictly rejects any label whose split is not 'train' or whose endpoints are not
    train-eligible in `split_manifest`. Keeps pairs with an unknown side out of primary
    interaction edge typing.
    """
    c_ids = sorted({str(c) for c in candidate_ids})
    j_ids = sorted({str(j) for j in job_ids})
    c_to_idx = {cid: idx for idx, cid in enumerate(c_ids)}
    j_to_idx = {jid: idx for idx, jid in enumerate(j_ids)}

    n_c = len(c_ids)
    n_j = len(j_ids)
    num_nodes = 2 * n_c + 2 * n_j

    if split_manifest is not None:
        for cid in c_ids:
            sp = split_manifest.get_split("profile", cid)
            if sp != "train":
                raise SplitLeakageError(
                    f"Non-train profile {cid!r} (split={sp!r}) cannot enter training graph"
                )
        for jid in j_ids:
            sp = split_manifest.get_split("job", jid)
            if sp != "train":
                raise SplitLeakageError(
                    f"Non-train job {jid!r} (split={sp!r}) cannot enter training graph"
                )

    mutual_edges: list[tuple[int, int]] = []
    onesided_edges: list[tuple[int, int]] = []
    same_entity_edges: list[tuple[int, int]] = []

    mutual_pairs: list[tuple[str, str]] = []
    cand_only_pairs: list[tuple[str, str]] = []
    emp_only_pairs: list[tuple[str, str]] = []
    excluded_unknown_pairs: list[tuple[str, str]] = []

    cand_deg: dict[str, int] = {cid: 0 for cid in c_ids}
    job_deg: dict[str, int] = {jid: 0 for jid in j_ids}

    seen_pairs: set[tuple[str, str]] = set()
    for lbl in train_labels:
        if lbl.split != "train":
            raise SplitLeakageError(
                f"Non-train label ({lbl.job_id}, {lbl.profile_id}, split={lbl.split!r}) "
                f"rejected by training graph builder"
            )
        if split_manifest is not None:
            derived = split_manifest.pair_split(lbl.job_id, lbl.profile_id)
            if derived != "train":
                raise SplitLeakageError(
                    f"Held-out endpoint pair ({lbl.job_id}, {lbl.profile_id}) "
                    f"derived={derived!r} rejected by training graph builder"
                )
        if lbl.profile_id not in c_to_idx or lbl.job_id not in j_to_idx:
            raise SplitLeakageError(
                f"Training label ({lbl.job_id}, {lbl.profile_id}) references entity "
                f"outside training graph vocabulary"
            )
        if lbl.pair_key in seen_pairs:
            raise SplitLeakageError(f"Duplicate training pair in graph builder: {lbl.pair_key}")
        seen_pairs.add(lbl.pair_key)

        cl = lbl.candidate_label
        el = lbl.employer_label

        # Unknown in either direction: exclude from primary mutual/confirmed-one-sided edge typing.
        if cl is None or el is None:
            excluded_unknown_pairs.append(lbl.pair_key)
            continue

        ca = c_to_idx[lbl.profile_id]
        cp = n_c + ca
        ja = 2 * n_c + j_to_idx[lbl.job_id]
        jp = 2 * n_c + n_j + j_to_idx[lbl.job_id]

        if cl == 1 and el == 1:
            # Mutual match: connects (c^a <-> j^p) AND (j^a <-> c^p)
            mutual_edges.extend([(ca, jp), (jp, ca), (ja, cp), (cp, ja)])
            mutual_pairs.append(lbl.pair_key)
            cand_deg[lbl.profile_id] += 1
            job_deg[lbl.job_id] += 1
        elif cl == 1 and el == 0:
            # Confirmed candidate-only one-sided preference: (c^a <-> j^p) ONLY
            onesided_edges.extend([(ca, jp), (jp, ca)])
            cand_only_pairs.append(lbl.pair_key)
            cand_deg[lbl.profile_id] += 1
            job_deg[lbl.job_id] += 1
        elif cl == 0 and el == 1:
            # Confirmed employer-only one-sided preference: (j^a <-> c^p) ONLY
            onesided_edges.extend([(ja, cp), (cp, ja)])
            emp_only_pairs.append(lbl.pair_key)
            cand_deg[lbl.profile_id] += 1
            job_deg[lbl.job_id] += 1
        # cl == 0 and el == 0: confirmed mutual negative -> no positive preference edge

    if include_same_entity_edges:
        for i in range(n_c):
            ca, cp = i, n_c + i
            same_entity_edges.extend([(ca, cp), (cp, ca)])
        for k in range(n_j):
            ja, jp = 2 * n_c + k, 2 * n_c + n_j + k
            same_entity_edges.extend([(ja, jp), (jp, ja)])

    # Total degree |N_n| across all edges incident to node n (paper Eq. 2)
    total_deg = torch.zeros((num_nodes,), dtype=torch.float32)
    for u, _ in mutual_edges:
        total_deg[u] += 1.0
    for u, _ in onesided_edges:
        total_deg[u] += 1.0
    for u, _ in same_entity_edges:
        total_deg[u] += 1.0

    norm_mutual = _normalized_sparse_adj(mutual_edges, total_deg, num_nodes)
    norm_onesided = _normalized_sparse_adj(onesided_edges, total_deg, num_nodes)
    norm_same_entity = _normalized_sparse_adj(same_entity_edges, total_deg, num_nodes)

    return DualPerspectiveGraph(
        candidate_ids=c_ids,
        job_ids=j_ids,
        candidate_to_idx=c_to_idx,
        job_to_idx=j_to_idx,
        norm_mutual=norm_mutual,
        norm_onesided=norm_onesided,
        norm_same_entity=norm_same_entity,
        mutual_pairs=mutual_pairs,
        cand_only_pairs=cand_only_pairs,
        emp_only_pairs=emp_only_pairs,
        excluded_unknown_pairs=excluded_unknown_pairs,
        candidate_interaction_degree=cand_deg,
        job_interaction_degree=job_deg,
    )
