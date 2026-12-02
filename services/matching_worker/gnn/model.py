"""Heterogeneous GraphSAGE and bounded residual pair scorer.

Ported from the project's skill-graph research code. Supports both unweighted
SAGEConv checkpoints and section-weighted WeightedSAGEConv checkpoints with
native PyG GNNExplainer hooks.
"""

import hashlib
import math
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
from torch_geometric.nn import HeteroConv, MessagePassing, SAGEConv
from torch_geometric.typing import OptPairTensor, OptTensor

RELATIONS = [
    ("job", "mentions", "skill"),
    ("skill", "mentioned_by", "job"),
    ("candidate", "has", "skill"),
    ("skill", "held_by", "candidate"),
]


class WeightedSAGEConv(SAGEConv):
    """Mean(weight * message), retaining neighbor count as the denominator.

    Preserves native PyG explanation hooks when edge weights are passed.
    """

    propagate_type = {"x": OptPairTensor, "edge_weight": OptTensor}
    propagate = MessagePassing.propagate

    def __init__(self, in_channels, out_channels, root_weight=False):
        super().__init__(in_channels, out_channels, aggr="mean", root_weight=root_weight)

    def forward(
        self,
        x,
        edge_index,
        edge_weight: Optional[Tensor] = None,  # noqa: UP045
        size=None,
    ):
        if not isinstance(edge_index, Tensor) or edge_index.layout != torch.strided:
            raise ValueError("Weighted messages require a dense COO edge_index")
        if edge_weight is not None and (
            edge_weight.ndim != 1 or len(edge_weight) != edge_index.shape[1]
        ):
            raise ValueError("Edge weights do not align with edge_index")
        pair = (x, x) if isinstance(x, Tensor) else x
        aggregated = self.propagate(edge_index, x=pair, edge_weight=edge_weight, size=size)
        out = self.lin_l(aggregated)
        if self.root_weight and pair[1] is not None:
            out = out + self.lin_r(pair[1])
        return out

    def message(self, x_j: Tensor, edge_weight: Optional[Tensor]) -> Tensor:  # noqa: UP045
        return x_j if edge_weight is None else x_j * edge_weight.view(-1, 1)


class SkillGraphScorer(nn.Module):
    """Two-sided heterogeneous GraphSAGE pair scorer over job-skill-candidate edges."""

    def __init__(self, in_channels, hidden=64, layers=2, dropout=0.1, weighted=False):
        super().__init__()
        convolution = WeightedSAGEConv if weighted else SAGEConv
        self.projections = nn.ModuleDict(
            {k: nn.Linear(in_channels, hidden) for k in ("job", "candidate", "skill")}
        )
        self.convs = nn.ModuleList(
            [
                HeteroConv(
                    {
                        r: convolution((hidden, hidden), hidden, root_weight=False)
                        for r in RELATIONS
                    },
                    aggr="sum",
                )
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList(
            [
                nn.ModuleDict({k: nn.LayerNorm(hidden) for k in ("job", "candidate", "skill")})
                for _ in range(layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.job_head = nn.Linear(hidden, hidden)
        self.candidate_head = nn.Linear(hidden, hidden)
        self.bias = nn.Parameter(torch.zeros(()))

    def encode(self, x_dict, edge_index_dict, edge_weight_dict=None):
        h = {k: torch.relu(self.projections[k](v)) for k, v in x_dict.items()}
        for conv, norm in zip(self.convs, self.norms, strict=True):
            messages = (
                conv(h, edge_index_dict)
                if edge_weight_dict is None
                else conv(h, edge_index_dict, edge_weight_dict=edge_weight_dict)
            )
            h = {
                k: self.dropout(torch.relu(norm[k](h[k] + messages.get(k, torch.zeros_like(h[k])))))
                for k in h
            }
        return self.job_head(h["job"]), self.candidate_head(h["candidate"])

    def forward(self, x_dict, edge_index_dict, pairs, edge_weight_dict=None):
        j, c = self.encode(x_dict, edge_index_dict, edge_weight_dict)
        return (j[pairs[0]] * c[pairs[1]]).sum(-1) / math.sqrt(j.shape[-1]) + self.bias

    def score_all(self, x_dict, edge_index_dict, edge_weight_dict=None, job_indices=None):
        j, c = self.encode(x_dict, edge_index_dict, edge_weight_dict)
        if job_indices is not None:
            j = j[job_indices]
        return j @ c.t() / math.sqrt(j.shape[-1]) + self.bias


class ResidualScorer(nn.Module):
    """Bounded graph residual added to frozen MiniLM cosine similarity."""

    def __init__(self, in_channels, hidden=64, layers=2, dropout=0.1, bound=0.1, weighted=False):
        super().__init__()
        self.graph_model = SkillGraphScorer(
            in_channels, hidden, layers, dropout, weighted=weighted
        )
        self.gate = nn.Parameter(torch.zeros(()))
        self.bound = bound

    def forward(self, x_dict, edge_index_dict, pairs, edge_weight_dict=None):
        cosine = (x_dict["job"][pairs[0]] * x_dict["candidate"][pairs[1]]).sum(-1)
        graph_delta = torch.tanh(self.graph_model(x_dict, edge_index_dict, pairs, edge_weight_dict))
        return cosine + self.bound * torch.tanh(self.gate) * graph_delta

    def score_all(self, x_dict, edge_index_dict, edge_weight_dict=None, job_indices=None):
        jobs = x_dict["job"] if job_indices is None else x_dict["job"][job_indices]
        cosine = jobs @ x_dict["candidate"].t()
        graph_delta = torch.tanh(
            self.graph_model.score_all(x_dict, edge_index_dict, edge_weight_dict, job_indices)
        )
        return cosine + self.bound * torch.tanh(self.gate) * graph_delta


def load_checkpoint(path: Path) -> tuple[nn.Module, dict, str]:
    """Load a verified SkillGraphScorer or ResidualScorer checkpoint on CPU."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"GNN checkpoint not found: {checkpoint_path.name}")
    file_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cls = ResidualScorer if payload.get("model_type") == "residual" else SkillGraphScorer
    kwargs = {k: payload[k] for k in ("in_channels", "hidden", "layers", "dropout")}
    kwargs["weighted"] = bool(payload.get("weighted", False))
    if cls is ResidualScorer:
        kwargs["bound"] = payload["bound"]
    model = cls(**kwargs)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    if isinstance(model, ResidualScorer):
        meta["gate"] = float(model.gate.detach())
    return model, meta, file_sha
