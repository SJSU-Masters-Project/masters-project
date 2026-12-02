"""End-to-end P1 GNN residual scorer + PyG GNNExplainer integration for the worker.

Only activated when explicit GNN asset paths (checkpoint, ESCO vocabulary,
JobBERT tagger directory) are configured. Never disguises MiniLM as GNN.
"""

import math
from pathlib import Path

import torch

from services.matching_worker.config import WorkerConfig
from services.matching_worker.evidence import build_document_evidence
from services.matching_worker.gnn.explainer import explain_pair
from services.matching_worker.gnn.graph_builder import LiveSkillGraphBuilder
from services.matching_worker.gnn.model import load_checkpoint
from services.matching_worker.minilm import MiniLMScorer

GNN_MODEL_KEY = "gnn_residual_v1"


class GNNResidualScorer:
    """Actual new-input heterogeneous GraphSAGE residual scorer + GNNExplainer."""

    model_key = GNN_MODEL_KEY

    def __init__(self, config: WorkerConfig, minilm_scorer: MiniLMScorer | None = None):
        if not (config.gnn_checkpoint_path and config.gnn_esco_path and config.gnn_tagger_dir):
            raise ValueError("GNN asset paths (checkpoint, ESCO, taggers) must be configured.")
        self.config = config
        self.minilm_scorer = minilm_scorer or MiniLMScorer(config)
        self._model = None
        self._ckpt_meta: dict = {}
        self._ckpt_sha: str = ""
        self._builder: LiveSkillGraphBuilder | None = None

    def _load(self):
        if self._model is not None:
            return
        torch.set_num_threads(max(1, self.config.torch_num_threads))
        model, ckpt_meta, ckpt_sha = load_checkpoint(Path(self.config.gnn_checkpoint_path))
        self._model = model
        self._ckpt_meta = ckpt_meta
        self._ckpt_sha = ckpt_sha
        self._builder = LiveSkillGraphBuilder(
            minilm_scorer=self.minilm_scorer,
            esco_path=Path(self.config.gnn_esco_path),
            tagger_dir=Path(self.config.gnn_tagger_dir),
            local_files_only=self.config.local_files_only,
        )

    @property
    def metadata(self) -> dict:
        self._load()
        return {
            "name": self.model_key,
            "checkpoint": Path(self.config.gnn_checkpoint_path).name,
            "revision": self._ckpt_sha[:40],
            "score_type": "gnn_residual_logit",
            "experimental": True,
            "provenance": {
                "checkpoint_sha256": self._ckpt_sha,
                "model_type": self._ckpt_meta.get("model_type"),
                "weighted": bool(self._ckpt_meta.get("weighted", False)),
                "layers": self._ckpt_meta.get("layers"),
                "bound": self._ckpt_meta.get("bound"),
                "gate": self._ckpt_meta.get("gate"),
                "fold": self._ckpt_meta.get("fold"),
                "seed": self._ckpt_meta.get("seed"),
                "condition": self._ckpt_meta.get("condition"),
                "best_epoch": self._ckpt_meta.get("best_epoch"),
            },
        }

    def effective_config(self) -> dict:
        base = self.config.scoring_config_dict()
        base.update(
            {
                "gnn_explainer_epochs": self.config.gnn_explainer_epochs,
                "experimental": True,
            }
        )
        return base

    def score_and_explain(
        self, candidate_source: dict, job_sources: list[dict]
    ) -> tuple[list[float], list[dict]]:
        """Run fresh new-input GNN inference and PyG GNNExplainer for each job."""
        if not job_sources:
            return [], []

        self._load()
        assert self._model is not None
        assert self._builder is not None

        weighted = bool(self._ckpt_meta.get("weighted", False))
        graph = self._builder.build(candidate_source, job_sources, weighted=weighted)

        with torch.no_grad():
            score_matrix = self._model.score_all(
                graph["x_dict"],
                graph["edge_index_dict"],
                edge_weight_dict=graph["edge_weight_dict"],
            )
        raw_scores = [float(score_matrix[idx, 0]) for idx in range(len(job_sources))]
        for val in raw_scores:
            if not math.isfinite(val):
                raise ValueError("Non-finite score produced by GNN inference.")

        explanations: list[dict] = []
        for idx, job_source in enumerate(job_sources):
            doc_ev = build_document_evidence(candidate_source, job_source)
            gnn_ev = explain_pair(
                model=self._model,
                graph=graph,
                job_idx=idx,
                cand_idx=0,
                epochs=self.config.gnn_explainer_epochs,
            )
            explanations.append(
                {
                    "explanation_status": gnn_ev["explanation_status"],
                    "evidence_status": gnn_ev["evidence_status"],
                    "evidence_kind": gnn_ev["evidence_kind"],
                    "attribution_method": gnn_ev["attribution_method"],
                    "matched_skills": doc_ev["matched_skills"],
                    "not_evidenced_skills": doc_ev["not_evidenced_skills"],
                    "evidence": doc_ev["evidence"],
                    "graph_paths": gnn_ev["graph_paths"],
                }
            )
        return raw_scores, explanations
