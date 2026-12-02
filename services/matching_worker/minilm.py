"""Actual frozen MiniLM cosine inference (minilm_cosine_v1).

Loads the pinned SentenceTransformer checkpoint locally outside Django request
handling. Never substitutes cached scores or synthetic rankings.
"""

import hashlib
import json
import math
import os
from pathlib import Path

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import DEFAULT_MODEL, model_metadata


class MiniLMScorer:
    """Lazy-loading frozen MiniLM encoder for deterministic cosine scoring."""

    model_key = DEFAULT_MODEL

    def __init__(self, config: WorkerConfig):
        if not config.normalize_embeddings:
            raise ValueError("Cosine scoring requires normalized embeddings.")
        self.config = config
        self._meta = model_metadata(self.model_key)
        self._model = None
        self._resolved_revision: str | None = None

    @property
    def metadata(self) -> dict:
        meta = dict(self._meta)
        if self._resolved_revision:
            meta["revision"] = self._resolved_revision
        return meta

    def _verify_assets(self, model_dir: Path) -> None:
        """Verify local overrides and cached snapshots against the registered pin."""
        manifest = json.loads(Path(__file__).with_name("minilm_manifest.json").read_text())
        for name, expected in manifest.items():
            asset = model_dir / name
            if not asset.is_file():
                raise ValueError(f"MiniLM asset verification failed: {name}")
            with asset.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"MiniLM asset verification failed: {name}")

    def _load(self):
        if self._model is not None:
            return self._model

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if self.config.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, self.config.torch_num_threads))

        if self.config.minilm_model_path:
            model_dir = Path(self.config.minilm_model_path)
            if not model_dir.exists():
                raise RuntimeError("Configured MiniLM model directory does not exist.")
            resolved_path = str(model_dir)
            self._resolved_revision = self._meta["revision"]
        else:
            resolved_path = snapshot_download(
                self._meta["checkpoint"],
                revision=self._meta["revision"],
                local_files_only=self.config.local_files_only,
                cache_dir=self.config.hf_cache_dir,
            )
            self._resolved_revision = Path(resolved_path).name

        self._verify_assets(Path(resolved_path))
        model = SentenceTransformer(
            resolved_path,
            device=self.config.device,
            local_files_only=self.config.local_files_only,
        )
        model.max_seq_length = self.config.max_seq_length
        model.eval()
        model.requires_grad_(False)
        self._model = model
        return self._model

    def _truncate(self, text: str) -> str:
        return text[: self.config.max_chars]

    def score_jobs(self, candidate_text: str, job_texts: list[str]) -> list[float]:
        """Compute deterministic cosine similarity for one candidate against N jobs."""
        if not job_texts:
            return []

        model = self._load()
        cand_input = self._truncate(candidate_text)
        job_inputs = [self._truncate(t) for t in job_texts]

        cand_emb = model.encode(
            [cand_input],
            batch_size=1,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        job_embs = model.encode(
            job_inputs,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        raw_scores = job_embs @ cand_emb
        scores: list[float] = []
        for value in raw_scores:
            score = float(value)
            if not math.isfinite(score):
                raise ValueError("Non-finite score produced by MiniLM inference.")
            scores.append(score)
        return scores
