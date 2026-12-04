"""Platt-calibrated listwise-distilled ModernBERT cross-encoder (modernbert_listwise_v1).

Loads a local ModernBERT sequence-classification checkpoint outside Django
request handling, scores (job_text, candidate_text) pairs in the exact trained
order with raw no-header text, and applies the persisted Platt calibrator to
produce calibrated match probabilities in (0, 1).
"""

import hashlib
import json
import math
import os
from pathlib import Path

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import MODERNBERT_LISTWISE_MODEL


def _sigmoid_clamped(val: float) -> float:
    clamped = max(-60.0, min(60.0, val))
    return 1.0 / (1.0 + math.exp(-clamped))


class ModernBERTListwiseScorer:
    """Lazy-loading local ModernBERT cross-encoder with Platt calibration."""

    model_key = MODERNBERT_LISTWISE_MODEL

    def __init__(self, config: WorkerConfig):
        if not config.modernbert_checkpoint_path:
            raise ValueError("ModernBERT checkpoint directory must be configured.")
        self.config = config
        self._ckpt_dir = Path(config.modernbert_checkpoint_path)
        self._tokenizer = None
        self._model = None
        self._device: str = "cpu"
        self._weights_sha256: str = ""
        self._platt_coef: float = 1.0
        self._platt_intercept: float = 0.0
        self._has_platt_file: bool = False

    def _resolve_device(self, torch_mod) -> str:
        requested = (self.config.modernbert_device or "").strip().lower()
        if requested and requested != "auto":
            return requested
        if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
            return "mps"
        if torch_mod.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model

        weights_file = self._ckpt_dir / "model.safetensors"
        config_file = self._ckpt_dir / "config.json"
        if not weights_file.is_file() or not config_file.is_file():
            raise RuntimeError(
                "Configured ModernBERT checkpoint directory is missing "
                "model.safetensors or config.json."
            )

        with weights_file.open("rb") as stream:
            self._weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

        platt_file = self._ckpt_dir / "platt_calibrator.json"
        if platt_file.is_file():
            cal = json.loads(platt_file.read_text(encoding="utf-8"))
            self._platt_coef = float(cal["coef"])
            self._platt_intercept = float(cal["intercept"])
            self._has_platt_file = True
        else:
            self._platt_coef = 1.0
            self._platt_intercept = 0.0
            self._has_platt_file = False

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if self.config.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(max(1, self.config.torch_num_threads))
        self._device = self._resolve_device(torch)

        tokenizer = AutoTokenizer.from_pretrained(
            str(self._ckpt_dir),
            local_files_only=self.config.local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self._ckpt_dir),
            local_files_only=self.config.local_files_only,
            reference_compile=False,
        )
        model = model.to(self._device)
        model.eval()
        model.requires_grad_(False)

        self._tokenizer = tokenizer
        self._model = model
        return self._tokenizer, self._model

    @property
    def metadata(self) -> dict:
        self._load()
        return {
            "name": self.model_key,
            "checkpoint": "answerdotai/ModernBERT-base (listwise-distilled)",
            "revision": self._weights_sha256[:40],
            "score_type": "calibrated_probability",
            "provenance": {
                "checkpoint_sha256": self._weights_sha256,
                "teacher": "Qwen/Qwen2.5-7B-Instruct",
                "distillation": "listwise_rank_distillm_10k",
                "calibration": "platt_sigmoid" if self._has_platt_file else "raw_sigmoid",
                "platt_coef": self._platt_coef,
                "platt_intercept": self._platt_intercept,
            },
        }

    def effective_config(self) -> dict:
        self._load()
        return {
            "max_length": self.config.modernbert_max_length,
            "batch_size": self.config.modernbert_batch_size,
            "device": self._device,
            "local_files_only": self.config.local_files_only,
            "calibrated": self._has_platt_file,
        }

    def _calibrate_logits(self, logits: list[float]) -> list[float]:
        probs: list[float] = []
        for raw_logit in logits:
            logit = float(raw_logit)
            if not math.isfinite(logit):
                raise ValueError("Non-finite logit produced by ModernBERT inference.")
            prob = _sigmoid_clamped(self._platt_coef * logit + self._platt_intercept)
            if not math.isfinite(prob):
                raise ValueError("Non-finite calibrated probability produced by ModernBERT.")
            probs.append(prob)
        return probs

    def _score_pairs(self, job_texts: list[str], candidate_texts: list[str]) -> list[float]:
        """Score aligned (job_text, candidate_text) pairs in the exact trained order."""
        if not job_texts:
            return []
        if len(job_texts) != len(candidate_texts):
            raise ValueError("job_texts and candidate_texts must have equal length.")

        tokenizer, model = self._load()
        import torch

        batch_size = max(1, int(self.config.modernbert_batch_size))
        all_logits: list[float] = []
        with torch.no_grad():
            for start in range(0, len(job_texts), batch_size):
                batch_jobs = job_texts[start : start + batch_size]
                batch_cands = candidate_texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_jobs,
                    batch_cands,
                    padding=True,
                    truncation=True,
                    max_length=self.config.modernbert_max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                out = model(**encoded).logits.squeeze(-1).float().cpu()
                if out.ndim == 0:
                    all_logits.append(float(out.item()))
                else:
                    all_logits.extend(float(v) for v in out.tolist())
        return self._calibrate_logits(all_logits)

    def score_jobs(self, candidate_text: str, job_texts: list[str]) -> list[float]:
        """Compute calibrated match probabilities for one candidate against N jobs."""
        if not job_texts:
            return []
        return self._score_pairs(job_texts, [candidate_text] * len(job_texts))

    def score_candidates(self, job_text: str, candidate_texts: list[str]) -> list[float]:
        """Compute calibrated match probabilities for one job against N candidates."""
        if not candidate_texts:
            return []
        return self._score_pairs([job_text] * len(candidate_texts), candidate_texts)
