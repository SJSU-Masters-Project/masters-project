import pytest

from services.matching_worker.config import WorkerConfig
from services.matching_worker.minilm import MiniLMScorer


def test_cosine_model_rejects_disabling_embedding_normalization():
    with pytest.raises(ValueError, match="normaliz"):
        MiniLMScorer(WorkerConfig(normalize_embeddings=False))


def test_local_model_override_cannot_claim_a_pin_without_verified_assets(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    scorer = MiniLMScorer(WorkerConfig(minilm_model_path=str(tmp_path)))
    with pytest.raises(ValueError, match="asset"):
        scorer._verify_assets(tmp_path)
