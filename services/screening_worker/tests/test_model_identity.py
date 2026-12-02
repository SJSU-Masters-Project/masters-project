"""Pinned byte identity checks; no inference or network calls required."""

import hashlib
import json

import pytest

from services.screening_worker import models
from services.screening_worker.config import ScreeningConfig


def test_verifier_rejects_changed_weights_and_tokenizer(tmp_path, monkeypatch):
    assets = {"model.safetensors": b"pinned weights", "tokenizer.json": b"pinned tokenizer"}
    expected = {name: hashlib.sha256(raw).hexdigest() for name, raw in assets.items()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "test": {
                    "checkpoint": "test/model",
                    "revision": "pinned-revision",
                    "sha256": expected,
                }
            }
        )
    )
    monkeypatch.setattr(models, "MODEL_MANIFEST_PATH", manifest)
    directory = tmp_path / "assets"
    directory.mkdir()
    for name, raw in assets.items():
        (directory / name).write_bytes(raw)
    identity = models.verify_model_assets(directory, "test")
    assert identity["revision"] == "pinned-revision"
    assert identity["verified"] is True
    for name, raw in assets.items():
        (directory / name).write_bytes(b"different bytes")
        with pytest.raises(ValueError, match="asset verification failed"):
            models.verify_model_assets(directory, "test")
        (directory / name).write_bytes(raw)
    (directory / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="asset verification failed"):
        models.verify_model_assets(directory, "test")


def test_jobbert_loader_rejects_unverified_directory_before_model_loading(tmp_path):
    for kind in ("skill", "knowledge"):
        with pytest.raises(ValueError, match="asset verification failed"):
            models.JobBERTTagger(tmp_path, kind)


def test_minilm_override_rejects_unverified_directory_before_model_loading(tmp_path):
    with pytest.raises(ValueError, match="asset verification failed"):
        models.MiniLMEscoLinker(ScreeningConfig(minilm_path=str(tmp_path)), skills_rows=[])


def test_model_manifest_uses_immutable_producer_revisions():
    manifest = json.loads(models.MODEL_MANIFEST_PATH.read_text())
    assert manifest["minilm"]["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert manifest["jobbert_skill"]["revision"] == "a6211b675e287f3a07ffd4834b8182a2b519589b"
    assert manifest["jobbert_knowledge"]["revision"] == "9dea9759b7e290413cb4d92e8cae338affab9be4"
