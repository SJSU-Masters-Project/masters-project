"""Local offline ML asset loaders for Stage B, U, and T.

Preserves exact producer semantics:
  - JobBERT skill + knowledge taggers with word-list segmentation (`MAX_WORDS=128`)
    and first-subword BIO decoding.
  - ESCOX/MiniLM linking: `" ".join([preferred_label, *alt_labels, description])`
    using pinned `sentence-transformers/all-MiniLM-L6-v2` (rev `1110a243...`),
    keeping links strictly `> 0.6` (skills) and `> 0.55` (occupations).
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.vendor_wscr import (
    ALNUM,
    LINKER_THRESHOLD,
    OCCUPATION_THRESHOLD,
    EscoGraph,
    Span,
    bio_spans,
    segments,
)

MINILM_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")

PINNED_ESCO_SHA256 = {
    "skills.jsonl": "94a8c542e0a739b05f3ce9938737dcc0b92a97d1f7fe593e35d905b293967937",
    "occupations.jsonl": "e224db28c11712e37b949034a91823134a7a5e1edd0191207eed88cfb52a666c",
    "groups.jsonl": "67d7f37b73f972ef2af3366bf119396e6c7a3cd0b3b313ae98a97ce003c139d0",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_assets(model_dir: Path, model_key: str) -> dict:
    """Bind model identity to the producer-pinned weights and tokenizer bytes."""
    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    identity = manifest[model_key]
    directory = Path(model_dir)
    for name, expected in identity["sha256"].items():
        asset = directory / name
        if not asset.is_file() or sha256_file(asset) != expected:
            raise ValueError(f"Model asset verification failed: {model_key}/{name}")
    # These optional files can override otherwise verified base weights or
    # tokenization. They are absent from the frozen producer checkpoints.
    for name in ("added_tokens.json", "adapter_config.json"):
        if name not in identity["sha256"] and (directory / name).exists():
            raise ValueError(f"Model asset verification failed: unexpected {model_key}/{name}")
    return {
        "checkpoint": identity["checkpoint"],
        "revision": identity["revision"],
        "verified": True,
        "asset_sha256": dict(identity["sha256"]),
    }


class JobBERTTagger:
    """Single SkillSpan JobBERT token-classification tagger (skill or knowledge)."""

    def __init__(
        self,
        model_dir: Path,
        kind: str,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        local_files_only: bool = True,
    ):
        if kind not in {"skill", "knowledge"}:
            raise ValueError("Unknown JobBERT tagger kind")
        self.identity = verify_model_assets(Path(model_dir), f"jobbert_{kind}")
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.kind = kind
        self.batch_size = batch_size
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=local_files_only
        )
        self.model = (
            AutoModelForTokenClassification.from_pretrained(
                str(model_dir), local_files_only=local_files_only
            )
            .eval()
            .to(device)
        )
        self.labels = self.model.config.id2label
        self._torch = torch

    def tag(self, token_lists: list[list[str]]) -> list[list[str]]:
        out: list[list[str]] = []
        with self._torch.inference_mode():
            for b in range(0, len(token_lists), self.batch_size):
                batch = token_lists[b : b + self.batch_size]
                enc = self.tokenizer(
                    batch,
                    is_split_into_words=True,
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                ).to(self.model.device)
                pred = self.model(**enc).logits.argmax(-1).cpu()
                for i, words in enumerate(batch):
                    first: dict[int, int] = {}
                    for pos, w in enumerate(enc.word_ids(i)):
                        if w is not None and w not in first:
                            first[w] = pos
                    out.append(
                        [
                            self.labels[int(pred[i, first[w]])] if w in first else "O"
                            for w in range(len(words))
                        ]
                    )
        return out

    def spans(self, texts: list[str]) -> list[list[Span]]:
        segs = [segments(t) for t in texts]
        flat = [s for doc in segs for s in doc if s]
        tags_iter = iter(self.tag([[w for w, _, _ in s] for s in flat])) if flat else iter([])
        out: list[list[Span]] = []
        for text, doc in zip(texts, segs, strict=True):
            found: list[Span] = []
            for seg in doc:
                if not seg:
                    continue
                for i, j in bio_spans(next(tags_iter)):
                    start, end = seg[i][1], seg[j - 1][2]
                    found.append(Span(start, end, text[start:end], self.kind))
            out.append(found)
        return out


class DualJobBERTExtractor:
    """Runs both JobBERT skill and knowledge taggers and returns deduplicated sorted spans."""

    def __init__(self, config: ScreeningConfig):
        if not config.tagger_dir:
            raise ValueError("SCREENING_TAGGER_DIR is not configured.")
        base = Path(config.tagger_dir)
        skill_dir = base / "jobbert_skill_extraction"
        know_dir = base / "jobbert_knowledge_extraction"
        if not skill_dir.is_dir() or not know_dir.is_dir():
            raise FileNotFoundError("JobBERT skill/knowledge tagger directories are missing.")
        self.taggers = [
            JobBERTTagger(
                skill_dir,
                "skill",
                device=config.device,
                batch_size=config.batch_size,
                local_files_only=config.local_files_only,
            ),
            JobBERTTagger(
                know_dir,
                "knowledge",
                device=config.device,
                batch_size=config.batch_size,
                local_files_only=config.local_files_only,
            ),
        ]

    @property
    def provenance(self) -> dict:
        return {tagger.kind: dict(tagger.identity) for tagger in self.taggers}

    def extract(self, texts: list[str]) -> list[list[Span]]:
        per_tagger = [t.spans(texts) for t in self.taggers]
        return [
            sorted(
                (s for s in set().union(*doc) if ALNUM.search(s.text)),
                key=lambda s: (s.start, s.end, s.kind),
            )
            for doc in zip(*per_tagger, strict=True)
        ]


class MiniLMEscoLinker:
    """ESCOX/MiniLM skill & occupation linker with exact producer text formatting."""

    def __init__(
        self,
        config: ScreeningConfig,
        *,
        skills_rows: list[dict],
        occ_rows: list[dict] | None = None,
    ):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if config.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, config.torch_num_threads))
        if config.minilm_path:
            model_dir = Path(config.minilm_path)
            if not model_dir.is_dir():
                raise FileNotFoundError("Configured SCREENING_MINILM_PATH does not exist.")
            resolved = str(model_dir)
        else:
            resolved = snapshot_download(
                MINILM_CHECKPOINT,
                revision=MINILM_REVISION,
                local_files_only=config.local_files_only,
                cache_dir=config.hf_cache_dir,
            )

        self.identity = verify_model_assets(Path(resolved), "minilm")
        self.resolved_revision = self.identity["revision"]

        self.model = SentenceTransformer(
            resolved,
            device=config.device,
            local_files_only=config.local_files_only,
        )
        self.batch_size = max(16, config.batch_size)
        self.threshold = LINKER_THRESHOLD
        self.occupation_threshold = OCCUPATION_THRESHOLD

        # Exact ESCOX text: preferred_label + alt_labels + description joined by spaces
        self.skill_uris = np.array([r["uri"] for r in skills_rows])
        skill_texts = [
            " ".join(
                [
                    r.get("preferred_label") or "",
                    *(r.get("alt_labels") or []),
                    r.get("description") or "",
                ]
            )
            for r in skills_rows
        ]
        self.skill_emb = self.encode(skill_texts)

        self.occ_uris: np.ndarray | None = None
        self.occ_emb: np.ndarray | None = None
        if occ_rows:
            self.occ_uris = np.array([r["uri"] for r in occ_rows])
            occ_texts = [
                " ".join(
                    [
                        r.get("preferred_label") or "",
                        *(r.get("alt_labels") or []),
                        r.get("description") or "",
                    ]
                )
                for r in occ_rows
            ]
            self.occ_emb = self.encode(occ_texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def nearest(self, phrases: list[str]) -> list[tuple[str, float]]:
        if not phrases:
            return []
        sims = self.encode(phrases) @ self.skill_emb.T
        best = sims.argmax(1)
        return list(
            zip(
                self.skill_uris[best].tolist(),
                sims[np.arange(len(best)), best].astype(float).tolist(),
                strict=True,
            )
        )

    def link(self, phrases: list[str]) -> list[tuple[str | None, float]]:
        return [(u if s > self.threshold else None, s) for u, s in self.nearest(phrases)]

    def top(self, phrase: str, k: int = 5) -> list[tuple[str, float]]:
        sims = self.skill_emb @ self.encode([phrase])[0]
        idx = np.argsort(-sims, kind="stable")[:k]
        return [(str(self.skill_uris[i]), float(sims[i])) for i in idx]

    def link_occupation(self, job_title: str) -> tuple[str | None, float | None]:
        if not job_title or not job_title.strip() or self.occ_uris is None or self.occ_emb is None:
            return None, None
        sims = self.occ_emb @ self.encode([job_title.strip()])[0]
        best = int(sims.argmax())
        sim = float(sims[best])
        return (str(self.occ_uris[best]) if sim > self.occupation_threshold else None), sim


def load_esco_assets(esco_dir: Path) -> tuple[list[dict], list[dict], list[dict], EscoGraph, dict]:
    """Load ESCO v1.2.1 skills/groups/occupations JSONLs and return provenance hashes."""

    def _load(name: str) -> tuple[list[dict], dict]:
        path = esco_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing ESCO file: {name}")
        digest = sha256_file(path)
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return rows, {
            "rows": len(rows),
            "sha256": digest,
            "matches_frozen_pin": digest == PINNED_ESCO_SHA256.get(name),
        }

    skills, skills_prov = _load("skills.jsonl")
    groups, groups_prov = _load("groups.jsonl")
    occs, occs_prov = _load("occupations.jsonl")
    graph = EscoGraph(skills, groups, occs)
    provenance = {
        "skills": skills_prov,
        "groups": groups_prov,
        "occupations": occs_prov,
    }
    return skills, groups, occs, graph, provenance
