# Ported from the screening study's code (what-screening-cannot-read); logic, constants and prompts unchanged.
"""Linking spans to ESCO skills, following ESCOX (Kavargyris et al., Software Impacts 2025), whose linking is the
MIT-licensed `esco-skill-extractor` package: all-MiniLM-L6-v2 embeddings, each skill represented by its preferred
label, alternative labels and description joined by spaces, cosine similarity to the closest skill, and a link
kept only when the similarity is strictly above the threshold (0.6 by default).

Linking uses the pinned ESCO v1.2.1 release rather than the copy bundled with the package.
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from screening.assets import ESCO_VERSION, MODELS, RAW

THRESHOLD = 0.6


def esco_texts(path=RAW / "esco" / ESCO_VERSION / "skills.jsonl"):
    """(uris, texts), each skill's text being its preferred label, alternative labels and description joined by
    spaces as in ESCOX; ESCOX keeps the alternative labels in upstream order, here they are sorted."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return ([r["uri"] for r in rows],
            [" ".join([r["preferred_label"], *r["alt_labels"], r["description"]]) for r in rows])


class Linker:
    def __init__(self, uris=None, texts=None, device=None, threshold=THRESHOLD, batch_size=256):
        if uris is None:
            uris, texts = esco_texts()
        repo, revision = MODELS["linker"]
        self.model = SentenceTransformer(repo, revision=revision, device=device)
        self.uris, self.threshold, self.batch_size = np.array(uris), threshold, batch_size
        self.skill_emb = self.encode(texts)

    def encode(self, texts):
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def nearest(self, phrases):
        """(uri, similarity) of the closest skill for each phrase, linked or not."""
        if not phrases:
            return []
        sims = self.encode(phrases) @ self.skill_emb.T
        best = sims.argmax(1)
        return list(zip(self.uris[best].tolist(), sims[np.arange(len(best)), best].astype(float).tolist()))

    def top(self, phrase, k=5):
        """The k closest skills to one phrase as (uri, similarity), closest first."""
        sims = self.skill_emb @ self.encode([phrase])[0]
        idx = np.argsort(-sims, kind="stable")[:k]
        return [(self.uris[i], float(sims[i])) for i in idx]

    def link(self, phrases):
        """(uri or None, similarity) per phrase; None when the closest skill is not above the threshold."""
        return [(u if s > self.threshold else None, s) for u, s in self.nearest(phrases)]
